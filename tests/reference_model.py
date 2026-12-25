"""Reference implementation supplied with the study design; the tests compare the package with it.
Reference model: features of each call, execution graph, network, losses, cross-validation.
Usage: python reference_model.py <folder with the four clones>"""
import os, re, sys, warnings
import numpy as np, torch, torch.nn as nn
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from weaver import data as W

warnings.filterwarnings("ignore"); torch.set_num_threads(2)
ERR = re.compile(r"\b(?:error|fail\w*|unable|cannot|can't|couldn't|not found|no results|exception|traceback|sorry|invalid|issue|unfortunately)\b", re.I)
UNC = re.compile(r"\b(?:assum\w+|likely|probably|approximat\w+|estimat\w+|guess|seems|appears|based on (?:my|general|previous|historical))\b", re.I)
FIN = re.compile(r"final answer|terminate|verified|confirmed|therefore|\bthus\b|conclu", re.I)
ROLES = {"Captain": 0, "WebSurfer": 3, "FileSurfer": 4, "Assistant": 5}
POSITION = ["place", "log_i", "log_rest", "short"]

def words(s): return set(re.findall(r"[a-z][a-z0-9_-]{4,}|\d[\d.,]*", s.lower()))

def role(c):
    if c["agent"] == "Orchestrator": return 0 if c["text"].startswith(("Initial", "New plan")) else 1 if c["text"].startswith("Updated") else 2
    return ROLES.get(c["agent"], 6 if re.search("verif|check|valid", c["agent"], re.I) else 7)

def answer(run):
    """Content words of the answer the run ended with, without the words of the question."""
    texts = [c["text"] for c in run["calls"]][::-1]
    for t in texts:
        m = re.search(r"FINAL ANSWER:?(.*)", t, re.S)
        if m: return words(m[1][:200]) - words(run["question"])
    for t in texts:
        if len(t) > 25: return ({w for w in words(t[-400:]) if w[0].isdigit()} or words(t[-200:])) - words(run["question"])
    return set()

def flag(text, key):
    m = re.search(rf'"{key}": \{{.*?"answer": (true|false)', text, re.S)
    return None if not m else m[1] == "true"

def build(run):
    """Features, six typed relations and energy shares. The whole finished run is visible; the label is not used."""
    C, e = run["calls"], W.energy(run); n, e = len(C), e / e.sum(); before = np.cumsum(e) - e
    seen_words = [words(c["text"] + " " + c.get("obs", "")) for c in C]; asked, ans, first = words(run["question"]), answer(run), {}
    for i, w in enumerate(seen_words):
        for x in w: first.setdefault(x, i)                      # call that introduced each word
    reuse = np.zeros((n, n), np.float32)                        # reuse[i, j]: words of call i that call j introduced
    for i, w in enumerate(seen_words):
        for x in w - asked:
            if first[x] < i: reuse[i, first[x]] += 1
    origin = np.array([sum(first.get(x) == i for x in ans) / max(1, len(ans)) for i in range(n)])
    progress, loop = ([flag(c["text"], k) for c in C] for k in ("is_progress_being_made", "is_in_loop"))
    rows, met = [], set()
    for i, c in enumerate(C):
        t, o, w = c["text"], c.get("obs", ""), seen_words[i]; k = 1 + len(t) / 500; later = slice(i + 1, i + 3); bad = sum(p is False for p in progress[:i + 1])
        f = dict(place=i / n, log_i=np.log1p(i), log_rest=np.log1p(n - 1 - i), short=n <= 10, spent=before[i], share=e[i], left=1 - before[i] - e[i],
                 new_agent=c["agent"] not in met, err=len(ERR.findall(t)) / k, unc=len(UNC.findall(t)) / k, fin=len(FIN.findall(t)) / k,
                 code="```" in t, tool=bool(o), tool_error=bool(re.search(r"exitcode: [1-9]|Traceback|Error", o)), size=np.log1p(c["out"]),
                 new=sum(first[x] == i for x in w) / max(1, len(w)), reused=np.log1p(reuse[:, i].sum()), reused_share=reuse[:, i].sum() / max(1, reuse.sum()),
                 answer_origin=origin[i], answer_here=len(ans & w) / max(1, len(ans)), answer_before=origin[:i].sum(),
                 stalls_next=any(p is False for p in progress[later]), loops_next=any(p is True for p in loop[later]), stalled=bad > 0, stalls=np.log1p(bad))
        f.update({f"role{r}": role(c) == r for r in range(8)}); rows.append(f); met.add(c["agent"])
    rel, last = np.zeros((6, n, n), np.float32), {}              # previous, next, same agent before, after, reuses, reused by
    for i, c in enumerate(C):
        if i: rel[0, i, i - 1] = rel[1, i - 1, i] = 1
        if c["agent"] in last: j = last[c["agent"]]; rel[2, i, j] = rel[3, j, i] = 1
        last[c["agent"]] = i
    r = reuse / np.maximum(1, reuse.sum(1, keepdims=True)); rel[4] = np.where(r >= 0.15, r, 0); rel[5] = rel[4].T
    run.update(names=list(rows[0]), X=np.array([[float(v) for v in f.values()] for f in rows]), rel=rel, e=e, tail=e[::-1].cumsum()[::-1] - e,
               docs=[c["text"][:3000] + " " + c.get("obs", "")[:600] for c in C], fold=W.fold(run["question"]))
    run["w"] = run["tail"][run["err"]]; return run

class Blame(nn.Module):
    """Score of a call = its own evidence + the evidence of related calls, one learned weight per relation."""
    def __init__(self, d, h=16, graph=True, drop=0.3):
        super().__init__(); self.enc = nn.Sequential(nn.Linear(d, h), nn.GELU(), nn.Dropout(drop))
        self.own, self.symptom, self.weight, self.graph = nn.Linear(h, 1), nn.Linear(h, 1), nn.Parameter(torch.zeros(6)), graph
    def forward(self, x, rel, mask):
        h = self.enc(x); s = self.own(h).squeeze(-1)
        if self.graph: s = s + torch.einsum("r,brij,bj->bi", self.weight, rel, torch.tanh(self.symptom(h).squeeze(-1)) * mask)
        return s.masked_fill(~mask, -1e9)

def loss(s, e, t, kind):
    logp = torch.log_softmax(s, -1)
    if kind == "step": return -logp.gather(1, t[:, None]).mean()            # exact call
    c = logp.exp().cumsum(-1)[:, :-1]; y = (torch.arange(s.shape[1] - 1)[None] >= t[:, None]).float()
    return 10 * (e[:, 1:] * (c - y) ** 2).sum(1).mean()                     # CRPS of the wasted share

def crps(run, p): return float((run["e"][1:] * (np.cumsum(p)[:-1] - (np.arange(len(p) - 1) >= run["err"])) ** 2).sum())
def quantile(run, p, a): return run["tail"][min(int(np.searchsorted(np.cumsum(p), 1 - a)), len(p) - 1)]

def pack(runs, feats):
    B, N = len(runs), max(map(len, feats)); x = torch.zeros(B, N, feats[0].shape[1]); rel = torch.zeros(B, 6, N, N); m = torch.zeros(B, N, dtype=torch.bool); e = torch.zeros(B, N)
    for b, (r, f) in enumerate(zip(runs, feats)):
        n = len(f); x[b, :n] = torch.tensor(f, dtype=torch.float32); rel[b, :, :n, :n] = torch.tensor(r["rel"]); m[b, :n] = True; e[b, :n] = torch.tensor(r["e"], dtype=torch.float32)
    return x, rel, m, e, torch.tensor([r["err"] for r in runs])

def predict(train, test, graph=True, kind="energy", position=False, seeds=5, epochs=40):
    cols = [i for i, k in enumerate(train[0]["names"]) if not position or k in POSITION]
    F, G = ([r["X"][:, cols] for r in q] for q in (train, test))
    if not position:                                                       # text vectors fitted on the training part only
        tf = TfidfVectorizer(min_df=3, max_features=6000, sublinear_tf=True, token_pattern=r"[A-Za-z_]{3,}"); sv = TruncatedSVD(12, random_state=0)
        sv.fit(tf.fit_transform([d for r in train for d in r["docs"]])); F, G = ([np.c_[f, sv.transform(tf.transform(r["docs"]))] for f, r in zip(H, q)] for H, q in ((F, train), (G, test)))
    sc = StandardScaler().fit(np.vstack(F)); x, rel, m, e, t = pack(train, [sc.transform(f) for f in F]); T = pack(test, [sc.transform(f) for f in G]); P = 0
    for seed in range(seeds):
        torch.manual_seed(seed); net = Blame(x.shape[-1], graph=graph); opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-2)
        for _ in range(epochs):
            net.train()
            for i in torch.randperm(len(x)).split(32):
                N = int(m[i].sum(1).max()); opt.zero_grad(); loss(net(x[i, :N], rel[i, :, :N, :N], m[i, :N]), e[i, :N], t[i], kind).backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
        net.eval()
        with torch.no_grad(): P = P + torch.softmax(net(*T[:3]), -1).numpy() / seeds
    return [(r, P[i, :len(r["calls"])]) for i, r in enumerate(test)]

def cross_validate(runs, **kw):
    return [q for f in range(5) if any(r["fold"] == f for r in runs) for q in predict([r for r in runs if r["fold"] != f], [r for r in runs if r["fold"] == f], **kw)]

def report(name, result):
    for s in sorted({r["source"] for r, _ in result}):
        Q = [(r, p) for r, p in result if r["source"] == s]
        mae = np.mean([abs(quantile(r, p, 0.5) - r["w"]) for r, p in Q]); inside = np.mean([quantile(r, p, 0.1) - 1e-9 <= r["w"] <= quantile(r, p, 0.9) + 1e-9 for r, p in Q])
        print(f"{name:22s} {s:10s} MAE {mae:.3f} CRPS {np.mean([crps(r, p) for r, p in Q]):.3f} exact call {np.mean([p.argmax() == r['err'] for r, p in Q]):.2f} 80% interval covers {inside:.2f} width {np.mean([quantile(r, p, 0.9) - quantile(r, p, 0.1) for r, p in Q]):.2f}", flush=True)

if __name__ == "__main__":
    runs = [build(r) for r in W.load(sys.argv[1])]; main = [r for r in runs if r["source"] in ("captain", "magentic")]; trail = [r for r in runs if r["source"] == "trail-gai"]
    for data in (main, trail):
        for name, kw in {"position only": dict(position=True, graph=False, kind="step"), "flat, energy loss": dict(graph=False), "WEAVER, energy loss": {}, "WEAVER, step loss": dict(kind="step")}.items(): report(name, cross_validate(data, **kw))
    key = {W.norm(r["question"])[:160] for r in trail}; away = [r for r in main if W.norm(r["question"])[:160] not in key]
    for name, kw in {"transfer, position": dict(position=True, graph=False, kind="step"), "transfer, WEAVER": {}}.items(): report(name, predict(away, trail, **kw))
