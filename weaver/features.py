"""Features of each call, six typed relations and energy shares of a finished run. The label is not used."""
import re
import numpy as np
from . import data as D

ERR = re.compile(r"\b(?:error|fail\w*|unable|cannot|can't|couldn't|not found|no results|exception|traceback|sorry|invalid|issue|unfortunately)\b", re.I)
UNC = re.compile(r"\b(?:assum\w+|likely|probably|approximat\w+|estimat\w+|guess|seems|appears|based on (?:my|general|previous|historical))\b", re.I)
FIN = re.compile(r"final answer|terminate|verified|confirmed|therefore|\bthus\b|conclu", re.I)
ROLES = {"Captain": 0, "WebSurfer": 3, "FileSurfer": 4, "Assistant": 5}
POSITION = ["place", "log_i", "log_rest", "short"]

def words(s): return set(re.findall(r"[a-z][a-z0-9_-]{4,}|\d[\d.,]*", s.lower()))

def role(c):
    if "kind" in c: return c["kind"]                           # a call model may state the role itself (added for LongRCA after the freeze; other sources unchanged)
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
    C, e = run["calls"], D.energy(run); n, e = len(C), e / e.sum(); before = np.cumsum(e) - e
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
               docs=[c["text"][:3000] + " " + c.get("obs", "")[:600] for c in C], fold=D.fold(run["question"]))
    run["w"] = run["tail"][run["err"]]; return run

CONTENT = ["new", "reused", "reused_share", "answer_origin", "answer_here", "answer_before"]      # from word tracking
ENERGY = ["spent", "share", "left"]
FLAGS = ["stalls_next", "loops_next", "stalled", "stalls"]                                      # orchestrator's own flags
RELATIONS = ["previous call", "next call", "same agent, before", "same agent, after", "reuses words of", "words reused by"]

def sparsify(run):
    """Replace the dense relation tensor by an edge list (source, target, relation, weight)."""
    if "rel" in run:
        k, i, j = np.nonzero(run["rel"]); run["edges"] = (j, i, k, run["rel"][k, i, j].astype(np.float32)); del run["rel"]
    return run

def prepare(runs, keep_docs=True):
    for r in runs:
        sparsify(build(r))
        if not keep_docs: del r["docs"]
    return runs
