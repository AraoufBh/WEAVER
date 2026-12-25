"""Small networks that score the calls of a run, trained on CPU in plain PyTorch.

Every parameter tensor has a leading model axis, so that several configurations or seeds are trained side by side on the
same mini-batches. Runs are stored flat (all calls one after the other) and relations as edge lists, so the cost of a pass
is linear in the number of calls and edges."""
import math, os
import numpy as np, torch

torch.set_num_threads(int(os.environ.get("WEAVER_THREADS", 2)))

class Flat:
    """Runs as flat arrays. X is a list with one feature matrix per run."""
    def __init__(self, runs, X, gcn=False):
        self.n = np.array([len(x) for x in X]); self.runs = len(X); start = np.r_[0, self.n.cumsum()[:-1]]; self.start = start
        self.x = torch.as_tensor(np.vstack(X), dtype=torch.float32); self.run = torch.as_tensor(np.repeat(np.arange(self.runs), self.n))
        self.before = torch.as_tensor(np.repeat(start, self.n)); self.t = torch.as_tensor(start + np.array([r["err"] for r in runs]))
        self.next_e = torch.as_tensor(np.concatenate([np.r_[r["e"][1:], 0.0] for r in runs]), dtype=torch.float32)
        self.after = (torch.arange(len(self.x)) >= self.t[self.run]).float()
        E = [gcn_edges(r) if gcn else r["edges"] for r in runs]
        self.src = torch.as_tensor(np.concatenate([e[0] + s for e, s in zip(E, start)]), dtype=torch.long)
        self.dst = torch.as_tensor(np.concatenate([e[1] + s for e, s in zip(E, start)]), dtype=torch.long)
        self.rel = torch.as_tensor(np.concatenate([e[2] for e in E]), dtype=torch.long); self.w = torch.as_tensor(np.concatenate([e[3] for e in E]), dtype=torch.float32)

def gcn_edges(run):
    """Symmetric normalised adjacency of the order and same-agent edges with self loops, computed once per run."""
    if "gcn_edges" in run: return run["gcn_edges"]
    n = len(run["e"]); j, i, k, _ = run["edges"]; A = np.eye(n); m = k < 4; A[i[m], j[m]] = 1; A = np.maximum(A, A.T); d = A.sum(1) ** -0.5
    i, j = np.nonzero(A); run["gcn_edges"] = (j, i, np.zeros(len(i), int), (d[i] * d[j]).astype(np.float32)); return run["gcn_edges"]

def log_softmax(s, b):
    """Log-probabilities of the calls of each run; s has shape (models, calls)."""
    top = torch.full((s.shape[0], b.runs), -math.inf).scatter_reduce(1, b.run.expand(s.shape[0], -1), s.detach(), "amax")
    total = torch.zeros(s.shape[0], b.runs).index_add(1, b.run, torch.exp(s - top.index_select(1, b.run)))
    return s - (torch.log(total) + top).index_select(1, b.run)

def energy_score(logp, b):
    """Closed form of Proposition 2, averaged over the runs of the batch, one value per model."""
    c = logp.exp().cumsum(1); c = c - torch.cat([torch.zeros(c.shape[0], 1), c], 1).index_select(1, b.before)
    return (b.next_e * (c - b.after) ** 2).sum(1) / b.runs

class Net:
    """kind "blame": own evidence of a call plus the evidence of related calls, one learned weight per relation (WEAVER);
    kind "flat": the same without relations; kind "gcn": graph convolution over order and same-agent edges."""
    def __init__(self, d, cfgs, seed, kind="blame", active=None):
        K, H = len(cfgs), max(c["hidden"] for c in cfgs); g = torch.Generator().manual_seed(seed); self.kind, self.cfgs, self.K = kind, cfgs, K
        def init(shape, fan): b = torch.as_tensor(fan, dtype=torch.float32) ** -0.5; return (torch.rand(shape, generator=g) * 2 - 1) * b.view(-1, *[1] * (len(shape) - 1))
        self.xm = torch.ones(K, d, 1) if active is None else torch.as_tensor(active, dtype=torch.float32)[:, :, None]
        hid = torch.tensor([c["hidden"] for c in cfgs]); self.hm = (torch.arange(H)[None] < hid[:, None]).float()[:, None]; fan = self.xm.sum((1, 2)).clamp(min=1)
        self.p = dict(W=init((K, d, H), fan), b=init((K, 1, H), fan), own=init((K, H), hid), own0=init((K, 1), hid))
        if kind == "blame": self.p.update(sym=init((K, H), hid), sym0=init((K, 1), hid), rel=torch.zeros(K, 6))
        if kind == "gcn":
            self.depth = max(c["layers"] for c in cfgs); self.deep = torch.tensor([[float(c["layers"] > l) for l in range(self.depth)] for c in cfgs])
            for l in range(self.depth): self.p[f"G{l}"] = init((K, H, H), hid); self.p[f"g{l}"] = init((K, 1, H), hid)
        self.drop = torch.tensor([c["dropout"] for c in cfgs]).view(-1, 1, 1); self.gen = g
        for v in self.p.values(): v.requires_grad_(True)
    def parameters(self, k=0):
        """Number of parameters that model k really uses."""
        d, h = int(self.xm[k].sum()), self.cfgs[k]["hidden"]; n = (d + 1) * h + h + 1
        return n + (h + 1 + 6 if self.kind == "blame" else 0) + (self.cfgs[k].get("layers", 0) * (h + 1) * h if self.kind == "gcn" else 0)
    def scores(self, b, train=False):
        p = self.p; h = torch.nn.functional.gelu(torch.matmul(b.x, p["W"] * self.xm) + p["b"]) * self.hm; dot = lambda h, v: torch.matmul(h, v[..., None]).squeeze(-1)
        def noise(h): return h * ((torch.rand(h.shape, generator=self.gen) >= self.drop) / (1 - self.drop)) if train else h
        h = noise(h)
        if self.kind == "gcn":
            for l in range(self.depth):
                m = torch.matmul(h, p[f"G{l}"] * self.hm.transpose(1, 2)) + p[f"g{l}"]
                m = torch.zeros_like(m).index_add(1, b.dst, m.index_select(1, b.src) * b.w[None, :, None])
                h = h + noise(torch.nn.functional.gelu(m) * self.hm) * self.deep[:, l].view(-1, 1, 1)
        s = dot(h, p["own"]) + p["own0"]
        if self.kind == "blame":
            z = torch.tanh(dot(h, p["sym"]) + p["sym0"]); s = s.index_add(1, b.dst, z.index_select(1, b.src) * b.w * p["rel"].index_select(1, b.rel))
        return s
    def predict(self, b):
        with torch.no_grad(): return log_softmax(self.scores(b), b).exp().numpy().astype(np.float64)

LOSS = {"step": (1.0, 0.0), "energy": (0.0, 1.0), "both": (0.5, 0.5)}

def fit(runs, X, cfgs, seed, kind="blame", active=None, batch=32):
    """AdamW with gradient clipping, one learning rate, weight decay, dropout, length and loss per model."""
    net = Net(X[0].shape[1], cfgs, seed, kind, active); rng = np.random.default_rng(seed); K = net.K; per = math.ceil(len(runs) / batch)
    lr0 = torch.tensor([c["lr"] for c in cfgs]); wd = torch.tensor([c["wd"] for c in cfgs]); stop = torch.tensor([c["epochs"] * per for c in cfgs]); mix = torch.tensor([LOSS[c["loss"]] for c in cfgs])
    m, v = ({k: torch.zeros_like(p) for k, p in net.p.items()} for _ in range(2)); gcn, step = kind == "gcn", 0
    for _ in range(max(c["epochs"] for c in cfgs)):
        order = rng.permutation(len(runs))
        for i in range(0, len(runs), batch):
            q = order[i:i + batch]; b = Flat([runs[j] for j in q], [X[j] for j in q], gcn); logp = log_softmax(net.scores(b, True), b)
            loss = mix[:, 0] * -logp.index_select(1, b.t).mean(1) + mix[:, 1] * 10 * energy_score(logp, b); g = dict(zip(net.p, torch.autograd.grad(loss.sum(), list(net.p.values()))))
            norm = torch.sqrt(sum((x ** 2).flatten(1).sum(1) for x in g.values())); clip = (1 / (norm + 1e-6)).clamp(max=1); step += 1; lr = lr0 * (step <= stop)
            with torch.no_grad():
                for k, p in net.p.items():
                    s = [-1] + [1] * (p.dim() - 1); x = g[k] * clip.view(s); m[k].mul_(0.9).add_(0.1 * x); v[k].mul_(0.999).add_(0.001 * x ** 2)
                    p.mul_(1 - (lr * wd).view(s)).sub_(lr.view(s) * (m[k] / (1 - 0.9 ** step)) / ((v[k] / (1 - 0.999 ** step)).sqrt() + 1e-8))
    return net

class Sequence(torch.nn.Module):
    """Recurrent network or small Transformer over the calls of a run; both see the whole finished run."""
    def __init__(self, d, c, kind):
        super().__init__(); h = c["hidden"]; self.kind, self.drop, self.inp = kind, torch.nn.Dropout(c["dropout"]), torch.nn.Linear(d, h)
        if kind == "gru": self.body = torch.nn.GRU(h, h, batch_first=True, bidirectional=True); self.out = torch.nn.Linear(2 * h, 1)
        else:
            layer = torch.nn.TransformerEncoderLayer(h, 2, 2 * h, c["dropout"], batch_first=True, activation="gelu", norm_first=True)
            self.body = torch.nn.TransformerEncoder(layer, c["layers"], enable_nested_tensor=False); self.out = torch.nn.Linear(h, 1)
    def forward(self, x, mask):
        h = self.drop(torch.nn.functional.gelu(self.inp(x)))
        if self.kind == "gru":
            q = torch.nn.utils.rnn.pack_padded_sequence(h, mask.sum(1), batch_first=True, enforce_sorted=False)
            h = torch.nn.utils.rnn.pad_packed_sequence(self.body(q)[0], batch_first=True, total_length=x.shape[1])[0]
        else: h = self.body(h, src_key_padding_mask=~mask)
        return self.out(self.drop(h)).squeeze(-1)

def pad(X):
    N = max(map(len, X)); x, m = torch.zeros(len(X), N, X[0].shape[1]), torch.zeros(len(X), N, dtype=torch.bool)
    for i, a in enumerate(X): x[i, :len(a)] = torch.as_tensor(a, dtype=torch.float32); m[i, :len(a)] = True
    return x, m

def fit_sequence(runs, X, c, seed, kind, batch=32):
    torch.manual_seed(seed); net = Sequence(X[0].shape[1], c, kind); opt = torch.optim.AdamW(net.parameters(), lr=c["lr"], weight_decay=c["wd"]); rng = np.random.default_rng(seed); a, z = LOSS[c["loss"]]
    for _ in range(c["epochs"]):
        order = rng.permutation(len(runs))
        for i in range(0, len(runs), batch):
            q = order[i:i + batch]; b = Flat([runs[j] for j in q], [X[j] for j in q]); x, m = pad([X[j] for j in q])
            logp = log_softmax(net(x, m)[m][None], b); loss = (a * -logp.index_select(1, b.t).mean(1) + z * 10 * energy_score(logp, b)).sum()
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
    return net.eval()

def predict_sequence(net, runs, X, batch=64):
    """Probabilities of all calls, shape (1, calls). Runs of similar length share a batch, so that long runs do not inflate the padding."""
    order = np.argsort([len(x) for x in X], kind="stable"); out = [None] * len(X)
    for i in range(0, len(X), batch):
        q = order[i:i + batch]; b = Flat([runs[j] for j in q], [X[j] for j in q]); x, m = pad([X[j] for j in q])
        with torch.no_grad(): p = log_softmax(net(x, m)[m][None], b).exp().numpy().astype(np.float64)[0]
        for j, a in zip(q, np.split(p, b.start[1:])): out[j] = a
    return np.concatenate(out)[None]
