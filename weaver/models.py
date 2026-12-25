"""Search spaces, training and prediction of every model. All learned models see the same features, folds and budget."""
import numpy as np, lightgbm as lgb, warnings
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from . import metrics as M, nets as N
from .features import CONTENT
warnings.filterwarnings("ignore")
POSITION = ["place", "log_i", "log_rest", "short"]; TEXT = 12; BUDGET = 20

class Words:
    """Word counts of all calls, computed once. Counting fits nothing; vocabulary and weights are chosen on the training part of each split."""
    def __init__(self, runs):
        from sklearn.feature_extraction.text import CountVectorizer
        cv = CountVectorizer(token_pattern=r"[A-Za-z_]{3,}"); self.C = cv.fit_transform([d for r in runs for d in r["docs"]]).tocsr().astype(np.float64); self.vocabulary = cv.get_feature_names_out(); n = np.array([len(r["docs"]) for r in runs]); a = np.r_[0, n.cumsum()]
        self.rows = {r["key"]: np.arange(a[i], a[i + 1]) for i, r in enumerate(runs)}
    def take(self, runs): return self.C[np.concatenate([self.rows[r["key"]] for r in runs])]

class FastTfidf:
    """The same result as TfidfVectorizer(min_df=3, max_features=6000, sublinear_tf=True) fitted on the training part, from the shared counts."""
    def __init__(self, words): self.words = words
    def fit_transform(self, runs):
        X = self.words.take(runs); df = np.bincount(X.indices, minlength=X.shape[1]); tf = np.asarray(X.sum(0)).ravel(); k = np.flatnonzero(df >= 3)
        if len(k) > 6000: k = np.sort(k[(-tf[k]).argsort()[:6000]])
        self.keep, self.idf_ = k, np.log((1 + X.shape[0]) / (1 + df[k])) + 1; self.vocabulary_ = {w: i for i, w in enumerate(self.words.vocabulary[k])}; return self._weight(X)
    def _weight(self, X):
        X = X[:, self.keep].tocsr(copy=True); X.data = (np.log(X.data) + 1) * self.idf_[X.indices]; n = np.sqrt(np.bincount(np.repeat(np.arange(X.shape[0]), np.diff(X.indptr)), X.data ** 2, X.shape[0])); X.data /= np.repeat(np.where(n > 0, n, 1), np.diff(X.indptr)); return X
    def transform(self, runs): return self._weight(self.words.take(runs))

class Split:
    """Feature matrices of a training and a test part. Vectoriser, projection and scaler are fitted on the training part."""
    def __init__(self, train, test, text=True, words=None):
        self.train, self.test, self.names = train, test, list(train[0]["names"]); F, G = ([r["X"] for r in q] for q in (train, test))
        if text and words is not None:
            tf = FastTfidf(words); sv = TruncatedSVD(TEXT, random_state=0); A = sv.fit_transform(tf.fit_transform(train)); A = sv.transform(tf.transform(train)); B = sv.transform(tf.transform(test)); cut = lambda M, q: np.split(M, np.cumsum([len(r["docs"]) for r in q])[:-1])
            F, G = [np.c_[f, a] for f, a in zip(F, cut(A, train))], [np.c_[g, b] for g, b in zip(G, cut(B, test))]; self.names += [f"text{k}" for k in range(TEXT)]; self.text = (tf, sv)
        elif text:
            tf = TfidfVectorizer(min_df=3, max_features=6000, sublinear_tf=True, token_pattern=r"[A-Za-z_]{3,}"); sv = TruncatedSVD(TEXT, random_state=0)
            sv.fit(tf.fit_transform([d for r in train for d in r["docs"]])); F, G = ([np.c_[f, sv.transform(tf.transform(r["docs"]))] for f, r in zip(H, q)] for H, q in ((F, train), (G, test)))
            self.names += [f"text{k}" for k in range(TEXT)]; self.text = (tf, sv)
        self.scaler = StandardScaler().fit(np.vstack(F)); self.F, self.G = ([self.scaler.transform(f) for f in H] for H in (F, G))
    def cols(self, drop=(), only=None): return np.array([i for i, k in enumerate(self.names) if (k in only if only else k not in drop)])

def draw(space, seed=0, n=BUDGET):
    """The first configuration is the default of the pilot, the others are random."""
    rng = np.random.default_rng(seed); out = [{k: v[0] for k, v in space.items()}]
    while len(out) < n:
        c = {k: v[rng.integers(len(v))] for k, v in space.items()}
        if c not in out: out.append(c)
    return out

NET = dict(hidden=[16, 8, 12, 20], dropout=[0.3, 0.1, 0.5], lr=[3e-3, 1e-3, 1e-2], wd=[1e-2, 1e-3, 1e-1], epochs=[40, 20, 80], text=[12, 0, 6], loss=["energy", "step", "both"])
SPACE = {"weaver": NET, "flat": NET, "flat_nocontent": NET, "position": {**NET, "text": [0]},
         "gcn": {**NET, "hidden": [64, 16, 32], "layers": [2, 1], "dropout": [0.1, 0.3, 0.5]}, "gru": {**NET, "hidden": [16, 8, 32], "epochs": [40, 20]}, "transformer": {**NET, "hidden": [16, 32], "layers": [1, 2]},
         "lightgbm": dict(objective=["softmax", "binary", "energy"], leaves=[7, 3, 15], lr=[0.05, 0.02, 0.1], trees=[100, 50, 200, 400], leaf=[20, 10, 40], l2=[1.0, 0.0, 10.0], cols=[0.6, 0.3, 1.0], text=[12, 0, 6]),
         "ridge": dict(alpha=[float(a) for a in np.r_[10.0, np.logspace(-2, 4, 60)]], temper=[1.0, 0.5, 0.75, 1.25]),
         "quantile": dict(leaves=[3, 7], lr=[0.05, 0.02, 0.1], trees=[50, 25, 100, 200], leaf=[10, 5, 20], l2=[1.0, 0.0, 10.0], cols=[0.6, 0.3, 1.0])}
KIND = {"weaver": "blame", "flat": "flat", "flat_nocontent": "flat", "position": "flat", "gcn": "gcn"}

def columns(name, split, drop=()):
    return split.cols(only=POSITION) if name == "position" else split.cols(drop=tuple(drop) + (tuple(CONTENT) if name == "flat_nocontent" else ()))

def _active(split, c, cfgs): return [[float(not split.names[i].startswith("text") or int(split.names[i][4:]) < k["text"]) for i in c] for k in cfgs]

def _softmax_runs(s, starts): return np.concatenate([np.exp(x - x.max()) / np.exp(x - x.max()).sum() for x in np.split(s, starts[1:])])

def _objective(kind, starts, y, next_e):
    run = np.repeat(np.arange(len(starts)), np.diff(np.r_[starts, len(y)]))
    def softmax(s, _): p = _softmax_runs(s, starts); return p - y, np.maximum(p * (1 - p), 1e-6)
    def energy(s, _):                                              # gradient and Gauss-Newton curvature of the energy score
        p = _softmax_runs(s, starts); c = np.cumsum(p); c = c - (c[starts] - p[starts])[run]; done = np.cumsum(y) - np.r_[0, np.cumsum(y)[starts[1:] - 1]][run]
        tail = lambda v: (np.add.reduceat(v, starts)[run] - (np.cumsum(v) - (np.cumsum(v)[starts] - v[starts])[run]) + v)      # sum over calls i >= j of the run
        u = 2 * next_e * (c - done); g = p * (tail(u) - np.add.reduceat(u * c, starts)[run])
        h = 2 * p ** 2 * (tail(next_e * (1 - 2 * c)) + np.add.reduceat(next_e * c ** 2, starts)[run]); return 10 * g, np.maximum(10 * h, 1e-4)
    return {"softmax": softmax, "energy": energy}[kind]

def boosted(split, c, seed, cols):
    keep = [i for i in cols if not split.names[i].startswith("text") or int(split.names[i][4:]) < c["text"]]; X = np.vstack([f[:, keep] for f in split.F]); n = np.array([len(f) for f in split.F]); starts = np.r_[0, n.cumsum()[:-1]]
    y = np.zeros(len(X)); y[starts + [r["err"] for r in split.train]] = 1; ne = np.concatenate([np.r_[r["e"][1:], 0.0] for r in split.train])
    par = dict(num_leaves=c["leaves"], learning_rate=c["lr"], min_child_samples=c["leaf"], lambda_l2=c["l2"], feature_fraction=c["cols"], bagging_fraction=0.8, bagging_freq=1, min_sum_hessian_in_leaf=1e-3, seed=seed, verbose=-1, num_threads=N.torch.get_num_threads(), deterministic=True, force_row_wise=True)
    par["objective"] = "binary" if c["objective"] == "binary" else _objective(c["objective"], starts, y, ne)
    m = lgb.train(par, lgb.Dataset(X, y, free_raw_data=False), c["trees"]); return m, keep

def run_features(split):
    """Features of the whole run for direct regression: size, energy profile, and mean and maximum of each call feature."""
    def f(runs, X): return np.array([np.r_[np.log1p(len(x)), np.log1p(sum(c["out"] for c in r["calls"])), np.log1p(sum(c["prompt"] for c in r["calls"])), r["e"].max(), r["e"][-1], r["e"][0], x.mean(0), x.max(0)] for r, x in zip(runs, X)])
    A, B = f(split.train, split.F), f(split.test, split.G); s = StandardScaler().fit(A); return s.transform(A), s.transform(B)

def predict(name, split, cfgs, seeds, drop=()):
    """Predictions for the test part: for each configuration, one item per run (call probabilities or a share distribution)."""
    if name in KIND:
        c = columns(name, split, drop); F, G = [f[:, c] for f in split.F], [g[:, c] for g in split.G]; act = _active(split, c, cfgs); b = N.Flat(split.test, G, name == "gcn")
        P = sum(N.fit(split.train, F, cfgs, s, KIND[name], act).predict(b) for s in seeds) / len(seeds); return [np.split(p, b.start[1:]) for p in P]
    if name in ("gru", "transformer"):
        out = []
        for c in cfgs:
            k = [i for i in split.cols(drop) if not split.names[i].startswith("text") or int(split.names[i][4:]) < c["text"]]; F, G = [f[:, k] for f in split.F], [g[:, k] for g in split.G]
            P = sum(N.predict_sequence(N.fit_sequence(split.train, F, c, s, name), split.test, G)[0] for s in seeds) / len(seeds); out.append(np.split(P, np.cumsum([len(g) for g in G])[:-1]))
        return out
    if name == "lightgbm":
        n = np.array([len(g) for g in split.G]); starts = np.r_[0, n.cumsum()[:-1]]; Z = np.vstack(split.G); out = []
        for c in cfgs:
            P = 0
            for s in seeds: m, k = boosted(split, c, s, columns(name, split, drop)); P = P + _softmax_runs(m.predict(Z[:, k], raw_score=True), starts) / len(seeds)
            out.append(np.split(P, starts[1:]))
        return out
    A, B = split.runs = getattr(split, "runs", None) or run_features(split); w = np.array([r["w"] for r in split.train]); out = []
    for c in cfgs:
        if name == "ridge":                                         # normal model around the ridge estimate: training residuals from a leave-one-out fit
            m = Ridge(alpha=c["alpha"]).fit(A, w); K = A - A.mean(0); H = np.einsum("ij,jk,ik->i", K, np.linalg.pinv(K.T @ K + c["alpha"] * np.eye(K.shape[1])), K) + 1 / len(A)
            res = c["temper"] * (w - m.predict(A)) / np.maximum(1 - H, 1e-2); out.append([M.atoms(np.clip(x + res, 0, 1), np.ones(len(res))) for x in m.predict(B)])
        else:
            q = np.arange(0.05, 1, 0.1); V = np.zeros((len(B), len(q)))
            for s in seeds:
                for j, a in enumerate(q):
                    par = dict(objective="quantile", alpha=a, num_leaves=c["leaves"], learning_rate=c["lr"], min_child_samples=c["leaf"], lambda_l2=c["l2"], feature_fraction=c["cols"], bagging_fraction=0.8, bagging_freq=1, seed=s, verbose=-1, num_threads=N.torch.get_num_threads(), deterministic=True, force_row_wise=True)
                    V[:, j] += lgb.train(par, lgb.Dataset(A, w), c["trees"]).predict(B) / len(seeds)
            out.append([M.atoms(np.clip(np.sort(v), 0, 1), np.ones(len(q))) for v in V])
    return out

def as_distribution(run, x): return x if isinstance(x, tuple) else M.of_calls(run, x)
def constant(train, run): return M.atoms([r["w"] for r in train if r["source"] == run["source"]], np.ones(sum(r["source"] == run["source"] for r in train)))
def rule(run, kind):
    n = len(run["e"]); p = np.zeros(n)
    if kind == "uniform": p[:] = 1 / n
    else: p[{"first": 0, "second": min(1, n - 1), "middle": n // 2, "last": n - 1}[kind]] = 1
    return p
