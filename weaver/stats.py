"""Paired comparisons clustered by question. Differences are averaged within each system, then over systems."""
import numpy as np

def _table(diff, system, question):
    S, s = np.unique(system, return_inverse=True); Q, q = np.unique(question, return_inverse=True); D, N = np.zeros((len(Q), len(S))), np.zeros((len(Q), len(S)))
    np.add.at(D, (q, s), diff); np.add.at(N, (q, s), 1); return D, N

def _mean(D, N):
    with np.errstate(invalid="ignore", divide="ignore"): return np.nanmean(D / N, -1)

def estimate(x, system, question): D, N = _table(np.asarray(x, float), system, question); return float(_mean(D.sum(0), N.sum(0)))

def bootstrap(x, system, question, n=5000, seed=0, level=0.95):
    """Percentile interval over questions."""
    D, N = _table(np.asarray(x, float), system, question); rng = np.random.default_rng(seed); out = np.empty(n)
    for k in range(n):
        c = np.bincount(rng.integers(0, len(D), len(D)), minlength=len(D)); out[k] = _mean(c @ D, c @ N)
    return tuple(float(v) for v in np.nanquantile(out, [(1 - level) / 2, (1 + level) / 2]))

def permutation(x, system, question, n=10000, seed=0):
    """Two-sided sign-flip test over questions."""
    D, N = _table(np.asarray(x, float), system, question); tot = N.sum(0); obs = abs(_mean(D.sum(0), tot)); rng = np.random.default_rng(seed)
    flips = rng.integers(0, 2, (n, len(D))) * 2 - 1; return float((1 + (np.abs(_mean(flips @ D, tot)) >= obs - 1e-15).sum()) / (n + 1))

def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); adj = np.empty(len(p)); run = 0.0
    for k, i in enumerate(o): run = max(run, (len(p) - k) * p[i]); adj[i] = min(1.0, run)
    return adj

def compare(a, b, system, question):
    d = np.asarray(a, float) - np.asarray(b, float); lo, hi = bootstrap(d, system, question)
    return dict(diff=estimate(d, system, question), lo=lo, hi=hi, p=permutation(d, system, question))
