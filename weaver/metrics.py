"""A prediction is a distribution of the wasted share: sorted values and their probabilities. All scores come from it."""
import numpy as np
from .features import role

def atoms(values, probs):
    v, p = np.asarray(values, float), np.asarray(probs, float); o = np.argsort(v, kind="stable"); return v[o], p[o] / p.sum()

def of_calls(run, p): return atoms(run["tail"], p)          # call i implies the share that follows it

def crps(d, w):
    """Integral of (F(x) - 1[x >= w])^2 over x."""
    v, p = d; g = np.sort(np.append(v, w)); x = g[:-1]; F = np.append(0, np.cumsum(p))[np.searchsorted(v, x, "right")]
    return float((np.diff(g) * (F - (x >= w)) ** 2).sum())

def crps_calls(run, p):
    """Closed form of Proposition 2."""
    return float((run["e"][1:] * (np.cumsum(p)[:-1] - (np.arange(len(p) - 1) >= run["err"])) ** 2).sum())

def quantile(d, a): v, p = d; return float(v[min(int(np.searchsorted(np.cumsum(p), a - 1e-12)), len(v) - 1)])
def interval(d, level=0.8): return quantile(d, (1 - level) / 2), quantile(d, (1 + level) / 2)
def mean(d): return float(d[0] @ d[1])

def level_needed(d, w, tol=1e-9):
    """Smallest nominal level whose central interval contains w."""
    v, p = d; at, below = p[v <= w + tol].sum(), p[v < w - tol].sum(); return float(min(1.0, max(0.0, 1 - 2 * at, 2 * below - 1)))

def conformal_level(levels, target=0.8):
    s = np.sort(levels); k = int(np.ceil((len(s) + 1) * target)); return float(s[k - 1]) if k <= len(s) else 1.0

def covered(d, w, level=0.8, tol=1e-9): lo, hi = interval(d, level); return lo - tol <= w <= hi + tol

def waste_by_call(run, d):
    """Expected share of the run spent in each call after the error. The wasted energy is always the end of the run."""
    v, p = d; lo, hi = run["tail"], run["tail"] + run["e"]; return (np.clip(v[None], lo[:, None], hi[:, None]) - lo[:, None]) @ p

def roles(run, names=None): return np.array(run["roles"]) if "roles" in run else np.array([str(c["agent"]) for c in run["calls"]])

def role_error(run, d):
    """Half the sum over roles of |expected - annotated| energy after the error, in shares of the run."""
    a = waste_by_call(run, d); b = np.where(np.arange(len(a)) > run["err"], run["e"], 0.0); r = roles(run)
    return 0.5 * sum(abs(a[r == x].sum() - b[r == x].sum()) for x in set(r))

def score(run, d, p=None):
    lo, hi = interval(d); w = run["w"]
    return dict(crps=crps(d, w), mae=abs(quantile(d, 0.5) - w), role=role_error(run, d), inside=float(covered(d, w)), width=hi - lo,
                mean=mean(d), median=quantile(d, 0.5), level=level_needed(d, w), exact=np.nan if p is None else float(int(np.argmax(p)) == run["err"]))
