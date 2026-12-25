"""Recomputes the main table from the saved token counts and probabilities, without the package: shares, both ranges, and the score by its definition as an integral."""
import json, os
import numpy as np
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
def load(p): return json.load(open(os.path.join(R, p)))

def crps(x, p, y):
    """Integral over [0, 1] of (F(u) - 1[u >= y])^2; F is constant between neighboring points."""
    u = np.unique(np.r_[0, 1, x, y]); return sum((b - a) * (p[x <= a + 1e-15].sum() - (a >= y - 1e-15)) ** 2 for a, b in zip(u[:-1], u[1:]))

def test_main_table():
    S, shares = load("results/main_salt0.json")["summary"], load("results/measure.json")["systems"]
    for s, c in (("captain", "main"), ("magentic", "main"), ("trail-gai", "trail")):
        z = np.load(os.path.join(R, "data", "features", s + ".npz")); a = np.r_[0, np.cumsum(z["nodes"])]; P = {m: load(f"results/cv/{c}_salt0/{m}.json")["pred"] for m in ("weaver", "flat", "position", "lightgbm", "gcn")}; out = {m: [] for m in P}; W, lo, hi = [], [], []
        for i, k in enumerate(z["key"]):
            n, f, c_, _, o = z["counts"][a[i]:a[i + 1]].T.astype(float); t = z["err"][i]; e = 30.50 * f + 1.36 * c_ + 967 * o; w = np.array([e[j + 1:].sum() for j in range(len(e))]) / e.sum(); W.append(w[t]); v = [x[t + 1:].sum() / x.sum() for x in (n, f, c_, o) if x.sum() > 0]; lo.append(min(v)); hi.append(max(v))
            for m in P: p = np.array(P[m][str(k)]); out[m].append(crps(w, p / p.sum(), w[t]))
        assert np.allclose([np.mean(W), np.mean(lo), np.mean(hi)], [shares[s][x] for x in ("mean", "low", "high")], atol=1e-9)
        for m in P: assert abs(np.mean(out[m]) - S[m][s]["crps"]) < 1e-6, (s, m)
