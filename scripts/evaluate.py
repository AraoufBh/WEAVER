"""Main comparison (experiment 4) and calibration (experiment 8) from the saved predictions.
Usage: python evaluate.py <data folder> [salt]   Results: results/main_salt<k>.json, results/scores_salt<k>.csv"""
import csv, json, os, sys
import numpy as np
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); sys.path.insert(0, ROOT)
from weaver import corpus as C, evaluate as E, metrics as M
SYSTEMS = ["captain", "magentic", "trail-gai"]

if __name__ == "__main__":
    root, salt = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 0; parts = []
    for c in ("main", "trail"): runs = C.load(root, C.CORPORA[c], os.path.join(ROOT, "data", "private")); P, f = E.collect(c, salt, runs, ROOT); parts.append(E.table(runs, f, P, levels=os.path.join(ROOT, "results", "conformal", c) if salt == 0 else None))
    T, info = E.merge(parts); S = E.summary(T, info, SYSTEMS); A = E.family([dict(a="weaver", b=b, **E.compare(T, info, "weaver", b, SYSTEMS)) for b in ("position", "lightgbm") if b in T])
    X = E.family([dict(a="weaver", b=b, metric=k, **E.compare(T, info, "weaver", b, SYSTEMS, k)) for b in T if b not in ("weaver",) + E.RULES[:3] for k in ("crps", "mae") if (b, k) not in (("position", "crps"), ("lightgbm", "crps"))])
    G = [dict(a=a, b=b, metric="crps", **E.compare(T, info, a, b, SYSTEMS)) for a, b in (("gcn", "flat"), ("gcn", "position"), ("gcn", "lightgbm"), ("transformer", "flat"), ("transformer", "position"), ("transformer", "lightgbm"), ("transformer", "gcn"), ("gru", "flat"), ("gru", "position"), ("gru", "lightgbm"), ("flat", "position"), ("flat", "lightgbm"), ("flat", "flat_nocontent"), ("lightgbm", "position")) if a in T and b in T]      # description only, outside the three families
    levels = np.arange(0.1, 1.0, 0.1); cal = {m: {s: [float(np.mean([M.covered(d, w, l) for d, w, q in zip(T[m]["d"], info["w"], info["source"]) if q == s])) for l in levels] for s in SYSTEMS} for m in T if m in ("weaver", "position", "lightgbm", "constant")}
    place = lambda s: os.path.join(ROOT, "results", "conformal", "trail" if s.startswith("trail") else "main"); after = {m: c for m in ("weaver", "position", "lightgbm", "constant") if salt == 0 and m in T and (c := E.calibrated_coverage(T, info, m, place, SYSTEMS, levels))}
    json.dump(dict(salt=salt, summary=S, primary=A, exploratory=X, others=G, calibration=dict(levels=levels.tolist(), coverage=cal, calibrated=after)), open(os.path.join(ROOT, f"results/main_salt{salt}.json"), "w"), indent=1)
    with open(os.path.join(ROOT, f"results/scores_salt{salt}.csv"), "w", newline="") as h:
        w = csv.writer(h); cols = ["crps", "mae", "role", "exact", "median", "mean", "lo", "hi", "clo", "chi"]; w.writerow(["model", "source", "key", "question", "fold", "share", "joules"] + cols)
        for m, t in T.items():
            for i in range(len(info["w"])): w.writerow([m, info["source"][i], info["key"][i], info["q"][i], int(info["fold"][i]), round(float(info["w"][i]), 6), round(float(info["J"][i]), 3)] + [round(float(t[c][i]), 6) for c in cols])
    print("model".ljust(16), "CRPS " + " ".join(s[:7].rjust(7) for s in SYSTEMS), "  mean |  MAE capt  mage  trai | role | cov raw/conf | width raw/conf | bias | exact")
    for m in sorted(S, key=lambda m: S[m]["mean"]["crps"]):
        o = S[m]; f = lambda k: " ".join(f"{o[s][k]:.3f}" for s in SYSTEMS); print(m.ljust(16), f("crps"), f"{o['mean']['crps']:.4f} | {f('mae')} | {f('role')} | {o['mean']['inside']:.2f}/{o['mean']['cinside']:.2f} | {o['mean']['width']:.2f}/{o['mean']['cwidth']:.2f} | {f('bias')} | {f('exact')}")
    for x in G: print("other", x["a"], x["b"], {k: round(x[k], 4) for k in ("diff", "lo", "hi", "p")})
    for x in A: print("primary", x["b"], {k: round(x[k], 4) for k in ("diff", "lo", "hi", "p", "p_holm")}, {s: [round(v[k], 4) for k in ("diff", "lo", "hi")] for s, v in x["by"].items()})
