"""The frozen models on runs that played no part in their design. Predictions are saved before any score is computed.
Usage: python untouched.py <data folder> <trail-swe|tau|longrca>   Results: results/untouched_<name>.json"""
import json, os, sys, time
import numpy as np
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); sys.path.insert(0, ROOT)
from weaver import corpus as C, data as D, evaluate as E, metrics as M, models as Z
from weaver.frozen import Frozen
MODELS = ("weaver", "flat", "lightgbm", "position")

def predictions(runs, train):
    """Frozen models, the shares of the 184 training runs (both systems with equal weight), and fixed rules."""
    F = Frozen(); X = [F.matrix(r) for r in runs]; P = {m: dict(zip([r["key"] for r in runs], F.predict(m, runs, X))) for m in MODELS}
    n = {s: sum(r["source"] == s for r in train) for s in ("captain", "magentic")}; const = M.atoms([r["w"] for r in train], [1 / n[r["source"]] for r in train]); P["constant"] = {r["key"]: const for r in runs}
    for k in E.RULES: P[k] = {r["key"]: Z.rule(r, k) for r in runs}
    return P, F

if __name__ == "__main__":
    root, name = sys.argv[1:]; priv = os.path.join(ROOT, "data", "private"); train = C.load(root, C.CORPORA["main"], priv)
    if name == "longrca":
        from weaver import longrca; runs = longrca.load(root, priv)
    else: runs = C.load(root, (name,), priv)
    out = os.path.join(ROOT, f"results/untouched_{name}.json"); t = time.time(); P, F = predictions(runs, train); C.save(out, pred={}, preds={m: C.pack(p) for m, p in P.items() if m not in E.RULES + ("constant",)}); print("predictions saved", len(runs), "runs", round(time.time() - t, 1), "s")
    systems = sorted({r["source"] for r in runs}); T, info = E.table(runs, np.arange(len(runs)), P)
    for m in T:                                                            # interval level fixed before the test, from the training corpus
        l = F.meta["models"][m]["level"] if m in MODELS else 0.8; iv = [M.interval(d, l) for d in T[m]["d"]]; T[m].update(cinside=np.array([M.covered(d, r["w"], l) for d, r in zip(T[m]["d"], runs)], float), cwidth=np.array([b - a for a, b in iv]), clo=np.array([a for a, _ in iv]), chi=np.array([b for _, b in iv]))
    S = E.summary(T, info, systems); B = [dict(a="weaver", b=b, metric=k, **E.compare(T, info, "weaver", b, systems, k)) for b in ("position", "lightgbm", "flat", "constant") for k in ("crps", "mae")]
    j = json.load(open(out)); j.update(runs=len(runs), calls=sum(len(r["calls"]) for r in runs), systems=systems, summary=S, comparisons=B, rows={m: {k: np.round(T[m][k], 6).tolist() for k in ("crps", "mae", "role", "exact", "median", "mean", "clo", "chi", "inside", "cinside")} for m in T}, info={k: (np.round(v, 6) if v.dtype.kind == "f" else v).tolist() for k, v in info.items() if k != "fold"}); json.dump(j, open(out, "w"))
    for m in sorted(S, key=lambda m: S[m]["mean"]["crps"]): o = S[m]; print(m.ljust(10), *(f"{o[s]['crps']:.3f}" for s in systems), "| mean CRPS %.4f MAE %.3f role %.3f exact %.3f | cover %.2f/%.2f width %.2f/%.2f bias %.2f" % tuple(o["mean"][k] for k in ("crps", "mae", "role", "exact", "inside", "cinside", "width", "cwidth", "bias")))
    for x in B: print(x["b"], x["metric"], *(round(x[k], 4) for k in ("diff", "lo", "hi", "p")))
