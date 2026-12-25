"""Scores per run, conformal intervals from other questions, summaries per system and paired comparisons."""
import glob, json, os
import numpy as np
from . import corpus as C, data as D, metrics as M, models as Z, stats as S

NAMES = {"constant": "Constant", "first": "First call", "second": "Second call", "middle": "Middle call", "last": "Last call", "uniform": "All calls equal", "position": "Position only", "ridge": "Ridge on run features",
         "quantile": "Quantile boosting on run features", "lightgbm": "LightGBM per call", "flat_nocontent": "Network, no graph information", "flat": "Network, content features", "gru": "Recurrent network", "transformer": "Transformer",
         "gcn": "Graph convolution, AFANet style", "weaver": "WEAVER"}
RULES = ("first", "second", "middle", "last", "uniform"); METRICS = ("crps", "mae", "role", "inside", "width", "exact")

def simple(runs, folds):
    """Baselines without training: the shares of the other folds of the same system, and fixed rules."""
    out = {k: {r["key"]: Z.rule(r, k) for r in runs} for k in RULES}
    out["constant"] = {r["key"]: Z.constant([x for x, g in zip(runs, folds) if g != f], r) for r, f in zip(runs, folds)}; return out

def collect(corpus, salt, runs, root):
    folds = np.array([C.fold(r, salt) for r in runs]); P = simple(runs, folds)
    for f in sorted(glob.glob(os.path.join(root, "results", "cv", f"{corpus}_salt{salt}", "*.json"))): P[os.path.basename(f)[:-5]] = C.read(f)["pred"]
    return P, folds

def table(runs, folds, P, joules=None, levels=None):
    """One dictionary of arrays per model, rows in the order of the runs. levels: folder with the nested calibration of each model."""
    src = np.array([r["source"] for r in runs]); J = np.array([D.energy(r).sum() for r in runs]) if joules is None else joules; T = {}
    for m, pred in P.items():
        rows = []
        for r in runs: x = pred[r["key"]]; d = Z.as_distribution(r, x); rows.append(M.score(r, d, None if isinstance(x, tuple) else x) | dict(d=d))
        t = {k: np.array([x[k] for x in rows]) for k in rows[0] if k != "d"}; t["d"] = [x["d"] for x in rows]
        g = levels and os.path.join(levels, m + ".json")
        if g and os.path.exists(g): L = json.load(open(g))["levels"]; lv = np.array([L[str(int(f))][s]["level"] for s, f in zip(src, folds)])
        else: lv = np.full(len(runs), np.nan if levels else 0.8)
        known = not np.isnan(lv).any(); lv = np.where(np.isnan(lv), 0.8, lv); iv = np.array([M.interval(d, l) for d, l in zip(t["d"], lv)])
        t.update(clevel=lv, cinside=np.array([M.covered(d, r["w"], l) for d, r, l in zip(t["d"], runs, lv)], float) if known else np.full(len(runs), np.nan), cwidth=iv[:, 1] - iv[:, 0] if known else np.full(len(runs), np.nan), lo=np.array([M.interval(d)[0] for d in t["d"]]), hi=np.array([M.interval(d)[1] for d in t["d"]]), clo=iv[:, 0], chi=iv[:, 1])
        T[m] = t
    info = dict(source=src, q=np.array([r["q"] for r in runs]), key=np.array([r["key"] for r in runs]), w=np.array([r["w"] for r in runs]), J=J, fold=folds); return T, info

def calibrated_coverage(T, info, m, folder, systems, targets):
    """Observed coverage of the calibrated interval for several nominal levels, per system. None when the calibration scores were not saved. folder: function from a system to the folder of its corpus."""
    out = {}
    for s in systems:
        f = os.path.join(folder(s), m + ".json"); L = json.load(open(f))["levels"] if os.path.exists(f) else {}; k = np.where(info["source"] == s)[0]
        if not L or any("needed" not in v.get(s, {}) for v in L.values()): return None
        out[s] = [float(np.mean([M.covered(T[m]["d"][i], info["w"][i], M.conformal_level(L[str(int(info["fold"][i]))][s]["needed"], a)) for i in k])) for a in targets]
    return out

def merge(parts):
    """Joins the tables of several corpora, keeping the models present in all of them."""
    keep = [m for m in parts[0][0] if all(m in t for t, _ in parts)]; info = {k: np.concatenate([i[k] for _, i in parts]) for k in parts[0][1]}
    return {m: {k: (sum((t[m][k] for t, _ in parts), []) if k == "d" else np.concatenate([t[m][k] for t, _ in parts])) for k in parts[0][0][m]} for m in keep}, info

def summary(T, info, systems):
    out = {}
    for m, t in T.items():
        o = {}
        for s in systems:
            k = info["source"] == s; o[s] = {x: float(np.mean(t[x][k])) for x in METRICS + ("cinside", "cwidth")}; o[s]["bias"] = float((t["mean"][k] * info["J"][k]).sum() / (info["w"][k] * info["J"][k]).sum() - 1)
        o["mean"] = {x: float(np.mean([o[s][x] for s in systems])) for x in o[systems[0]]}
        k = np.isin(info["source"], systems); o["mean"]["crps_ci"] = S.bootstrap(t["crps"][k], info["source"][k], info["q"][k], n=2000); out[m] = o
    return out

def compare(T, info, a, b, systems, metric="crps"):
    k = np.isin(info["source"], systems); d = S.compare(T[a][metric][k], T[b][metric][k], info["source"][k], info["q"][k]); d["by"] = {}
    for s in systems: j = info["source"] == s; d["by"][s] = S.compare(T[a][metric][j], T[b][metric][j], info["source"][j], info["q"][j])
    return d

def family(pairs):
    for x, p in zip(pairs, S.holm([x["p"] for x in pairs])): x["p_holm"] = float(p)
    return pairs
