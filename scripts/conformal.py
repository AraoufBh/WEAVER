"""Nested calibration: for each outer fold, the levels come from models that saw neither the calibration run's fold nor the test fold.
Usage: python conformal.py <data folder> <main|trail|longrca> <seeds> <model> [...]   Results: results/conformal/<corpus>/<model>.json"""
import json, os, sys, time
import numpy as np
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); sys.path.insert(0, ROOT)
from weaver import corpus as C, evaluate as E, longrca, metrics as M, models as Z
if __name__ == "__main__":
    root, corpus, k, *models = sys.argv[1:]; priv = os.path.join(ROOT, "data", "private"); runs = longrca.load(root, priv) if corpus == "longrca" else C.load(root, C.CORPORA[corpus], priv); folds = np.array([C.fold(r) for r in runs]); K = sorted(set(folds)); words = Z.Words(runs); t = time.time(); res = {m: {} for m in models}
    cfg = {m: json.load(open(os.path.join(ROOT, f"results/cv/{corpus}_salt0/{m}.json")))["configs"] for m in models if m not in E.RULES + ("constant",)}
    for a, f in enumerate(K):
        lv = {m: {} for m in models}
        for g in K:
            if g == f: continue
            tr = [r for r, x in zip(runs, folds) if x not in (f, g)]; ca = [r for r, x in zip(runs, folds) if x == g]; sp = Z.Split(tr, ca, words=words) if cfg else None
            for m in models:
                p = [Z.constant(tr, r) for r in ca] if m == "constant" else [Z.rule(r, m) for r in ca] if m in E.RULES else Z.predict(m, sp, [cfg[m][a]], range(int(k)))[0]
                for r, x in zip(ca, p): lv[m].setdefault(r["source"], []).append(M.level_needed(Z.as_distribution(r, x), r["w"]))
        for m in models: res[m][int(f)] = {s: dict(level=M.conformal_level(v), n=len(v), needed=[round(x, 7) for x in sorted(v)]) for s, v in lv[m].items()}
        print(corpus, "calibration fold", f, round(time.time() - t), "s", flush=True)
    for m in models: C.save(os.path.join(ROOT, f"results/conformal/{corpus}/{m}.json"), pred={}, seeds=int(k), levels=res[m])
