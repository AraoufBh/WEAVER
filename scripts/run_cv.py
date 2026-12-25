"""Nested cross-validation: 20 configurations per model chosen in the training folds, then ten seeds averaged.
Usage: python run_cv.py <data folder> <main|trail|longrca> <salt> <model> [<model> ...]   Results: results/cv/<corpus>_salt<k>/<model>.json"""
import json, os, sys, time
import numpy as np
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); sys.path.insert(0, ROOT)
from weaver import corpus as C, metrics as M, models as Z

def choose(name, runs, tr, folds, splits, seeds=(100, 101), space=None, drop=()):
    """Mean over systems of the validation energy score for each configuration."""
    cfgs = Z.draw(space or Z.SPACE[name]); seeds = seeds[:1] if name in ("lightgbm", "quantile", "ridge", "gru", "transformer") or len(runs) > 500 else seeds; S = [[] for _ in cfgs]; src = []
    for g in folds:
        sp = splits[g]; P = Z.predict(name, sp, cfgs, seeds, drop); src += [r["source"] for r in sp.test]
        for k, p in enumerate(P): S[k] += [M.crps(Z.as_distribution(r, x), r["w"]) for r, x in zip(sp.test, p)]
    src = np.array(src); s = np.mean([np.array(S)[:, src == a].mean(1) for a in sorted(set(src))], 0); return cfgs[int(s.argmin())], s.round(5).tolist()

def nested(runs, salt, models, out, seeds=range(10), log=print):
    """One file per model and outer fold as soon as it exists, then one merged file per model."""
    words = Z.Words(runs); folds = np.array([C.fold(r, salt) for r in runs]); K = sorted(set(folds)); todo = [m for m in models if not os.path.exists(f"{out}/{m}.json")]; t0 = time.time()
    for f in K:
        need = [m for m in todo if not os.path.exists(f"{out}/parts/{m}_{f}.json")]
        if not need: continue
        tr = [r for r, a in zip(runs, folds) if a != f]; te = [r for r, a in zip(runs, folds) if a == f]; fa = folds[folds != f]
        inner = {g: Z.Split([r for r, a in zip(tr, fa) if a != g], [r for r, a in zip(tr, fa) if a == g], words=words) for g in sorted(set(fa))}; outer = Z.Split(tr, te, words=words)
        for m in need:
            c, s = choose(m, runs, tr, sorted(inner), inner); C.save(f"{out}/parts/{m}_{f}.json", config=c, inner=s, pred=C.pack({r["key"]: x for r, x in zip(te, Z.predict(m, outer, [c], list(seeds))[0])}))
        log(f"salt {salt} fold {f} {time.time() - t0:.0f} s", flush=True)
    for m in todo:
        q = [json.load(open(f"{out}/parts/{m}_{f}.json")) for f in K]; C.save(f"{out}/{m}.json", model=m, salt=salt, configs=[x["config"] for x in q], inner=[x["inner"] for x in q], pred={k: v for x in q for k, v in x["pred"].items()})

if __name__ == "__main__":
    root, corpus, salt, *models = sys.argv[1:]
    from weaver import longrca
    priv = os.path.join(ROOT, "data", "private"); runs = longrca.load(root, priv) if corpus == "longrca" else C.load(root, C.CORPORA[corpus], priv); nested(runs, int(salt), models, os.path.join(ROOT, "results", "cv", f"{corpus}_salt{salt}"))
