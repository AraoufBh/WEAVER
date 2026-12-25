"""Experiment 6: training on some systems, testing on others. The configuration is chosen inside the training systems.
Usage: python transfer.py <data folder> <who|longrca>   Results: results/transfer_<name>.json"""
import json, os, sys, time
import numpy as np
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "scripts"))
from weaver import corpus as C, longrca, models as Z
from run_cv import choose
MODELS = ("weaver", "flat", "position", "lightgbm")

def one(name, train, test, seeds=range(10), models=MODELS, fixed=None):
    folds = np.array([C.fold(r) for r in train]); K = sorted(set(folds)); words = Z.Words(train + test); inner = {} if fixed else {g: Z.Split([r for r, a in zip(train, folds) if a != g], [r for r, a in zip(train, folds) if a == g], words=words) for g in K}; sp = Z.Split(train, test, words=words); out = {}; t = time.time()
    n = {s: sum(r["source"] == s for r in train) for s in {r["source"] for r in train}}; from weaver import metrics as M; const = M.atoms([r["w"] for r in train], [1 / n[r["source"]] for r in train])
    for m in models: c = fixed[m] if fixed else choose(m, train, train, K, inner)[0]; out[m] = dict(config=c, pred=C.pack(dict(zip([r["key"] for r in test], Z.predict(m, sp, [c], list(seeds))[0]))))
    out["constant"] = dict(config=None, pred=C.pack({r["key"]: const for r in test})); print(name, len(train), len(test), round(time.time() - t), "s", flush=True); return out

if __name__ == "__main__":
    root, which = sys.argv[1:]; priv = os.path.join(ROOT, "data", "private"); res = {}; path = os.path.join(ROOT, f"results/transfer_{which}.json")
    if os.path.exists(path): res = json.load(open(path))["results"]
    if which == "who":
        main, trail = C.load(root, C.CORPORA["main"], priv), C.load(root, C.CORPORA["trail"], priv); asked = {r["q"] for r in trail}; cap, mag = ([r for r in main if r["source"] == s] for s in ("captain", "magentic")); qc, qm = {r["q"] for r in cap}, {r["q"] for r in mag}
        res["Who&When to TRAIL"] = one("to trail", [r for r in main if r["q"] not in asked], trail); res["CaptainAgent to Magentic-One"] = one("to magentic", [r for r in cap if r["q"] not in qm], mag); res["Magentic-One to CaptainAgent"] = one("to captain", [r for r in mag if r["q"] not in qc], cap)
    else:
        runs = longrca.load(root, priv); frozen = {m: v["config"] for m, v in json.load(open(os.path.join(ROOT, "models/frozen.json")))["models"].items()}      # configurations chosen on Who&When
        for s in longrca.SOURCES:
            if f"to {s}" in res: continue
            res[f"to {s}"] = one(s, [r for r in runs if r["source"] != s], [r for r in runs if r["source"] == s], range(3), fixed=frozen); C.save(path, pred={}, results=res)
    C.save(path, pred={}, results=res)
