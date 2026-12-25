"""Baselines that were tested on new systems after the untouched check of the frozen models, because they led the main comparison.
The configuration is chosen on the training systems as for the frozen models; no label of a new system is used.
Usage: python added.py <data folder> <gcn|transformer|gru> [...]   Results: results/added_<model>.json"""
import json, os, sys
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "scripts"))
from weaver import corpus as C, longrca
from transfer import one
if __name__ == "__main__":
    root, *models = sys.argv[1:]; priv = os.path.join(ROOT, "data", "private"); main, trail, tau, long = (C.load(root, C.CORPORA["main"], priv), C.load(root, C.CORPORA["trail"], priv), C.load(root, ("tau",), priv), longrca.load(root, priv)); asked = {r["q"] for r in trail}; cap, mag = ([r for r in main if r["source"] == s] for s in ("captain", "magentic")); qc, qm = {r["q"] for r in cap}, {r["q"] for r in mag}
    tests = {"Who&When to TRAIL": ([r for r in main if r["q"] not in asked], trail), "CaptainAgent to Magentic-One": ([r for r in cap if r["q"] not in qm], mag), "Magentic-One to CaptainAgent": ([r for r in mag if r["q"] not in qc], cap), "Who&When to new systems": (main, tau + long)}
    for m in models:
        path = os.path.join(ROOT, f"results/added_{m}.json"); res = json.load(open(path))["results"] if os.path.exists(path) else {}
        for name, (train, test) in tests.items():
            if name not in res: res[name] = one(f"{m}: {name}", train, test, models=(m,)); C.save(path, pred={}, results=res)
