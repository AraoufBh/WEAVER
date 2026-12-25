"""Smoke test of about one minute that needs no log: the score of the article is computed again from the saved predictions, a new log is read,
and WEAVER is trained on the feature files of one fold. Usage: python scripts/smoke.py"""
import json, os, subprocess, sys, time
import numpy as np
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); sys.path.insert(0, ROOT); t = time.time()
from weaver import corpus as C, evaluate as E, metrics as M, models as Z, cli
runs = {c: C.read_features(C.CORPORA[c]) for c in ("main", "trail")}; stored = json.load(open(os.path.join(ROOT, "results/main_salt0.json")))["summary"]
for m in ("weaver", "flat", "lightgbm", "position"):
    P = {c: C.read(os.path.join(ROOT, f"results/cv/{c}_salt0/{m}.json"))["pred"] for c in runs}; s = float(np.mean([np.mean([M.crps_calls(r, P[c][r["key"]]) for r in R if r["source"] == a]) for c, R in runs.items() for a in C.CORPORA[c]]))
    assert abs(s - stored[m]["mean"]["crps"]) < 1e-5, m; print(f"{m:9s} mean energy score {s:.4f}, as stored")
r = cli.main([os.path.join(ROOT, "examples", "example_log.json")]); assert 0 <= r["share_after_error"]["interval_80"][0] <= r["share_after_error"]["median"] <= r["share_after_error"]["interval_80"][1] <= 1
R = runs["main"]; tr, te = [r for r in R if C.fold(r) != 0], [r for r in R if C.fold(r) == 0]; sp = Z.Split(tr, te, text=False); p = Z.predict("weaver", sp, [dict(hidden=20, dropout=0.3, lr=0.003, wd=0.1, epochs=20, text=0, loss="energy")], range(3))[0]
a, b = np.mean([M.crps_calls(r, x) for r, x in zip(te, p)]), np.mean([M.crps(Z.constant(tr, r), r["w"]) for r in te]); print(f"one fold, trained now: WEAVER {a:.3f}, constant {b:.3f}"); assert a < b
print(f"smoke test passed in {time.time() - t:.0f} s")
