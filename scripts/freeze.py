"""Freeze: choose one configuration per model by five-fold cross-validation on all 184 Who&When runs, then train ten seeds on all of them.
Usage: python freeze.py <data folder>   Results: models/*.npz, models/frozen.json, results/frozen_oof.json"""
import hashlib, json, os, sys
import numpy as np
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "scripts"))
from weaver import corpus as C, metrics as M, models as Z, nets as N, stats
from run_cv import choose
SEEDS = list(range(10)); MODELS = ("weaver", "flat", "position", "lightgbm")
token = lambda w: hashlib.sha1(w.encode()).hexdigest()[:12]                     # words are stored as hashes

def export(split, path):
    """Scaler and text projection of the frozen models, without any word in clear."""
    tf, sv = split.text; v = sorted(tf.vocabulary_.items(), key=lambda x: x[1]); np.savez_compressed(path, names=split.names, mean=split.scaler.mean_, scale=split.scaler.scale_, tokens=[token(w) for w, _ in v], idf=tf.idf_, components=sv.components_)

if __name__ == "__main__":
    root = sys.argv[1]; runs = C.load(root, C.CORPORA["main"], os.path.join(ROOT, "data", "private")); folds = np.array([C.fold(r) for r in runs]); K = sorted(set(folds)); out = os.path.join(ROOT, "models"); os.makedirs(out, exist_ok=True)
    inner = {g: Z.Split([r for r, a in zip(runs, folds) if a != g], [r for r, a in zip(runs, folds) if a == g]) for g in K}; full = Z.Split(runs, runs[:1]); export(full, f"{out}/preprocessing.npz"); cfg, oof, note = {}, {}, {}
    for m in MODELS:
        c, s = choose(m, runs, runs, K, inner); cfg[m] = c; pred = {}
        for g in K:
            for r, x in zip(inner[g].test, Z.predict(m, inner[g], [c], SEEDS)[0]): pred[r["key"]] = x
        oof[m] = C.pack(pred); lv = [M.level_needed(M.of_calls(r, pred[r["key"]]), r["w"]) for r in runs]; cols = Z.columns(m, full)
        note[m] = dict(config=c, inner=s, columns=[full.names[i] for i in cols], level=M.conformal_level(lv), oof_crps={x: float(np.mean([M.crps_calls(r, pred[r["key"]]) for r in runs if r["source"] == x])) for x in ("captain", "magentic")})
        if m == "lightgbm":
            for k in SEEDS: b, keep = Z.boosted(full, c, k, cols); b.save_model(f"{out}/lightgbm_{k}.txt")
            note[m]["keep"] = [int(i) for i in keep]
        else:
            act = Z._active(full, cols, [c]); nets = [N.fit(runs, [f[:, cols] for f in full.F], [c], k, Z.KIND[m], act) for k in SEEDS]; note[m]["parameters"] = nets[0].parameters()
            np.savez_compressed(f"{out}/{m}.npz", active=np.array(act), **{f"{p}": np.concatenate([n.p[p].detach().numpy() for n in nets]) for p in nets[0].p})
        print(m, c, {k: round(v, 4) for k, v in note[m]["oof_crps"].items()}, "level", round(note[m]["level"], 3), note[m].get("parameters"), flush=True)
    json.dump(dict(training="184 failures of Who&When (CaptainAgent, Magentic-One)", seeds=SEEDS, models=note), open(f"{out}/frozen.json", "w"), indent=1); C.save(os.path.join(ROOT, "results/frozen_oof.json"), pred={}, oof=oof)
