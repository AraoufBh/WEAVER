"""Experiment 11: the 4,168 runs that StepFinder's authors rewrote with an LLM, added to the training folds without shared questions.
Usage: python stepfinder.py <data folder>   Results: results/stepfinder.json"""
import glob, json, os, pickle, sys, time
import numpy as np
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); sys.path.insert(0, ROOT)
from weaver import corpus as C, data as D, features as F, metrics as M, models as Z, stats as S

def rewritten(history):
    """Rewritten Magentic-One runs are plain chats without ledgers: every message of an agent is one call that reads the chat so far."""
    calls, ctx, last = [], 0, max(i for i, h in enumerate(history) if h["role"] == "assistant")
    for i, h in enumerate(history):
        x = h["content"]
        if h["role"] == "assistant":
            a = h["name"]; c = dict(rec=i, agent=a, text=x, out=D.tok(x), prompt=ctx + (D.TOOLS if a in ("WebSurfer", "FileSurfer") else D.SMALL), n=1)
            if a == "Orchestrator": c["kind"] = 0 if not calls else 2 if i == last else 1          # plan, instruction, final answer
            calls.append(c)
        ctx += D.tok(x)
    return calls

def load(root, cache):
    if os.path.exists(cache): return pickle.load(open(cache, "rb"))
    runs = []
    for part, s in (("Algorithm-Generated", "captain"), ("Hand-Crafted", "magentic")):
        for f in sorted(glob.glob(f"{root}/StepFinder/data/{part}/train/*.json")):
            j = json.load(open(f)); H = j["history"]
            try: calls = D.captain(H, {}) if s == "captain" else rewritten(H); r = D.finish(dict(source=s, id="stepfinder/" + os.path.basename(f), question=j["question"], agent=j["mistake_agent"]), calls, int(j["mistake_step"]))
            except Exception: continue
            if len(calls) > 1 and D.energy(r).sum() > 0: F.prepare([r]); r.update(key=C.key(r), q=C.question_key(r)); runs.append(r)
    pickle.dump(runs, open(cache, "wb")); return runs

if __name__ == "__main__":
    root = sys.argv[1]; priv = os.path.join(ROOT, "data", "private"); extra = load(root, os.path.join(priv, "runs_stepfinder.pkl")); runs = C.load(root, C.CORPORA["main"], priv); folds = np.array([C.fold(r) for r in runs]); K = sorted(set(folds)); t = time.time()
    n = {s: sum(r["source"] == s for r in extra) for s in ("captain", "magentic")}; print("rewritten runs", n, "mean share", {s: round(float(np.mean([r["w"] for r in extra if r["source"] == s])), 3) for s in n}, flush=True); out = dict(runs=n, share={s: float(np.mean([r["w"] for r in extra if r["source"] == s])) for s in n}, pred={}); words = Z.Words(runs + extra)
    for m in ("weaver", "lightgbm"):
        cfg = json.load(open(os.path.join(ROOT, f"results/cv/main_salt0/{m}.json")))["configs"]; pred = {}
        for f, c in zip(K, cfg):
            te = [r for r, a in zip(runs, folds) if a == f]; ask = {r["q"] for r in te}; tr = [r for r, a in zip(runs, folds) if a != f] + [r for r in extra if r["q"] not in ask]; sp = Z.Split(tr, te, words=words)
            for r, x in zip(te, Z.predict(m, sp, [c], range(3))[0]): pred[r["key"]] = x
            print(m, "fold", f, len(tr), round(time.time() - t), "s", flush=True)
        base = C.read(os.path.join(ROOT, f"results/cv/main_salt0/{m}.json"))["pred"]; src, q = np.array([r["source"] for r in runs]), np.array([r["q"] for r in runs]); a, b = (np.array([M.crps_calls(r, p[r["key"]]) for r in runs]) for p in (pred, base)); u, v = (np.array([abs(M.quantile(M.of_calls(r, p[r["key"]]), 0.5) - r["w"]) for r in runs]) for p in (pred, base))
        out["pred"][m] = C.pack(pred); out[m] = dict(crps={s: [float(b[src == s].mean()), float(a[src == s].mean())] for s in n}, mae={s: [float(v[src == s].mean()), float(u[src == s].mean())] for s in n}, crps_change=S.compare(a, b, src, q), mae_change=S.compare(u, v, src, q)); print(m, {k: out[m][k] for k in ("crps", "mae")}, {k: round(x, 4) for k, x in out[m]["crps_change"].items()}, flush=True)
    C.save(os.path.join(ROOT, "results/stepfinder.json"), **out)
