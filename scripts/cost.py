"""Experiment 12: training time, latency, memory and size on CPU. Run it while nothing else uses the machine.
Usage: python cost.py <data folder>   Results: results/cost.json"""
import copy, glob, json, os, platform, resource, subprocess, sys, tempfile, time
import numpy as np
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); sys.path.insert(0, ROOT)

def rss(): return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
def timed(f, k=5):
    t = []
    for _ in range(k): a = time.perf_counter(); f(); t.append(time.perf_counter() - a)
    return float(np.median(t))

def train(root, name):
    """Ten seeds of one frozen configuration on the 184 runs, text projection included."""
    from weaver import corpus as C, models as Z, nets as N
    runs = C.load(root, C.CORPORA["main"], os.path.join(ROOT, "data", "private")); meta = json.load(open(os.path.join(ROOT, "models/frozen.json")))["models"][name]; cfg = meta["config"]; start = rss(); a = time.perf_counter(); sp = Z.Split(runs, runs[:1]); pre = time.perf_counter() - a; cols = Z.columns(name, sp); t = []
    for s in range(10):
        a = time.perf_counter()
        if name == "lightgbm": Z.boosted(sp, cfg, s, cols)
        else: N.fit(runs, [f[:, cols] for f in sp.F], [cfg], s, Z.KIND[name], Z._active(sp, cols, [cfg]))
        t.append(time.perf_counter() - a)
    return dict(text_seconds=pre, seed_seconds=float(np.median(t)), ten_seeds_seconds=float(sum(t)), total_seconds=pre + float(sum(t)), memory_mb=rss(), memory_added_mb=rss() - start, parameters=meta.get("parameters"))

def predict(root, name):
    """From the parsed calls of one run to its estimate: features, text projection, ten models, interval."""
    from weaver import corpus as C, data as D, features as F, metrics as M
    from weaver.frozen import Frozen
    runs = C.load(root, C.CORPORA["main"], os.path.join(ROOT, "data", "private")); fr = Frozen(); fr.predict(name, runs[:2]); out = {}
    for s in ("captain", "magentic"):
        R = [r for r in runs if r["source"] == s]; feat, mod = [], []
        for r in R:
            raw = dict(source=r["source"], id=r["id"], question=r["question"], calls=copy.deepcopy(r["calls"]), err=0, err2=None); a = time.perf_counter(); F.prepare([raw]); b = time.perf_counter(); p = fr.predict(name, [raw])[0]; d = M.of_calls(raw, p); M.interval(d, fr.level(name)); M.waste_by_call(raw, d); c = time.perf_counter(); feat.append(b - a); mod.append(c - b)
        t = np.array(feat) + np.array(mod); out[s] = dict(features_ms=1000 * float(np.median(feat)), model_ms=1000 * float(np.median(mod)), total_ms=1000 * float(np.median(t)), slowest_ms=1000 * float(t.max()), calls_median=float(np.median([len(r["calls"]) for r in R])), calls_max=max(len(r["calls"]) for r in R))
    size = sum(os.path.getsize(f) for f in (glob.glob(os.path.join(ROOT, "models", "lightgbm_*.txt")) if name == "lightgbm" else [os.path.join(ROOT, "models", name + ".npz")])); return dict(by=out, memory_mb=rss(), size_kb=size / 1024, projection_kb=os.path.getsize(os.path.join(ROOT, "models", "preprocessing.npz")) / 1024)

if __name__ == "__main__":
    if len(sys.argv) > 2: print(json.dumps(dict(train=train, predict=predict)[sys.argv[2]](sys.argv[1], sys.argv[3]))); sys.exit()
    root = sys.argv[1]; res = dict(machine=dict(cores=os.cpu_count(), processor=next((l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), platform.processor()), python=platform.python_version()))
    for name in ("weaver", "flat", "position", "lightgbm"):
        res[name] = {k: json.loads(subprocess.run([sys.executable, os.path.abspath(__file__), root, k, name], capture_output=True, text=True, check=True).stdout.strip().split("\n")[-1]) for k in ("train", "predict")}; print(name, {k: round(v, 3) for k, v in res[name]["train"].items() if v is not None}, {s: {k: round(v, 2) for k, v in x.items()} for s, x in res[name]["predict"]["by"].items()}, round(res[name]["predict"]["size_kb"], 1), "kB", round(res[name]["predict"]["memory_mb"]), "MB", flush=True)
    res["import_memory_mb"] = float(subprocess.run([sys.executable, "-c", f"import sys, resource; sys.path.insert(0, {ROOT!r}); import weaver.frozen; print(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)"], capture_output=True, text=True, check=True).stdout); json.dump(res, open(os.path.join(ROOT, "results/cost.json"), "w"), indent=1); print(res["machine"], "imports", round(res["import_memory_mb"]), "MB")
