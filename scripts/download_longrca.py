"""Fetch the individual JSON files of LongRCA Bench at a pinned commit, one connection, a few files per second.
Usage: python download_longrca.py <data folder>   (writes <data folder>/longrca/<source>/<id>.json)"""
import json, os, sys, time, urllib.request, urllib.error
SHA = "98e00bc71110d836457ea8f7def242908fe768c1"
BASE = "https://huggingface.co"
REPO = "datasets/CLoud5-real/longrca-bench"
SOURCES = ("swe_bench_pro", "terminal_bench_2", "travelplanner", "vitabench", "webarena_verified")

def get(url, tries=6):
    for k in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=60) as r: return r.read()
        except urllib.error.HTTPError as e:
            if e.code in (404, 401): raise
            time.sleep(60 if e.code == 429 else 5 * (k + 1))
        except Exception: time.sleep(5 * (k + 1))
    raise RuntimeError("could not fetch " + url)

if __name__ == "__main__":
    out = os.path.join(sys.argv[1], "longrca"); total = 0
    for s in SOURCES:
        os.makedirs(f"{out}/{s}", exist_ok=True)
        tree = json.loads(get(f"{BASE}/api/{REPO}/tree/{SHA}/data/full/{s}"))
        paths = [t["path"] for t in tree if t["path"].endswith(".json")]
        for p in paths:
            f = f"{out}/{s}/{os.path.basename(p)}"
            if os.path.exists(f) and os.path.getsize(f) > 2: total += 1; continue
            b = get(f"{BASE}/{REPO}/resolve/{SHA}/{p}"); json.loads(b)
            open(f, "wb").write(b); total += 1; time.sleep(0.12)
        print(s, len(paths), flush=True)
    print("files", total)
