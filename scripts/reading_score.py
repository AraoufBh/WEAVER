"""Baseline 9: the blind reading of 40 runs, scored after its answers were saved, next to the models on the same runs.
Usage: python reading_score.py <data folder> [folder with the texts that were read]   Results: results/reading/score.json"""
import json, os, re, subprocess, sys
import numpy as np
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); sys.path.insert(0, ROOT)
from weaver import corpus as C, data as D, evaluate as E, metrics as M, models as Z, stats as S
LONG = {"M01", "M02", "M04", "M06", "M12", "M14", "M17", "M18"}
root = sys.argv[1]; H = os.path.join(ROOT, "results/reading"); draw = json.load(open(f"{H}/draw.json")); ans = json.load(open(f"{H}/answers_captain.json")) | json.load(open(f"{H}/answers_magentic.json")); runs = C.load(root, C.CORPORA["main"], os.path.join(ROOT, "data/private")); by = {r["key"]: r for r in runs}; pick = [by[d["key"]] for d in draw]
P, folds = E.collect("main", 0, runs, ROOT); P = {m: {r["key"]: p[r["key"]] for r in pick} for m, p in P.items()}; P["reading"] = {}
for d, r in zip(draw, pick):
    a = ans[d["id"]]; n = len(r["e"]); p = np.zeros(n); named = [int(k) for k in a]
    for k, v in a.items(): p[int(k)] = v
    rest = [i for i in range(n) if i not in named]; left = 1 - p.sum()
    if rest: p[rest] = left / len(rest)
    else: p /= p.sum()
    P["reading"][r["key"]] = p
sub = np.array([dict(zip([r["key"] for r in runs], folds))[r["key"]] for r in pick]); T, info = E.table(pick, sub, P); sy = ["captain", "magentic"]; Q = E.summary(T, info, sy); cmp = {b: E.compare(T, info, "reading", b, sy) for b in ("weaver", "lightgbm", "position", "constant")} | {f"{b}, mae": E.compare(T, info, "reading", b, sy, "mae") for b in ("weaver", "lightgbm", "position", "constant")}
f = os.path.join(H, "tokens.json")
if len(sys.argv) > 2:                                                     # tokens of the text that was read and of the answers, for the energy estimate
    tok = {}
    for d in draw:
        p = f"{sys.argv[2]}/{d['id']}.txt"; t = open(p).read() if d["id"][0] == "C" else "\n".join(l[:600 if d["id"] in LONG else 1200] for l in subprocess.run([sys.executable, os.path.join(ROOT, "scripts/reading_view.py"), p], capture_output=True, text=True).stdout.split("\n")); tok[d["id"]] = [D.tok(t), D.tok(json.dumps(ans[d["id"]]))]
    json.dump(tok, open(f, "w"))
tok = json.load(open(f)); a, b, g = D.COEF["35B-A3B/A100"]; read = np.array([(a * tok[d["id"]][0] + g * tok[d["id"]][1]) / 1000 for d in draw]); after = info["w"] * info["J"]; src = info["source"]
out = dict(summary={m: Q[m] for m in Q}, comparisons=cmp, tokens_read=int(sum(v[0] for v in tok.values())), joules_read={s: float(read[src == s].mean()) for s in sy}, joules_after={s: float(after[src == s].mean()) for s in sy}, joules_read_total=float(read.sum()), joules_after_total=float(after.sum()), top5={s: float(np.mean([str(r["err"]) in ans[d["id"]] for d, r in zip(draw, pick) if r["source"] == s])) for s in sy})
json.dump(out, open(f"{H}/score.json", "w"), indent=1)
for m in sorted(Q, key=lambda m: Q[m]["mean"]["crps"]): print(m.ljust(15), *(f"{Q[m][s][k]:.3f}" for k in ("crps", "mae", "exact") for s in sy), f"cover {Q[m]['mean']['inside']:.2f} width {Q[m]['mean']['width']:.2f}")
print({k: [round(v[x], 4) for x in ("diff", "lo", "hi", "p")] for k, v in cmp.items()}); print({k: out[k] for k in ("tokens_read", "joules_read", "joules_after", "top5")})
