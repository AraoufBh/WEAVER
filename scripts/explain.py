"""Experiments 13 and 14: a shallow tree fitted to the scores of WEAVER, and the runs with the largest error.
Usage: python explain.py <data folder>   Results: results/tree.json, results/largest_errors.json (keys only), data/private/largest_errors.txt"""
import json, os, sys
import numpy as np
from sklearn.model_selection import GroupKFold
from sklearn.tree import DecisionTreeRegressor
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); sys.path.insert(0, ROOT)
from weaver import corpus as C, evaluate as E, metrics as M
root = sys.argv[1]; priv = os.path.join(ROOT, "data", "private"); parts = []
for c in ("main", "trail"): runs = C.load(root, C.CORPORA[c], priv); P, f = E.collect(c, 0, runs, ROOT); parts.append((runs, P["weaver"]))
def tree(runs, pred, depth=3, leaf=40):
    """Target: log-probability of a call relative to an even split over the calls of its run."""
    n = runs[0]["names"]; keep = [i for i, k in enumerate(n) if not k.startswith("text")]; X = np.vstack([r["X"][:, keep] for r in runs]); names = [n[i] for i in keep]; y = np.concatenate([np.log(np.maximum(pred[r["key"]], 1e-6) * len(r["e"])) for r in runs]); g = np.concatenate([[r["q"]] * len(r["e"]) for r in runs]); d = np.concatenate([np.arange(len(r["e"])) == r["err"] for r in runs]); m = np.concatenate([np.full(len(r["e"]), 1 / len(r["e"])) for r in runs])
    make = lambda: DecisionTreeRegressor(max_depth=depth, min_samples_leaf=leaf, random_state=0); z = np.zeros(len(y))
    for a, b in GroupKFold(5).split(X, y, g): z[b] = make().fit(X[a], y[a]).predict(X[b])
    t = make().fit(X, y); T = t.tree_; leafs = t.apply(X); rules = []
    def walk(i, path):
        if T.children_left[i] < 0: k = leafs == i; rules.append(dict(path=path, calls=int(k.sum()), share=float(k.mean()), score=float(T.value[i][0][0]), decisive=float(d[k].mean()), expected=float(m[k].mean()), lift=float(d[k].sum() / m[k].sum()))); return
        a, v = names[T.feature[i]], float(T.threshold[i]); walk(T.children_left[i], path + [[a, "<=", round(v, 4)]]); walk(T.children_right[i], path + [[a, ">", round(v, 4)]])
    walk(0, []); return dict(calls=len(y), fidelity=float(1 - ((y - z) ** 2).sum() / ((y - y.mean()) ** 2).sum()), fidelity_train=float(t.score(X, y)), rank=float(np.corrcoef(np.argsort(np.argsort(y)), np.argsort(np.argsort(z)))[0, 1]), rules=sorted(rules, key=lambda r: -r["score"]), importance=dict(sorted(((k, float(v)) for k, v in zip(names, t.feature_importances_) if v > 0), key=lambda x: -x[1])))
out = dict(main=tree(*parts[0]), trail=tree(*parts[1])); json.dump(out, open(os.path.join(ROOT, "results/tree.json"), "w"), indent=1)
for k, v in out.items(): print(k, "fidelity", round(v["fidelity"], 3), "rank", round(v["rank"], 3), {a: round(b, 2) for a, b in v["importance"].items()}); [print("  ", " & ".join(f"{a} {o} {x}" for a, o, x in r["path"]), "| calls", r["calls"], "score", round(r["score"], 2), "lift", round(r["lift"], 2)) for r in v["rules"]]
rows = []
for runs, pred in parts:
    for r in runs: d = M.of_calls(r, pred[r["key"]]); rows.append((abs(M.quantile(d, 0.5) - r["w"]), r, pred[r["key"]]))
rows.sort(key=lambda x: -x[0]); json.dump([dict(key=r["key"], source=r["source"], error=float(e), share=float(r["w"]), median=float(M.quantile(M.of_calls(r, p), 0.5)), calls=len(p), marked=int(r["err"]), top=int(np.argmax(p)), p_top=float(max(p)), p_marked=float(p[r["err"]]), second=None if r["err2"] is None else int(r["err2"]), second_share=None if r["err2"] is None else float(r["tail"][r["err2"]])) for e, r, p in rows[:30]], open(os.path.join(ROOT, "results/largest_errors.json"), "w"), indent=1)
reasons = {}
import glob
for f in glob.glob(f"{root}/Agents_Failure_Attribution/Who&When/*/*.json"): j = json.load(open(f)); reasons[("magentic" if "Hand" in f else "captain", j["question_ID"])] = j["mistake_reason"]
with open(os.path.join(priv, "largest_errors.txt"), "w") as h:
    for k, (e, r, p) in enumerate(rows[:30]):
        one = lambda i: " ".join(r["calls"][i]["text"].split())[:170]; t = int(np.argmax(p)); err2 = r["err2"]; h.write(f"#{k + 1} {r['source']} {r['key']} n={len(p)} marked={r['err']} second={err2} top={t} (p={p[t]:.2f}, p at marked={p[r['err']]:.2f}) share={r['w']:.2f} median={M.quantile(M.of_calls(r, p), 0.5):.2f}\n  Q: {' '.join(r['question'].split())[:130]}\n  why: {' '.join(str(reasons.get((r['source'], r['id']), '')).split())[:230]}\n  marked {r['calls'][r['err']]['agent'][:18]}: {one(r['err'])}\n  top {r['calls'][t]['agent'][:18]}: {one(t)}\n")
print("errors", [round(x[0], 2) for x in rows[:30]], {s: sum(x[1]["source"] == s for x in rows[:30]) for s in ("captain", "magentic", "trail-gai")})
