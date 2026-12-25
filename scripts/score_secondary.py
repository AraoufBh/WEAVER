"""Scores of the secondary experiments from their saved predictions: cross-validation inside LongRCA Bench, ablation, transfer and other fold assignments.
Usage: python score_secondary.py <data folder> [inside|ablation|transfer|added|salts ...]   Results: results/inside_longrca.json, ablation_scores.json, transfer_scores.json, added_scores.json, salts.json"""
import glob, json, os, sys
import numpy as np
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); sys.path.insert(0, ROOT)
from weaver import corpus as C, evaluate as E, longrca as L, metrics as M, models as Z, stats as S
SYSTEMS = ["captain", "magentic", "trail-gai"]; PRIV = os.path.join(ROOT, "data", "private"); res = lambda n: os.path.join(ROOT, "results", n)
def write(name, x): json.dump(x, open(res(name), "w"), indent=1); print("written", name, flush=True)
def crps(runs, pred): return np.array([M.crps_calls(r, pred[r["key"]]) if not isinstance(pred[r["key"]], tuple) else M.crps(pred[r["key"]], r["w"]) for r in runs])
def mae(runs, pred): return np.array([abs(M.quantile(Z.as_distribution(r, pred[r["key"]]), 0.5) - r["w"]) for r in runs])

def inside(root):
    """Five-fold cross-validation inside LongRCA Bench. Only raw intervals: a nested calibration was not run here."""
    runs = L.load(root, PRIV); P, folds = E.collect("longrca", 0, runs, ROOT); T, info = E.table(runs, folds, P, levels=os.path.join(ROOT, "results", "conformal", "longrca")); sy = list(L.SOURCES)
    pairs = [("weaver", b) for b in ("position", "lightgbm", "flat", "flat_nocontent", "constant") if b in T] + [("flat", b) for b in ("position", "lightgbm") if b in T]
    write("inside_longrca.json", dict(summary=E.summary(T, info, sy), comparisons=[dict(a=a, b=b, metric=k, **E.compare(T, info, a, b, sy, k)) for a, b in pairs for k in ("crps", "mae")]))

def ablation(root):
    """Change of the energy score against the full model, retrained with the same configuration and seeds."""
    out = {}; main, trail = (C.load(root, C.CORPORA[c], PRIV) for c in ("main", "trail"))
    for name, parts in (("main", [("main", main), ("trail", trail)]), ("longrca", [("longrca", L.load(root, PRIV))])):
        if not all(os.path.exists(res(f"ablation/{c}.json")) for c, _ in parts): continue
        J = [json.load(open(res(f"ablation/{c}.json"))) for c, _ in parts]; runs = [r for _, R in parts for r in R]; src, q = np.array([r["source"] for r in runs]), np.array([r["q"] for r in runs]); keep = [v for v in J[0]["variants"] if all(v in j["variants"] for j in J)]
        s = {v: np.concatenate([crps(R, C.unpack(j["variants"][v])) for (_, R), j in zip(parts, J)]) for v in keep}; systems = sorted(set(src)); O = {}
        for v in keep: O[v] = dict(score=S.estimate(s[v], src, q), by={k: float(s[v][src == k].mean()) for k in systems}, parameters=[j["parameters"][v] for j in J], **({} if v == "full" else dict(change=S.compare(s[v], s["full"], src, q), change_by={k: S.compare(s[v][src == k], s["full"][src == k], src[src == k], q[src == k]) for k in systems}))) 
        if "random labels" in keep: u = np.array([M.crps_calls(r, Z.rule(r, "uniform")) for r in runs]); O["random labels"]["against_uniform"] = S.compare(s["random labels"], u, src, q); O["random labels"]["uniform"] = S.estimate(u, src, q)
        if "random labels" in keep: K = [E.simple(R, np.array([C.fold(r) for r in R]))["constant"] for _, R in parts]; u = np.array([M.score(r, Z.as_distribution(r, k[r["key"]]), None)["crps"] for (_, R), k in zip(parts, K) for r in R]); O["random labels"]["against_constant"] = S.compare(s["random labels"], u, src, q)
        test = [v for v in keep if v not in ("full", "random labels")]; E.family([O[v]["change"] for v in test]); W = {}
        for (c, _), j in zip(parts, J):
            w = np.array([x["weight"] for x in j["weights"]]); push = np.array([x["push"] for x in j["weights"]]); f = np.array([x["fold"] for x in j["weights"]]); by = np.array([w[f == k].mean(0) for k in sorted(set(f))]); W[c] = dict(mean=w.mean(0).tolist(), sd_seeds=np.mean([w[f == k].std(0, ddof=1) for k in sorted(set(f))], 0).tolist(), sd_folds=by.std(0, ddof=1).tolist(), positive=(w > 0).mean(0).tolist(), push=push.mean(0).tolist(), networks=len(w))
        out[name] = dict(variants=O, weights=W)
    write("ablation_scores.json", out)

def transfer(root):
    out = {}; main, trail = (C.load(root, C.CORPORA[c], PRIV) for c in ("main", "trail"))
    if os.path.exists(res("transfer_who.json")):
        R = json.load(open(res("transfer_who.json")))["results"]; test = {"Who&When to TRAIL": trail, "CaptainAgent to Magentic-One": [r for r in main if r["source"] == "magentic"], "Magentic-One to CaptainAgent": [r for r in main if r["source"] == "captain"]}; o = {}
        for k, runs in test.items(): src, q = np.array([r["source"] for r in runs]), np.array([r["q"] for r in runs]); s = {m: crps(runs, C.unpack(v["pred"])) for m, v in R[k].items()}; a = {m: mae(runs, C.unpack(v["pred"])) for m, v in R[k].items()}; o[k] = dict(score={m: float(v.mean()) for m, v in s.items()}, mae={m: float(v.mean()) for m, v in a.items()}, comparisons={b: S.compare(s["weaver"], s[b], src, q) for b in s if b != "weaver"})
        out["who"] = o
    if os.path.exists(res("transfer_longrca.json")):
        R = json.load(open(res("transfer_longrca.json")))["results"]; runs = L.load(root, PRIV)
        if len(R) == 5:
            pred = {m: {k: x for s in R.values() for k, x in C.unpack(s[m]["pred"]).items()} for m in next(iter(R.values()))}; src, q = np.array([r["source"] for r in runs]), np.array([r["q"] for r in runs]); s = {m: crps(runs, p) for m, p in pred.items()}; out["longrca"] = dict(score={m: {k: float(v[src == k].mean()) for k in L.SOURCES} | {"mean": S.estimate(v, src, q)} for m, v in s.items()}, comparisons={b: S.compare(s["weaver"], s[b], src, q) for b in s if b != "weaver"})
    write("transfer_scores.json", out)

def added(root):
    """Graph convolution, Transformer and recurrent network on new systems. They were run after the untouched check of the frozen models, so they are reported as an addition."""
    main, trail, tau, long = (C.load(root, C.CORPORA["main"], PRIV), C.load(root, C.CORPORA["trail"], PRIV), C.load(root, ("tau",), PRIV), L.load(root, PRIV)); who = json.load(open(res("transfer_who.json")))["results"]; out = {}
    old = {k: json.load(open(res(f"untouched_{n}.json")))["preds"] for k, n in (("LongRCA Bench", "longrca"), ("tau-bench", "tau"))}; test = {"LongRCA Bench": long, "tau-bench": tau, "Who&When to TRAIL": trail, "CaptainAgent to Magentic-One": [r for r in main if r["source"] == "magentic"], "Magentic-One to CaptainAgent": [r for r in main if r["source"] == "captain"]}
    for m in ("gcn", "transformer", "gru"):
        if not os.path.exists(res(f"added_{m}.json")): continue
        R = json.load(open(res(f"added_{m}.json")))["results"]
        if len(R) < 4: continue
        out[m] = {}
        for k, runs in test.items():
            src, q = np.array([r["source"] for r in runs]), np.array([r["q"] for r in runs]); new = C.unpack(R["Who&When to new systems" if k in old else k][m]["pred"]); ref = {b: C.unpack(old[k][b] if k in old else who[k][b]["pred"]) for b in ("weaver", "flat", "lightgbm", "position")}; x = crps(runs, new)
            out[m][k] = dict(score=S.estimate(x, src, q), mae=S.estimate(mae(runs, new), src, q), by={a: float(x[src == a].mean()) for a in sorted(set(src))}, config=R["Who&When to new systems" if k in old else k][m]["config"], comparisons={b: S.compare(x, crps(runs, y), src, q) for b, y in ref.items()})
    write("added_scores.json", out)

def salts(root):
    """The whole nested procedure under six assignments of tasks to folds. The pooled comparison averages the scores of each run over the assignments first."""
    out = {}; per = []
    for k in range(6):
        parts = []
        for c in ("main", "trail"):
            runs = C.load(root, C.CORPORA[c], PRIV); P, f = E.collect(c, k, runs, ROOT); P = {m: P[m] for m in ("weaver", "flat", "position", "lightgbm", "constant") if m in P}
            if len(P) < 5: break
            parts.append(E.table(runs, f, P))
        if len(parts) < 2: continue
        T, info = E.merge(parts); per.append({m: t["crps"] for m, t in T.items()}); out[k] = dict(score={m: {s: float(T[m]["crps"][info["source"] == s].mean()) for s in SYSTEMS} for m in T}, comparisons={b: E.compare(T, info, "weaver", b, SYSTEMS) for b in ("position", "lightgbm", "flat")})
        for m in T: out[k]["score"][m]["mean"] = float(np.mean([out[k]["score"][m][s] for s in SYSTEMS]))
    m = {a: [v["score"][a]["mean"] for v in out.values()] for a in ("weaver", "flat", "position", "lightgbm", "constant")}; d = {b: [v["comparisons"][b]["diff"] for v in out.values()] for b in ("position", "lightgbm", "flat")}
    pool = {m: np.mean([p[m] for p in per], 0) for m in per[0]}; pooled = {b: S.compare(pool["weaver"], pool[b], info["source"], info["q"]) for b in ("position", "lightgbm", "flat", "constant")}
    write("salts.json", dict(pooled=pooled, salts=out, mean={a: float(np.mean(v)) for a, v in m.items()}, sd={a: float(np.std(v, ddof=1)) if len(v) > 1 else None for a, v in m.items()}, difference={b: dict(mean=float(np.mean(v)), low=min(v), high=max(v), negative=sum(x < 0 for x in v), n=len(v)) for b, v in d.items()}))

if __name__ == "__main__":
    for f in sys.argv[2:] or ("inside", "ablation", "transfer", "added", "salts"): globals()[f](sys.argv[1])
