"""Experiments 9 and 10: other cost scenarios, hidden prompt parts, the erroneous call counted or not, the token counter, the label of the second team, and the energy left d calls after the error.
Usage: python sensitivity.py <data folder>   Results: results/sensitivity.json"""
import copy, json, os, re, sys
import numpy as np
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); sys.path.insert(0, ROOT)
from weaver import corpus as C, data as D, evaluate as E, longrca, metrics as M, models as Z, stats as S
MODELS = ("weaver", "flat", "lightgbm", "position", "constant"); SYSTEMS = ["captain", "magentic", "trail-gai"]

def with_energy(r, e, err=None): e = e / e.sum(); q = dict(r); q["e"] = e; q["tail"] = np.r_[e[::-1].cumsum()[::-1][1:], 0.0]; q["err"] = r["err"] if err is None else err; q["w"] = q["tail"][q["err"]]; return q
def shares(runs): return np.array([D.wasted(r, D.energy(r)) for r in runs])

def rescore(runs, folds, P, change):
    """Energy score of the saved call probabilities when the energy of the calls is computed in another way."""
    Q = [change(r) for r in runs]; out = {}
    for m in MODELS:
        if m == "constant": d = [Z.constant([x for x, g in zip(Q, folds) if g != f], q) for q, f in zip(Q, folds)]
        else: d = [M.atoms(q["tail"], P[m][q["key"]]) for q in Q]
        out[m] = np.array([M.crps(x, q["w"]) for x, q in zip(d, Q)])
    return out

if __name__ == "__main__":
    root = sys.argv[1]; priv = os.path.join(ROOT, "data", "private"); res = {}; parts = []
    for c in ("main", "trail"): runs = C.load(root, C.CORPORA[c], priv); P, f = E.collect(c, 0, runs, ROOT); parts.append((runs, f, P))
    runs = parts[0][0] + parts[1][0]; src, q = np.array([r["source"] for r in runs]), np.array([r["q"] for r in runs])
    def scored(change): a = [rescore(r, f, P, change) for r, f, P in parts]; return {m: np.concatenate([x[m] for x in a]) for m in MODELS}
    def report(x): return dict(score={m: {s: float(v[src == s].mean()) for s in SYSTEMS} | {"mean": S.estimate(v, src, q)} for m, v in x.items()}, weaver_position=S.compare(x["weaver"], x["position"], src, q), weaver_lightgbm=S.compare(x["weaver"], x["lightgbm"], src, q), weaver_flat=S.compare(x["weaver"], x["flat"], src, q))
    res["scenarios"] = {"/".join([c, "cache" if k else "no cache"]): report(scored(lambda r, c=c, k=k: with_energy(r, D.energy(r, c, k)))) for c, k in D.SCENARIOS}
    # hidden parts of the prompts and token counter: change of the wasted share itself
    base = {s: shares([r for r in runs if r["source"] == s]) for s in SYSTEMS}; keep = (D.IMG, D.TOOLS, D.LEDGER, D.SMALL); res["hidden"] = {}; tok = D.tok
    def again(): R = list(D.who_when(root)); return {s: shares([r for r in R if r["source"] == s]) for s in ("captain", "magentic")}
    for name, k in (("halved", 0.5), ("doubled", 2)):
        D.IMG, D.TOOLS, D.LEDGER, D.SMALL = (int(v * k) for v in keep); a = again(); res["hidden"][name] = {s: dict(mean_abs=float(abs(a[s] - base[s]).mean()), largest=float(abs(a[s] - base[s]).max()), shift=float((a[s] - base[s]).mean())) for s in a}
    D.IMG, D.TOOLS, D.LEDGER, D.SMALL = keep; res["counter"] = {}
    import tiktoken; old = tiktoken.get_encoding("cl100k_base")
    for name, f in (("GPT-4 tokens (cl100k_base)", lambda s: len(old.encode(s, disallowed_special=()))), ("estimate without vocabulary", lambda s: len(re.findall(r"\w{1,6}|[^\w\s]", s)))):
        D.tok = f; a = again(); res["counter"][name] = {s: dict(mean_abs=float(abs(a[s] - base[s]).mean()), largest=float(abs(a[s] - base[s]).max())) for s in a}
    D.tok = tok
    # the erroneous call counted as wasted
    def counted(m, runs, folds, P):
        out = []
        for r, f in zip(runs, folds): w = r["w"] + r["e"][r["err"]]; d = M.atoms([x["w"] + x["e"][x["err"]] for x, g in zip(runs, folds) if g != f and x["source"] == r["source"]], [1.0] * sum(g != f and x["source"] == r["source"] for x, g in zip(runs, folds))) if m == "constant" else M.atoms(r["tail"] + r["e"], P[m][r["key"]]); out.append(M.crps(d, w))
        return np.array(out)
    x = {m: np.concatenate([counted(m, r, f, P) for r, f, P in parts]) for m in MODELS}; res["counted"] = report(x)
    # labels of the second team on the runs that both teams annotated
    R, f, P = parts[0]; two = [r for r in R if r["err2"] is not None]; a = np.array([r["w"] for r in two]); b = np.array([r["tail"][r["err2"]] for r in two]); qq = np.array([r["q"] for r in two]); ss = np.array(["m"] * len(two)); T = {}
    folds = dict(zip([r["key"] for r in R], f))
    for m in MODELS:
        d = [Z.constant([x for x in R if folds[x["key"]] != folds[r["key"]]], r) if m == "constant" else M.of_calls(r, P[m][r["key"]]) for r in two]; med = np.array([M.quantile(z, 0.5) for z in d]); T[m] = dict(mae_first=float(abs(med - a).mean()), mae_second=float(abs(med - b).mean()), crps_first=float(np.mean([M.crps(z, w) for z, w in zip(d, a)])), crps_second=float(np.mean([M.crps(z, w) for z, w in zip(d, b)])), against_teams=S.compare(abs(med - a), abs(a - b), ss, qq), second_minus_first=S.compare(abs(med - b), abs(med - a), ss, qq))
    res["second_team"] = dict(runs=len(two), teams=float(abs(a - b).mean()), models=T)
    # energy left d calls after the error
    long = longrca.load(root, priv); res["late"] = {}; five = []
    for s, Rs in [(s, [r for r in runs if r["source"] == s]) for s in SYSTEMS] + [(s, [r for r in long if r["source"] == s]) for s in longrca.SOURCES]:
        L = np.array([[r["tail"][min(r["err"] + d, len(r["e"]) - 1)] for d in range(21)] for r in Rs]); qs = np.array([r["q"] for r in Rs]); rng = np.random.default_rng(0); U = [np.flatnonzero(qs == k) for k in np.unique(qs)]; B = np.array([L[np.concatenate([U[i] for i in rng.integers(0, len(U), len(U))])].mean(0) for _ in range(2000)])
        if s in longrca.SOURCES: five.append((L.mean(0), B))
        res["late"][s] = dict(mean=L.mean(0).tolist(), lo=np.quantile(B, .025, 0).tolist(), hi=np.quantile(B, .975, 0).tolist(), after=float(np.mean([len(r["e"]) - 1 - r["err"] for r in Rs])), after_median=float(np.median([len(r["e"]) - 1 - r["err"] for r in Rs])))
    m, B = np.mean([a for a, _ in five], 0), np.mean([b for _, b in five], 0); res["late"]["longrca"] = dict(mean=m.tolist(), lo=np.quantile(B, .025, 0).tolist(), hi=np.quantile(B, .975, 0).tolist())      # equal weight for the five sources
    json.dump(res, open(os.path.join(ROOT, "results/sensitivity.json"), "w"), indent=1)
    for k, v in res["scenarios"].items(): print(k.ljust(24), {m: round(v["score"][m]["mean"], 4) for m in MODELS}, "vs position", round(v["weaver_position"]["diff"], 4), round(v["weaver_position"]["hi"], 4), "vs lightgbm", round(v["weaver_lightgbm"]["diff"], 4))
    print("hidden", {k: {s: [round(x, 4) for x in y.values()] for s, y in v.items()} for k, v in res["hidden"].items()}); print("counter", {k: {s: round(y["mean_abs"], 4) for s, y in v.items()} for k, v in res["counter"].items()}); print("counted", {m: round(v["mean"], 4) for m, v in res["counted"]["score"].items()})
    print("teams", round(res["second_team"]["teams"], 3), {m: [round(v[k], 3) for k in ("mae_first", "mae_second")] + [round(v["against_teams"][k], 3) for k in ("diff", "lo", "hi")] for m, v in T.items()}); print("late", {s: [round(v["mean"][d], 3) for d in (0, 1, 2, 5, 10, 20)] + [v.get("after_median")] for s, v in res["late"].items()})
