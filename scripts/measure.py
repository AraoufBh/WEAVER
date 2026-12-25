"""Experiments 1 to 3: energy after the decisive error, who errs and who pays, agreement of two annotation teams.
Usage: python measure.py <data folder> [longrca]   Results: results/measure.json, results/measure_runs.csv (with _longrca for the five sources of LongRCA Bench)"""
import csv, json, os, sys
import numpy as np
from scipy import stats as sps
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); sys.path.insert(0, ROOT)
from weaver import corpus as C, data as D, features as F, stats as S

def boot_mean(x, q, f=np.mean, n=5000, seed=0):
    """Percentile interval of a statistic, resampling questions."""
    rng = np.random.default_rng(seed); U = {k: np.flatnonzero(q == k) for k in np.unique(q)}; K = list(U); v = [f(x[np.concatenate([U[K[i]] for i in rng.integers(0, len(K), len(K))])]) for _ in range(n)]
    return [float(a) for a in np.quantile(v, [0.025, 0.975])]

def summary(R):
    q = np.array([r["q"] for r in R]); E = [D.energy(r) for r in R]; w = np.array([D.wasted(r, e) for r, e in zip(R, E)]); J = np.array([e.sum() for e in E]); b = np.array([D.bounds(r) for r in R]); g = np.array([D.bounds(r, ordered=True) for r in R])
    sc = np.array([[D.wasted(r, D.energy(r, *c)) for c in D.SCENARIOS] for r in R]); incl = np.array([e[r["err"]:].sum() / e.sum() for r, e in zip(R, E)]); over = np.maximum(b[:, :1] - sc, sc - b[:, 1:]); W = np.c_[w * J, J]; ratio = lambda a: a[:, 0].sum() / a[:, 1].sum()
    return dict(runs=len(R), calls=sum(len(r["calls"]) for r in R), llm_calls=int(sum(c["n"] for r in R for c in r["calls"])), questions=len(set(q)), agents=float(np.mean([len({c["agent"] for c in r["calls"]}) for r in R])), calls_median=float(np.median([len(r["calls"]) for r in R])),
                mean=w.mean(), mean_ci=boot_mean(w, q), median=np.median(w), q25=np.quantile(w, .25), q75=np.quantile(w, .75), weighted=ratio(W), weighted_ci=boot_mean(W, q, ratio), low=b[:, 0].mean(), high=b[:, 1].mean(), ordered_low=g[:, 0].mean(), ordered_high=g[:, 1].mean(), ordered_width=(g[:, 1] - g[:, 0]).mean(), bound_width=(b[:, 1] - b[:, 0]).mean(), bound_width_median=np.median(b[:, 1] - b[:, 0]),
                scenario_means=dict(zip(["/".join([c, "cache" if k else "no cache"]) for c, k in D.SCENARIOS], sc.mean(0).tolist())), scenario_range=(sc.max(1) - sc.min(1)).mean(), inside=float(((sc >= b[:, :1] - 1e-9) & (sc <= b[:, 1:] + 1e-9)).mean()), outside_linear=int((over[:, :-1] > 1e-9).any(1).sum()), outside_nonlinear=int((over[:, -1] > 1e-9).sum()), largest_excess=float(over.max()), counted=incl.mean(),
                joules_run=J.mean(), joules_after=(w * J).mean(), joules_total=J.sum(), zero=float((w == 0).mean()), half=float((w > 0.5).mean()), tokens_prompt=int(sum(c["prompt"] for r in R for c in r["calls"])), tokens_out=int(sum(c["out"] for r in R for c in r["calls"])),
                category_shares={k: float(np.mean([(lambda v: v[r["err"] + 1:].sum() / v.sum() if v.sum() else np.nan)(np.array([c[k] for c in r["calls"]], float)) for r in R])) for k in ("n", "fresh", "cached", "out")})

def pays(R):
    """Energy after the error: rows are the role that erred, columns the role that spent, in shares of all energy after the error."""
    names = sorted({x for r in R for x in r["roles"]}); T = np.zeros((len(names), len(names))); n = np.zeros(len(names)); own = {k: 0.0 for k in names}; tot = {k: 0.0 for k in names}
    for r in R:
        e = D.energy(r); i = names.index(r["roles"][r["err"]]); n[i] += 1
        for k, x in enumerate(r["roles"]):
            tot[x] += e[k]
            if k > r["err"]: T[i, names.index(x)] += e[k]
    o = T.sum(1); return dict(roles=names, erred=n.tolist(), matrix=(T / T.sum()).tolist(), rows=(T / np.maximum(o[:, None], 1e-12)).tolist(), spent_after=(T.sum(0) / T.sum()).tolist(), total_share=[tot[k] / sum(tot.values()) for k in names], own_share=float(np.trace(T) / T.sum()))

def teams(R):
    R = [r for r in R if r["err2"] is not None]; e = [D.energy(r) for r in R]; a, b = (np.array([D.wasted(r, x, k) for r, x in zip(R, e)]) for k in ("err", "err2")); same = np.array([r["err"] == r["err2"] for r in R]); q = np.array([r["q"] for r in R]); d = abs(a - b)
    m = np.r_[a, b]; n = len(R); rng = np.random.default_rng(0)
    ms = lambda x: ((x - x.mean()) ** 2).sum(); G = np.c_[a, b]; row, col = 2 * ms(G.mean(1)) / (n - 1), n * ms(G.mean(0)); err = (ms(G) - 2 * ms(G.mean(1)) - col) / (n - 1); icc = (row - err) / (row + err + 2 * (col - err) / n)
    pos = np.array([[r["err"], r["err2"], len(r["calls"])] for r in R], float); chance_call = np.mean([1 / len(r["calls"]) for r in R])
    uni = np.mean([abs(D.wasted(r, x) - (x.sum() - x.cumsum()) / x.sum()).mean() for r, x in zip(R, e)]); shuffled = np.mean([abs(a - rng.permutation(b)).mean() for _ in range(2000)])
    role = np.array([r["roles"][r["err"]] == r["roles"][r["err2"]] for r in R]); names = sorted({x for r in R for x in r["roles"]}); by = lambda k: np.array([[sum(x[j] for j in range(r[k] + 1, len(x)) if r["roles"][j] == s) / x.sum() for s in names] for r, x in zip(R, e)]); A, B = by("err"), by("err2"); J = np.array([x.sum() for x in e])
    low, high = np.array([D.bounds(r) for r in R]).T; l2, h2 = np.array([D.bounds(r, "err2") for r in R]).T
    return dict(runs=n, same_call=int(same.sum()), same_role=int(role.sum()), chance_call=float(chance_call), share_diff=d.mean(), share_diff_ci=boot_mean(d, q), share_diff_different=d[~same].mean(), share_diff_median=np.median(d), within_005=int((d <= 0.05).sum()), within_010=int((d <= 0.10).sum()), within_020=int((d <= 0.20).sum()), different_within_010=int((d[~same] <= 0.10).sum()), different=int((~same).sum()),
                pearson=np.corrcoef(a, b)[0, 1], pearson_ci=boot_mean(np.c_[a, b], q, lambda z: np.corrcoef(z.T)[0, 1]), spearman=sps.spearmanr(a, b)[0], icc=icc, icc_ci=None, mean_first=a.mean(), mean_second=b.mean(), signed=float((b - a).mean()), later=int((pos[:, 1] > pos[:, 0]).sum()), earlier=int((pos[:, 1] < pos[:, 0]).sum()),
                chance_diff_uniform=uni, chance_diff_shuffled=shuffled, role_error=0.5 * abs(A - B).sum(1).mean(), roles=names, role_first=A.mean(0).tolist(), role_second=B.mean(0).tolist(), total_first=float((a * J).sum() / J.sum()), total_second=float((b * J).sum() / J.sum()), distance_median=float(np.median(abs(pos[:, 0] - pos[:, 1])[~same])), bounds_overlap=int(((low <= h2) & (l2 <= high)).sum()))

def rows(path, runs):
    with open(path, "w", newline="") as f:
        c = csv.writer(f); c.writerow("source key question calls err share low high ordered_low ordered_high counted joules share_second".split())
        for r in runs: e = D.energy(r); lo, hi = D.bounds(r); c.writerow([r["source"], r["key"], r["q"], len(e), r["err"]] + [round(float(x), 6) for x in (D.wasted(r, e), lo, hi, *D.bounds(r, ordered=True), e[r["err"]:].sum() / e.sum(), e.sum())] + ["" if r.get("err2") is None else round(float(D.wasted(r, e, "err2")), 6)])

if __name__ == "__main__":
    priv = os.path.join(ROOT, "data/private"); num = lambda x: x.item() if hasattr(x, "item") else str(x); f = lambda x: round(float(x), 3)
    if sys.argv[2:] == ["longrca"]:
        from weaver import longrca
        runs = longrca.load(sys.argv[1], priv); by = {s: [r for r in runs if r["source"] == s] for s in longrca.SOURCES}; out = dict(systems={s: summary(R) for s, R in by.items()}, pays={s: pays(R) for s, R in by.items()}); name = "measure_longrca"
    else:
        runs = [r for c in (("captain", "magentic"), ("trail-gai",), ("trail-swe",), ("tau",)) for r in C.load(sys.argv[1], c, priv)]; by = {s: [r for r in runs if r["source"] == s] for s in ("captain", "magentic", "trail-gai", "trail-swe", "tau")}
        out = dict(systems={s: summary(R) for s, R in by.items()}, pays={s: pays(R) for s, R in by.items()}, teams=teams(by["magentic"])); name = "measure"
    json.dump(out, open(os.path.join(ROOT, f"results/{name}.json"), "w"), indent=1, default=num); rows(os.path.join(ROOT, f"results/{name.replace('measure', 'measure_runs')}.csv"), runs)
    for s, m in out["systems"].items(): print(s, {k: ([f(z) for z in v] if isinstance(v, list) else f(v)) for k, v in m.items() if not isinstance(v, dict)})
    for s, p in out["pays"].items(): print(s, [(a, int(n), f(x), f(t)) for a, n, x, t in zip(p["roles"], p["erred"], p["spent_after"], p["total_share"])], "own", f(p["own_share"]))
    if "teams" in out: print({k: (f(v) if not isinstance(v, (list, type(None))) else v if k == "roles" or v is None else [f(z) for z in v]) for k, v in out["teams"].items()})
