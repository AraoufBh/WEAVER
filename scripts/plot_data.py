"""Data files of all figures, written from the result files. Text-free feature files are enough to run it.
Usage: python plot_data.py <data folder>   Results: paper/build/*.csv"""
import csv, json, os, sys
import numpy as np
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); sys.path.insert(0, ROOT)
from weaver import corpus as C, data as D, evaluate as E, longrca as L, metrics as M
OUT = os.path.join(ROOT, "paper", "build"); PRIV = os.path.join(ROOT, "data", "private"); SYSTEMS = ("captain", "magentic", "trail-gai"); EXAMPLE = "42684cf13d5fb9ea"

def write(name, head, rows):
    with open(os.path.join(OUT, name), "w", newline="") as f: w = csv.writer(f, lineterminator="\n"); w.writerow(head); w.writerows([[f"{x:.5g}" if isinstance(x, (float, np.floating)) else x for x in r] for r in rows])
def result(name): p = os.path.join(ROOT, "results", name); return json.load(open(p)) if os.path.exists(p) else None

def example(runs):
    """Figure 1 (timeline) and Figure 3 (graph in perspective): one failed run of Magentic-One."""
    r = next(r for r in runs if r["key"] == EXAMPLE); p = C.read(os.path.join(ROOT, "results/cv/main_salt0/weaver.json"))["pred"][EXAMPLE]; J = D.energy(r); d = M.of_calls(r, p); n = len(p); lane = {"WebSurfer": 1}
    write("timeline.csv", ["i", "lane", "start", "width", "end", "after", "first", "second", "p", "joules", "tail"], [[i + 1, lane.get(r["roles"][i], 0), 1 - r["tail"][i] - r["e"][i], r["e"][i], 1 - r["tail"][i], int(i > r["err"]), int(i == r["err"]), int(i == r["err2"]), p[i], J[i], r["tail"][i]] for i in range(n)])
    lo, hi = M.interval(d); write("timeline_summary.csv", ["median", "lo", "hi", "first", "second"], [[M.quantile(d, 0.5), lo, hi, r["w"], r["tail"][r["err2"]]]])
    j, i, k, w = r["edges"]; m = np.flatnonzero(k == 4); m = m[np.argsort(-w[m], kind="stable")][:14]; write("graph_edges.csv", ["source", "target", "weight"], [[int(j[q]) + 1, int(i[q]) + 1, float(w[q])] for q in m])

def overview(runs):
    """Figure 2: calls 2 to 5 of the same run, the distribution of its wasted share and the expected energy after the error by agent."""
    r = next(r for r in runs if r["key"] == EXAMPLE); p = C.read(os.path.join(ROOT, "results/cv/main_salt0/weaver.json"))["pred"][EXAMPLE]; J = D.energy(r); d = M.of_calls(r, p); a = M.waste_by_call(r, d); web = np.array([x == "WebSurfer" for x in r["roles"]])
    write("overview_calls.csv", ["i", "web", "calls", "fresh", "cached", "generated", "joules", "share"], [[k + 1, int(web[k]), r["calls"][k]["n"], r["calls"][k]["fresh"], r["calls"][k]["cached"], r["calls"][k]["out"], J[k], r["e"][k]] for k in range(1, 5)])
    v, q = d; F = np.cumsum(q); write("overview_cdf.csv", ["share", "F"], [[0.0, 0.0]] + [[float(x), float(y)] for x, y in zip(v, F)] + [[1.0, 1.0]]); write("overview_agents.csv", ["orchestrator", "websurfer"], [[a[~web].sum(), a[web].sum()]])

def surface(main, trail, n=25):
    """Mean wasted share of the three main systems for any cost of a fresh prompt token (relative to a generated token) and of a cached token (relative to a fresh one), without a fixed cost per call."""
    A = {s: [([np.array([c[k] for c in r["calls"]], float) for k in ("fresh", "cached", "out")], r["err"]) for r in R if r["source"] == s] for R in (main, trail) for s in {r["source"] for r in R}}
    def mean(b, ratio): return float(np.mean([np.mean([(lambda e: e[t + 1:].sum() / e.sum())(b * f + b * ratio * c + o) for (f, c, o), t in A[s]]) for s in SYSTEMS]))
    x, y = np.linspace(-3, -0.5, n), np.linspace(-2, 0, n); Z = np.array([[mean(10 ** a, 10 ** b) for a in x] for b in y]); write("surface.csv", ["x", "y", "z"], [[float(a), float(b), float(Z[j, i])] for j, b in enumerate(y) for i, a in enumerate(x)])
    P = []
    for k, (f, c, g) in D.COEF.items():
        for cache in (1, 0): b, q = f / g, c / f if cache else 1.0; P.append([float(np.log10(b)), float(np.log10(q)), mean(b, q), cache])
    write("surface_points.csv", ["x", "y", "z", "cache"], P); write("surface_range.csv", ["low", "high", "measuredlow", "measuredhigh"], [[float(Z.min()), float(Z.max()), min(p[2] for p in P), max(p[2] for p in P)]])
    import contourpy; g = contourpy.contour_generator(x, y, Z); rows = []
    for v in np.arange(np.ceil(Z.min() * 100) / 100, Z.max(), 0.01):
        for line in g.lines(v): rows += [[float(a), float(b), float(v)] for a, b in line] + [["nan", "nan", "nan"]]
    write("surface_contours.csv", ["x", "y", "level"], rows)

def shares(name, key, source):
    """Sorted wasted shares with the range of Proposition 1."""
    R = [r for r in csv.DictReader(open(os.path.join(ROOT, "results", name))) if r["source"] == source]; R.sort(key=lambda r: (float(r["share"]), float(r["high"]))); write(f"shares_{key}.csv", ["rank", "share", "low", "high", "olow", "ohigh"], [[k + 1] + [float(r[c]) for c in ("share", "low", "high", "ordered_low", "ordered_high")] for k, r in enumerate(R)])

def estimates():
    """Estimated against annotated share with the calibrated interval of WEAVER, and coverage against nominal level before and after calibration."""
    R = [r for r in csv.DictReader(open(os.path.join(ROOT, "results/scores_salt0.csv"))) if r["model"] == "weaver"]
    for s in SYSTEMS: write(f"estimate_{s.split('-')[0]}.csv", ["share", "median", "lo", "hi", "out"], [[float(r["share"]), float(r["median"]), float(r["clo"]), float(r["chi"]), int(not float(r["clo"]) - 1e-6 <= float(r["share"]) <= float(r["chi"]) + 1e-6)] for r in R if r["source"] == s])
    c = result("main_salt0.json")["calibration"]; write("calibration.csv", ["level"] + list(c["coverage"]), [[l] + [float(np.mean([c["coverage"][m][s][k] for s in SYSTEMS])) for m in c["coverage"]] for k, l in enumerate(c["levels"])])
    after = c.get("calibrated") or {}
    if after: write("calibration_after.csv", ["level"] + list(after), [[l] + [float(np.mean([after[m][s][k] for s in SYSTEMS])) for m in after] for k, l in enumerate(c["levels"])])

def ablation():
    """Change of the energy score when one part of WEAVER is removed, on the main systems and on LongRCA Bench."""
    A = result("ablation_scores.json")
    if not A or "main" not in A: return
    pick = [("no relations", "all relations"), ("no order", "order relations"), ("no same agent", "agent relations"), ("no content edges", "content relations"), ("no content features", "content features"), ("no content at all", "content features and relations"), ("no energy features", "energy features"), ("no ledger flags", "ledger flags"), ("no text", "text")]
    V = [A[c]["variants"] if c in A else {} for c in ("main", "longrca")]; n = len(pick); rows = []
    for k, (v, t) in enumerate(pick): rows.append([n - k, t] + [x for W in V for x in ([W[v]["change"]["diff"], W[v]["change"]["hi"] - W[v]["change"]["diff"], W[v]["change"]["diff"] - W[v]["change"]["lo"]] if v in W else ["nan"] * 3)])
    write("ablation.csv", ["y", "label", "main", "mainup", "maindown", "long", "longup", "longdown"], rows)

if __name__ == "__main__":
    root = sys.argv[1]; os.makedirs(OUT, exist_ok=True); main, trail = (C.load(root, C.CORPORA[c], PRIV) for c in ("main", "trail")); example(main); overview(main); surface(main, trail); estimates(); ablation()
    for s in SYSTEMS: shares("measure_runs.csv", s.split("-")[0], s)
    for s in L.SOURCES: shares("measure_runs_longrca.csv", s.replace("_", ""), s)
    m = result("measure.json")["systems"] | result("measure_longrca.json")["systems"]; write("shares_mean.csv", ["system", "runs", "mean", "lo", "hi"], [[k.split("-")[0] if k in SYSTEMS else k.replace("_", "").replace("-", ""), v["runs"], float(v["mean"]), *map(float, v["mean_ci"])] for k, v in m.items()])
    p = result("measure.json")["pays"]["magentic"]; order = ["Orchestrator (plan, answer)", "Orchestrator (ledger)", "WebSurfer", "FileSurfer", "Assistant"]; ix = [p["roles"].index(x) for x in order]
    write("pays_magentic.csv", ["row", "col", "share"], [[a, b, 100 * p["matrix"][i][j]] for a, i in enumerate(ix) for b, j in enumerate(ix)]); write("pays_magentic_rows.csv", ["row", "runs", "total"], [[a, int(p["erred"][i]), 100 * sum(p["matrix"][i])] for a, i in enumerate(ix)]); write("pays_magentic_cols.csv", ["col", "total", "overall"], [[b, 100 * p["spent_after"][j], 100 * p["total_share"][j]] for b, j in enumerate(ix)])
    z = result("sensitivity.json")
    if z:
        L4 = [("captain", "cap"), ("magentic", "mag"), ("trail-gai", "tra"), ("longrca", "lon")]; write("late.csv", ["d"] + [f"{b}{x}" for _, b in L4 for x in ("", "lo", "hi")], [[d] + [z["late"][a][k][d] for a, _ in L4 for k in ("mean", "lo", "hi")] for d in range(21)])
        band = lambda name, L: write(name, ["d"] + [b for _, b in L], [[d] + [z["late"][a]["hi"][d] for a, _ in L] for d in range(21)] + [[d] + [z["late"][a]["lo"][d] for a, _ in L] for d in range(20, -1, -1)]); band("late_band.csv", L4); band("late_band_longrca.csv", list(zip(L.SOURCES, ("swe", "ter", "tpl", "vit", "web"))))
        write("late_longrca.csv", ["d"] + [f"{b}{x}" for b in ("swe", "ter", "tpl", "vit", "web") for x in ("", "lo", "hi")], [[d] + [z["late"][a][k][d] for a in L.SOURCES for k in ("mean", "lo", "hi")] for d in range(21)])
    T = [r for r in main if r["err2"] is not None]; rows = [[r["w"], r["tail"][r["err2"]], int(r["err"] == r["err2"])] for r in T]; write("teams_same.csv", ["first", "second"], [x[:2] for x in rows if x[2]]); write("teams_different.csv", ["first", "second"], [x[:2] for x in rows if not x[2]])
    print(sorted(f for f in os.listdir(OUT) if f.endswith(".csv")))
