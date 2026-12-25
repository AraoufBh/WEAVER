"""LaTeX macros for every value quoted in the text, the highlights and the cover letter, each with the file it comes from.
Usage: python make_macros.py <data folder>   Results: paper/build/results_macros.tex, results/macros.json"""
import csv, glob, json, os, re, sys
import numpy as np
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); sys.path.insert(0, ROOT)
from weaver import corpus as C, data as D, evaluate as E, metrics as M, stats as S
OUT = {}; NOW = [""]
SHORT = {"captain": "Cap", "magentic": "Mag", "trail-gai": "Tra", "trail-swe": "Tsw", "tau": "Tau", "swe_bench_pro": "Swe", "terminal_bench_2": "Ter", "travelplanner": "Tpl", "vitabench": "Vit", "webarena_verified": "Web"}
MODEL = {"weaver": "Weaver", "flat": "Flat", "flat_nocontent": "Plain", "position": "Position", "lightgbm": "Boost", "constant": "Constant", "uniform": "Uniform", "ridge": "Ridge", "quantile": "Quantile", "gru": "Gru", "transformer": "Transformer", "gcn": "Gcn", "reading": "Reading"}

def load(name):
    p = os.path.join(ROOT, "results", name); NOW[0] = f"results/{name}"; return json.load(open(p)) if os.path.exists(p) else None
def put(name, text, source=None):
    assert re.fullmatch(r"[A-Za-z]+", name), name; assert name not in OUT, name; OUT[name] = dict(text=str(text), source=source or NOW[0])
def num(x, d=3):                                                      # minus sign in math mode, no negative zero
    t = f"{abs(x):.{d}f}"; return t if x >= 0 or float(t) == 0 else f"$-{t}$"
def pct(x, d=0): return f"{100 * x:.{d}f}"
def big(x): return f"{x:,.0f}"
def pval(p): return "$p<0.001$" if p < 0.001 else f"$p={p:.3f}$" if p < 0.0995 else f"$p={p:.2f}$"
def comparison(name, c, d=3):
    put(name, num(c["diff"], d)); put(name + "Size", f"{abs(c['diff']):.{d}f}"); put(name + "Lo", num(c["lo"], d)); put(name + "Hi", num(c["hi"], d)); put(name + "P", pval(c["p"]))
    put(name + "LoSize", f"{abs(c['lo']):.{d}f}"); put(name + "HiSize", f"{abs(c['hi']):.{d}f}")
    if "p_holm" in c: put(name + "Holm", pval(c["p_holm"]))

def example(main):
    r = next(r for r in main if r["key"] == "42684cf13d5fb9ea"); NOW[0] = "results/cv/main_salt0/weaver.json and the log of the run"; J = D.energy(r); n = len(J); k, k2 = r["err"], r["err2"]; orch = np.array([x.startswith("Orch") for x in r["roles"]])
    p = C.read(os.path.join(ROOT, "results/cv/main_salt0/weaver.json"))["pred"][r["key"]]; d = M.of_calls(r, p); after = np.arange(n) > k
    put("ExErrFirst", k + 1); put("ExErrSecond", k2 + 1); put("ExCalls", n); put("ExAfter", n - 1 - k); put("ExShare", pct(r["w"])); put("ExShareSecond", pct(r["tail"][k2])); put("ExOrch", pct(J[after & orch].sum() / J[after].sum())); from weaver import features as F; put("ExLoop", next(i + 1 for i, c in enumerate(r["calls"]) if F.flag(c["text"], "is_in_loop")) if "text" in r["calls"][0] else OUT_OLD["ExLoop"]["text"], "first ledger of the run in which is_in_loop is true")
    put("ExMedian", pct(M.quantile(d, 0.5))); put("ExLo", pct(M.interval(d)[0])); put("ExHi", pct(M.interval(d)[1]))

def measurement():
    a = load("measure.json"); src = NOW[0]; b = load("measure_longrca.json"); m = a["systems"] | b["systems"]; NOW[0] = "results/measure.json, results/measure_longrca.json"
    put("NRunsMeasured", big(sum(v["runs"] for v in m.values()))); put("NSystemsMeasured", {10: "ten"}.get(len(m), len(m))); put("NRunsUntouched", big(m["tau"]["runs"] + sum(v["runs"] for v in b["systems"].values()))); put("NRunsLong", big(sum(v["runs"] for v in b["systems"].values()))); put("NNodesLong", big(sum(v["calls"] for v in b["systems"].values()))); put("NCallsLong", big(sum(v["llm_calls"] for v in b["systems"].values())))
    out = sum(v["outside_nonlinear"] for v in m.values()); put("NOutsideGlm", {0: "no", 1: "one", 2: "two", 3: "three", 4: "four"}.get(out, out)); put("GlmExcess", f"{max(v['largest_excess'] for v in m.values()):.3f}"); assert sum(v["outside_linear"] for v in m.values()) == 0
    for k, v in m.items():
        s = SHORT[k]; put("Share" + s, pct(v["mean"])); put("Share" + s + "Lo", pct(v["mean_ci"][0])); put("Share" + s + "Hi", pct(v["mean_ci"][1])); put("Pooled" + s, pct(v["weighted"])); put("Low" + s, pct(v["low"])); put("High" + s, pct(v["high"])); put("OrdLow" + s, pct(v["ordered_low"])); put("OrdHigh" + s, pct(v["ordered_high"])); put("Tasks" + s, v["questions"]); put("Spread" + s, pct(v["scenario_range"], 1)); put("Counted" + s, pct(v["counted"])); put("Runs" + s, v["runs"]); put("Joules" + s, big(v["joules_run"])); put("After" + s, big(v["joules_after"])); put("Half" + s, pct(v["half"])); put("Zero" + s, pct(v["zero"]))
    means = [v["mean"] for v in m.values()]; put("ShareMin", pct(min(means))); put("ShareMax", pct(max(means))); put("SpreadMaxMain", pct(max(m[k]["scenario_range"] for k in ("captain", "magentic", "trail-gai")), 0)); put("SpreadMax", pct(max(v["scenario_range"] for v in m.values()), 0))
    put("MagNodes", big(m["magentic"]["calls"]), src); put("MagCalls", big(m["magentic"]["llm_calls"]), src)
    for k, v in (a["pays"] | b["pays"]).items(): put("Own" + SHORT[k], pct(v["own_share"]))
    p = a["pays"]["magentic"]; i = p["roles"].index("WebSurfer"); j = p["roles"].index("Orchestrator (ledger)"); o = p["roles"].index("Orchestrator (plan, answer)"); X = np.array(p["matrix"])
    put("WebErrs", int(p["erred"][i])); put("WebRunsShare", pct(X[i].sum())); put("WebOwn", pct(X[i, i])); put("WebLedger", pct(X[i, j])); put("WebOrch", pct(X[i, j] + X[i, o])); put("LedgerSpent", pct(X[:, j].sum())); put("OrchSpent", pct(X[:, j].sum() + X[:, o].sum())); put("OrchErrs", int(p["erred"][j] + p["erred"][o]))
    c = a["pays"]["captain"]; i = c["roles"].index("Manager"); put("ManagerErrs", int(c["erred"][i])); put("ManagerSpent", pct(c["spent_after"][i])); assert c["spent_after"][i] == 0
    t = a["teams"]; put("TeamRuns", t["runs"]); put("TeamSameCall", t["same_call"]); put("TeamSameRole", t["same_role"]); put("TeamDifferent", t["different"]); put("TeamDiff", num(t["share_diff"])); put("TeamDiffLo", num(t["share_diff_ci"][0])); put("TeamDiffHi", num(t["share_diff_ci"][1])); put("TeamMedian", num(t["share_diff_median"], 2)); put("TeamWithin", t["within_010"]); put("TeamDifferentWithin", {9: "nine"}.get(t["different_within_010"], t["different_within_010"]))
    put("TeamDiffDifferent", num(t["share_diff_different"], 2)); put("TeamPearson", num(t["pearson"], 2)); put("TeamIcc", num(t["icc"], 2)); put("TeamMeanFirst", pct(t["mean_first"])); put("TeamMeanSecond", pct(t["mean_second"])); put("TeamChanceLo", num(t["chance_diff_uniform"], 2)); put("TeamChanceHi", num(t["chance_diff_shuffled"], 2)); put("TeamRole", num(t["role_error"], 3)); put("TeamDistance", f"{t['distance_median']:.0f}")
    R = list(csv.DictReader(open(os.path.join(ROOT, "results/measure_runs.csv")))) + list(csv.DictReader(open(os.path.join(ROOT, "results/measure_runs_longrca.csv")))); NOW[0] = "results/measure_runs.csv, results/measure_runs_longrca.csv"
    for k, s in SHORT.items(): r = [x for x in R if x["source"] == k]; put("Left" + s, f"{np.median([int(x['calls']) - 1 - int(x['err']) for x in r]):g}"); put("Length" + s, f"{np.median([int(x['calls']) for x in r]):.0f}")
    r = [x for x in R if x["source"] == "magentic"]; w, J = (np.array([float(x[c]) for x in r]) for c in ("share", "joules")); put("MagCostlyHalf", pct(w[J > np.median(J)].mean())); put("MagCheapHalf", pct(w[J <= np.median(J)].mean()))

def overlap(main, trail):
    NOW[0] = "hashed question keys in data/features"; q = {s: {r["q"] for r in main if r["source"] == s} for s in ("captain", "magentic")}; put("SharedCaptainMagentic", len(q["captain"] & q["magentic"])); put("SharedTrail", sum(r["q"] in q["captain"] | q["magentic"] for r in trail))
    put("NFeatures", main[0]["X"].shape[1]); from weaver import models as Z; h = max(Z.SPACE["weaver"]["hidden"]); d = main[0]["X"].shape[1] + max(Z.SPACE["weaver"]["text"]); put("MaxParameters", (d + 3) * h + 8, "(d+3)h+8 with the largest search values"); assert (d + 3) * h + 8 < 1000
    f = glob.glob(os.path.join(ROOT, "data", "private", "maglines.json")); put("MagLines", big(json.load(open(f[0]))) if f else OUT_OLD.get("MagLines", {}).get("text", "??"), "count of the records of the 58 logs")

def main_results():
    r = load("main_salt0.json"); Q = r["summary"]
    for m, v in Q.items():
        if m in E.RULES[:4]: continue
        n = MODEL[m]; put("Score" + n, num(v["mean"]["crps"])); put("Mae" + n, num(v["mean"]["mae"])); put("Role" + n, num(v["mean"]["role"]))
        if m in ("weaver", "position", "lightgbm", "flat", "flat_nocontent", "constant"):
            for s in ("captain", "magentic", "trail-gai"): put(f"Score{n}{SHORT[s]}", num(v[s]["crps"])); put(f"Mae{n}{SHORT[s]}", num(v[s]["mae"]))
    w = Q["weaver"]["mean"]; put("CoverRaw", pct(w["inside"])); put("CoverConf", pct(w["cinside"])); put("WidthRaw", num(w["width"], 2)); put("WidthConf", num(w["cwidth"], 2)); put("ExactWeaver", pct(w["exact"])); put("ExactPosition", pct(Q["position"]["mean"]["exact"])); put("ScoreWeaverLo", num(w["crps_ci"][0])); put("ScoreWeaverHi", num(w["crps_ci"][1]))
    k = r["calibration"]; v = k["calibrated"]["weaver"]
    for l, n in ((0.5, "Fifty"), (0.7, "Seventy"), (0.9, "Ninety")): i = int(np.argmin(np.abs(np.array(k["levels"]) - l))); put("CalCover" + n, pct(np.mean([v[s][i] for s in ("captain", "magentic", "trail-gai")]))); put("RawCover" + n, pct(np.mean([k["coverage"]["weaver"][s][i] for s in ("captain", "magentic", "trail-gai")])))
    for x in r["primary"]: comparison("Main" + MODEL[x["b"]], x)
    for x in r["primary"]:
        for s, v in x["by"].items(): comparison(f"Main{MODEL[x['b']]}{SHORT[s]}", v)
    for x in r["exploratory"]:
        if x["metric"] == "crps" and x["b"] in MODEL: comparison("Main" + MODEL[x["b"]], x)

def others():
    def size(d, h, k): return (d + 1) * h + k * (4 * h * (h + 1) + (h + 1) * 2 * h + (2 * h + 1) * h + 4 * h) + h + 1         # input, attention, two dense layers, two normalisations per block, output
    n = [size(33 + c["text"], c["hidden"], c["layers"]) for k in ("main", "trail") for c in json.load(open(os.path.join(ROOT, f"results/cv/{k}_salt0/transformer.json")))["configs"]]; put("TransformerParamsLo", big(min(n)), "results/cv/*_salt0/transformer.json"); put("TransformerParamsHi", big(max(n)), "results/cv/*_salt0/transformer.json")
    n = [(lambda d, h, k: (d + 1) * h + h + 1 + k * (h + 1) * h)(33 + c["text"], c["hidden"], c["layers"]) for k in ("main", "trail") for c in json.load(open(os.path.join(ROOT, f"results/cv/{k}_salt0/gcn.json")))["configs"]]; put("GcnParamsLo", big(min(n)), "results/cv/*_salt0/gcn.json"); put("GcnParamsHi", big(max(n)), "results/cv/*_salt0/gcn.json")
    v = [load("main_salt0.json")["summary"][m]["mean"]["crps"] for m in ("weaver", "flat", "flat_nocontent", "gru", "transformer", "gcn")]; put("NetworksLow", num(min(v))); put("NetworksHigh", num(max(v)))
    for x in load("main_salt0.json")["others"]: comparison(MODEL[x["a"]] + "Vs" + MODEL[x["b"]], x)

def reading():
    r = load("reading/score.json"); Q = r["summary"]
    for m in ("reading", "weaver", "lightgbm", "position"):
        for s in ("captain", "magentic"): put(f"Read{MODEL[m]}{SHORT[s]}", num(Q[m][s]["crps"])); put(f"ReadExact{MODEL[m]}{SHORT[s]}", pct(Q[m][s]["exact"]))
    comparison("ReadMinusWeaver", r["comparisons"]["weaver"]); comparison("ReadMinusBoost", r["comparisons"]["lightgbm"]); put("ReadTokens", big(round(r["tokens_read"], -3))); 
    for s in ("captain", "magentic"): put("ReadJoules" + SHORT[s], big(r["joules_read"][s])); put("ReadAfter" + SHORT[s], big(r["joules_after"][s]))

def untouched():
    u = {k: load(f"untouched_{k}.json") for k in ("tau", "longrca", "trail-swe")}; NOW[0] = "results/untouched_tau.json, results/untouched_longrca.json"; fam = []
    for k, n in (("longrca", "Long"), ("tau", "Tau")):
        for m, v in u[k]["summary"].items():
            if m in E.RULES[:4]: continue
            put(f"{n}{MODEL[m]}", num(v["mean"]["crps"])); put(f"{n}Mae{MODEL[m]}", num(v["mean"]["mae"]))
        fam += [dict(x, k=n) for x in u[k]["comparisons"] if x["metric"] == "crps" and x["b"] in ("position", "lightgbm")]; w = u[k]["summary"]["weaver"]["mean"]; put(n + "CoverRaw", pct(w["inside"])); put(n + "CoverConf", pct(w["cinside"]))
    E.family(fam)                                                            # family B of the plan: four tests
    for x in fam: comparison(f"{x['k']}Vs{MODEL[x['b']]}", x)
    for k, n in (("longrca", "Long"), ("tau", "Tau")):
        for x in u[k]["comparisons"]:
            if x["metric"] == "crps" and x["b"] in ("flat", "constant"): comparison(f"{n}Vs{MODEL[x['b']]}", x)
            if x["metric"] == "crps" and x["b"] == "constant" and k == "longrca": [comparison(f"LongVsConstant{SHORT[q]}", v) for q, v in x["by"].items()]
    for s in ("travelplanner", "swe_bench_pro", "terminal_bench_2", "vitabench", "webarena_verified"):
        for m in ("weaver", "constant", "flat", "position"): put(f"Long{MODEL[m]}{SHORT[s]}", num(u["longrca"]["summary"][m][s]["crps"]))

def surface():
    r = list(csv.DictReader(open(os.path.join(ROOT, "paper/build/surface_range.csv"))))[0]; NOW[0] = "paper/build/surface_range.csv"; put("SurfaceLow", pct(float(r["low"]))); put("SurfaceHigh", pct(float(r["high"]))); put("SurfaceMeasuredLow", pct(float(r["measuredlow"]))); put("SurfaceMeasuredHigh", pct(float(r["measuredhigh"])))

def sensitivity():
    r = load("sensitivity.json"); t = r["second_team"]["models"]
    for m in ("weaver", "position", "lightgbm", "flat"): put("Team" + MODEL[m], num(t[m]["mae_first"])); put(f"Team{MODEL[m]}Second", num(t[m]["mae_second"]))
    comparison("TeamWeaverDiff", t["weaver"]["against_teams"]); comparison("TeamPositionDiff", t["position"]["against_teams"]); h = max(v[s]["mean_abs"] for v in r["hidden"].values() for s in v); put("HiddenMaxText", num(np.ceil(h * 100) / 100, 2)); put("HiddenLargest", num(max(v[s]["largest"] for v in r["hidden"].values() for s in v))); put("CounterLargest", num(max(v[s]["largest"] for v in r["counter"].values() for s in v)))
    d = [v["weaver_position"] for v in r["scenarios"].values()]; put("ScenarioPosLow", num(min(x["diff"] for x in d))); put("ScenarioPosHigh", num(max(x["diff"] for x in d))); assert all(x["hi"] < 0 for x in d); assert all(v["weaver_lightgbm"]["lo"] < 0 < v["weaver_lightgbm"]["hi"] for v in r["scenarios"].values())
    for s, n in (("captain", "Cap"), ("magentic", "Mag"), ("trail-gai", "Tra"), ("longrca", "Long"), ("swe_bench_pro", "Swe"), ("webarena_verified", "Web")):
        for k, w in ((0, "Zero"), (2, "Two"), (5, "Five"), (10, "Ten"), (20, "Twenty")): put(f"Late{n}{w}", pct(r["late"][s]["mean"][k]))
    c = r["counted"]["score"]; put("CountedScoreWeaver", num(c["weaver"]["mean"])); put("CountedScorePosition", num(c["position"]["mean"]))

def inside():
    r = load("inside_longrca.json")
    for m, v in r["summary"].items():
        if m in ("weaver", "flat", "flat_nocontent", "position", "lightgbm", "constant"): put("Inside" + MODEL[m], num(v["mean"]["crps"]))
    for x in r["comparisons"]:
        if x["a"] == "weaver" and x["metric"] == "crps": comparison("InsideVs" + MODEL[x["b"]], x)
    w = r["summary"]["weaver"]["mean"]; put("InsideCover", pct(w["inside"])); put("InsideWidth", num(w["width"], 2)); a, b = load("main_salt0.json")["summary"], r["summary"]; put("GainMain", pct(1 - a["weaver"]["mean"]["crps"] / a["constant"]["mean"]["crps"])); put("GainInside", pct(1 - b["weaver"]["mean"]["crps"] / b["constant"]["mean"]["crps"]))

def transfer():
    T = load("transfer_scores.json")
    if not T: return
    for k, n in (("Who&When to TRAIL", "WhoTrail"), ("CaptainAgent to Magentic-One", "CapMag"), ("Magentic-One to CaptainAgent", "MagCap")):
        if k not in T.get("who", {}): continue
        v = T["who"][k]
        for m in ("weaver", "flat", "position", "lightgbm", "constant"): put(f"Move{n}{MODEL[m]}", num(v["score"][m]))
        for b, c in v["comparisons"].items(): comparison(f"Move{n}Vs{MODEL[b]}", c)
    if len(T.get("who", {})) == 3:                                        # five tests on new systems: LongRCA Bench, tau-bench and three transfers
        five = [{c["b"]: c for c in load(f"untouched_{k}.json")["comparisons"] if c["metric"] == "crps"} for k in ("longrca", "tau")] + [v["comparisons"] for v in T["who"].values()]; NOW[0] = "results/untouched_longrca.json, results/untouched_tau.json, results/transfer_scores.json"; W = {0: "none", 1: "one", 2: "two", 3: "three", 4: "four", 5: "five"}
        for b in ("position", "lightgbm", "constant", "flat"): put("NewWins" + MODEL[b], W[sum(x[b]["hi"] < 0 for x in five)]); put("NewLosses" + MODEL[b], W[sum(x[b]["lo"] > 0 for x in five)])
        put("NewTests", W[len(five)]); T_ = {"none": "never", "one": "once", "two": "twice", "three": "three times"}; put("NewWinsFlatTimes", T_[OUT["NewWinsFlat"]["text"]]); put("NewLossesFlatTimes", T_[OUT["NewLossesFlat"]["text"]])
    if "longrca" in T:
        v = T["longrca"]
        for m in ("weaver", "flat", "position", "lightgbm", "constant"): put(f"MoveLong{MODEL[m]}", num(v["score"][m]["mean"]))
        for b, c in v["comparisons"].items(): comparison(f"MoveLongVs{MODEL[b]}", c)
        n = {k: x["runs"] for k, x in load("measure_longrca.json")["systems"].items()}; t = [sum(n.values()) - x for x in n.values()]; put("LongTrainLo", big(min(t))); put("LongTrainHi", big(max(t)))

def ablation():
    A = load("ablation_scores.json")
    if not A or "main" not in A: return
    N = {"no relations": "NoRelations", "no order": "NoOrder", "no same agent": "NoAgent", "no content edges": "NoContentEdges", "no content features": "NoContentFeatures", "no content at all": "NoContent", "no energy features": "NoEnergy", "no ledger flags": "NoFlags", "no text": "NoText", "loss: exact call": "LossStep", "loss: energy score": "LossEnergy", "loss: both": "LossBoth", "4 hidden units": "HiddenFour", "64 hidden units": "HiddenSixtyFour", "random labels": "RandomLabels"}
    for c, p in (("main", "Abl"), ("longrca", "AblLong")):
        if c not in A: continue
        V = A[c]["variants"]; put(p + "Full", num(V["full"]["score"]))
        for v, n in N.items():
            if v in V: put(p + n + "Score", num(V[v]["score"])); comparison(p + n, V[v]["change"])
        o = V["random labels"]; comparison(p + "RandomVsUniform", o["against_uniform"]); comparison(p + "RandomVsConstant", o["against_constant"]); part = [v for v in V if v not in ("full", "random labels")]; put(p + "Largest", num(max(abs(V[v]["change"]["diff"]) for v in part))); put(p + "Crossing", "all" if all(V[v]["change"]["lo"] < 0 < V[v]["change"]["hi"] for v in part) else "not all")
        for k, w in A[c]["weights"].items():
            q = {"main": "WeightWho", "trail": "WeightTrail", "longrca": "WeightLong"}[k]
            for i, n in enumerate(("Previous", "Next", "AgentBefore", "AgentAfter", "Reuses", "ReusedBy")): put(q + n, num(w["mean"][i], 2)); put(q + n + "Positive", pct(w["positive"][i])); put(q + n + "Negative", pct(1 - w["positive"][i])); put(q + n + "Sd", num(w["sd_seeds"][i], 2))
            put(q + "Networks", w["networks"]); put(q + "Most", pct(max(max(x, 1 - x) for x in w["positive"])))

def salts():
    r = load("salts.json"); n = len(r["salts"])
    if n < 2: return
    W = {2: "two", 3: "three", 4: "four", 5: "five", 6: "six"}; put("SaltN", W[n]); put("SaltOther", W.get(n - 1, "one"))
    for b, c in r["pooled"].items(): comparison("SaltPooled" + MODEL[b], c)
    for m in ("weaver", "flat", "position", "lightgbm", "constant"): put("Salt" + MODEL[m], num(r["mean"][m])); put("SaltSd" + MODEL[m], num(r["sd"][m]))
    for b, d in r["difference"].items(): put("SaltDiff" + MODEL[b], num(d["mean"])); put("SaltDiffLo" + MODEL[b], num(d["low"])); put("SaltDiffHi" + MODEL[b], num(d["high"])); put("SaltNegative" + MODEL[b], W.get(d["negative"], d["negative"] if d["negative"] else "none"))

def cost():
    r = load("cost.json")
    if not r: return
    for m in ("weaver", "flat", "position", "lightgbm"):
        t, p = r[m]["train"], r[m]["predict"]; n = MODEL[m]; put("CostTrain" + n, f"{t['total_seconds']:.0f}"); put("CostLatency" + n + "Cap", f"{p['by']['captain']['total_ms']:.0f}"); put("CostLatency" + n + "Mag", f"{p['by']['magentic']['total_ms']:.0f}"); put("CostSlowest" + n, f"{p['by']['magentic']['slowest_ms']:.0f}"); put("CostSize" + n, big(p["size_kb"])); put("CostMemory" + n, big(p["memory_mb"]))
    put("CostClock", re.search(r"[\d.]+ ?GHz", r["machine"]["processor"])[0].replace("GHz", " GHz")); put("CostParameters", r["weaver"]["train"]["parameters"]); put("CostImports", big(r["import_memory_mb"]))

def added():
    """Baselines tested on new systems after the untouched check of the frozen models."""
    A = load("added_scores.json")
    if not A: return
    K = (("LongRCA Bench", "Long"), ("tau-bench", "Tau"), ("Who&When to TRAIL", "WhoTrail"), ("CaptainAgent to Magentic-One", "CapMag"), ("Magentic-One to CaptainAgent", "MagCap"))
    for m, v in A.items():
        for k, n in K:
            put(f"Added{MODEL[m]}{n}", num(v[k]["score"]))
            for b in ("weaver", "flat", "lightgbm"): comparison(f"Added{MODEL[m]}{n}Vs{MODEL[b]}", v[k]["comparisons"][b])
        W = {0: "none", 1: "one", 2: "two", 3: "three", 4: "four", 5: "five"}; c = [v[k]["comparisons"]["weaver"] for k, _ in K]; put(f"Added{MODEL[m]}Worse", W[sum(x["lo"] > 0 for x in c)]); put(f"Added{MODEL[m]}Better", W[sum(x["hi"] < 0 for x in c)]); put(f"NewMean{MODEL[m]}", num(np.mean([v[k]["score"] for k, _ in K])))
    u, x, t = (load(n) for n in ("untouched_longrca.json", "untouched_tau.json", "transfer_scores.json")); NOW[0] = "results/untouched_*.json, results/transfer_scores.json, results/added_scores.json"
    for m in ("constant", "position", "lightgbm", "flat", "weaver"): put(f"NewMean{MODEL[m]}", num(np.mean([u["summary"][m]["mean"]["crps"], x["summary"][m]["mean"]["crps"]] + [v["score"][m] for v in t["who"].values()])))

def extra():
    r = load("stepfinder.json")
    if not r: return
    put("ExtraRuns", big(sum(r["runs"].values())))
    for m in ("weaver", "lightgbm"):
        for s in ("captain", "magentic"): put(f"Extra{MODEL[m]}{SHORT[s]}Before", num(r[m]["crps"][s][0])); put(f"Extra{MODEL[m]}{SHORT[s]}After", num(r[m]["crps"][s][1]))
        comparison("Extra" + MODEL[m], r[m]["crps_change"])

def errors():
    r = load("largest_errors.json"); W = {2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine"}; n = lambda k: W.get(k, k)
    put("ErrTotal", len(r)); put("ErrLater", n(sum(x["top"] > x["marked"] for x in r))); put("ErrEarlier", n(sum(x["top"] < x["marked"] for x in r))); put("ErrSame", n(sum(x["top"] == x["marked"] for x in r))); put("ErrCap", sum(x["source"] == "captain" for x in r)); put("ErrMag", sum(x["source"] == "magentic" for x in r)); put("ErrTra", sum(x["source"] == "trail-gai" for x in r))
    m = [x for x in r if x["second_share"] is not None and x["second"] != x["marked"]]; put("ErrSecondCloser", n(sum(abs(x["median"] - x["second_share"]) < x["error"] - 0.1 for x in m))); put("ErrSecondRuns", n(len(m)))

def tree():
    t = load("tree.json"); a, b = t["main"], t["trail"]; put("TreeFidelityMain", num(a["fidelity"], 2)); put("TreeFidelityTrail", num(b["fidelity"], 2)); put("TreeRankMain", num(a["rank"], 2)); put("TreeRankTrail", num(b["rank"], 2)); top = a["rules"][0]; cut = {f: float(np.expm1(v)) for f, o, v in top["path"]}
    assert [f for f, _, _ in top["path"]] == ["stalls", "size", "reused"]; put("TreeReused", f"{round(cut['reused'], -1):.0f}"); put("TreeStalls", {2: "two", 1: "one", 3: "three"}[int(cut["stalls"])]); put("TreeTopLift", f"{top['lift']:.1f}"); put("TreeTopCalls", top["calls"])
    late = [r for r in a["rules"] if any(f == "stalls" and o == ">" for f, o, _ in r["path"])]; n = sum(r["calls"] for r in late); put("TreeLateCalls", n); put("TreeLateLift", f"{sum(r['decisive'] * r['calls'] for r in late) / sum(r['expected'] * r['calls'] for r in late):.1f}")

def claims():
    """Statements that the text makes in words. The script stops if a result no longer supports one of them."""
    J = lambda n: json.load(open(os.path.join(ROOT, "results", n))); a, u, t, r, w, z = J("measure.json"), {k: J(f"untouched_{k}.json")["summary"] for k in ("longrca", "tau")}, J("transfer_scores.json")["who"], J("reading/score.json")["summary"], J("main_salt0.json")["summary"], J("sensitivity.json"); sc = lambda m: w[m]["mean"]["crps"]
    p = a["pays"]["magentic"]; X = np.array(p["matrix"]); i = p["roles"].index("WebSurfer"); o = [k for k, x in enumerate(p["roles"]) if x.startswith("Orch")]; assert X[i, o].sum() > X[i].sum() / 2, "more than half of that part was spent by the orchestrator"
    assert 0.18 < 1 - sc("position") / sc("constant") < 0.22, "position removes a fifth of the score of the constant"; assert min(sc(m) for m in E.RULES[:4]) > sc("constant") + 0.05, "the four rules that name one call are worse than the constant"; assert 0.005 < abs(a["teams"]["mean_first"] - a["teams"]["mean_second"]) < 0.015, "mean shares differ by about one point"; assert z["late"]["captain"]["mean"][5] < 0.01, "almost nothing is left after five nodes"
    assert r["reading"]["captain"]["crps"] < r["weaver"]["captain"]["crps"] and r["reading"]["magentic"]["crps"] > r["weaver"]["magentic"]["crps"], "reader better on short runs, worse on long ones"; assert OUT["LeftTra"]["text"] == "2" and int(OUT["ExErrSecond"]["text"]) - int(OUT["ExErrFirst"]["text"]) == 4
    new = [{m: v["score"][m] for m in ("weaver", "flat", "lightgbm")} for v in t.values()] + [{m: v[m]["mean"]["crps"] for m in ("weaver", "flat", "lightgbm")} for v in u.values()]; assert all(max(x["weaver"], x["flat"]) < x["lightgbm"] for x in new), "both small networks beat the boosted trees on every new system"
    l = J("transfer_scores.json")["longrca"]["comparisons"]; assert l["lightgbm"]["lo"] > 0 and J("transfer_scores.json")["longrca"]["score"]["weaver"]["mean"] > u["longrca"]["weaver"]["mean"]["crps"], "with several hundred training runs the boosted trees lead, and WEAVER is no better than the frozen one"; assert OUT["NewWinsPosition"]["text"] == OUT["NewWinsBoost"]["text"] == OUT["NewTests"]["text"], "WEAVER beats position and LightGBM in every test"; assert t["Magentic-One to CaptainAgent"]["comparisons"]["constant"]["lo"] > 0 and u["tau"]["constant"]["mean"]["crps"] < u["tau"]["weaver"]["mean"]["crps"]
    assert w["position"]["trail-gai"]["mae"] == min(w[m]["trail-gai"]["mae"] for m in w if m not in E.RULES[:4]), "position only has the lowest absolute error on TRAIL"; assert sorted(w, key=lambda m: w[m]["mean"]["crps"])[:2] == ["transformer", "gcn"], "the Transformer and the graph convolution have the two lowest scores"; g = {k[7:]: float(v["text"]) for k, v in OUT.items() if k.startswith("NewMean")}; assert sorted(g, key=g.get)[:5] == ["Flat", "Weaver", "Gcn", "Transformer", "Constant"], "order of the mean scores on new systems"; assert OUT["AddedTransformerWhoTrailVsWeaverLo"]["text"][0] == OUT["AddedTransformerCapMagVsWeaverLo"]["text"][0] == OUT["AddedGcnWhoTrailVsWeaverLo"]["text"][0] == "0" and [OUT[f"Added{m}{k}"]["text"] for m in ("Transformer", "Gcn", "Gru") for k in ("Worse", "Better")] == ["two", "none", "one", "none", "three", "one"], "larger networks against WEAVER on new systems"; y = J("salts.json"); assert len(y["salts"]) == 6 and y["difference"]["position"]["negative"] == 6 and y["pooled"]["lightgbm"]["lo"] < 0 < y["pooled"]["lightgbm"]["hi"] and y["pooled"]["flat"]["lo"] < 0 < y["pooled"]["flat"]["hi"], "six fold assignments"; assert all(x["by"]["trail-gai"]["lo"] < 0 < x["by"]["trail-gai"]["hi"] for x in J("main_salt0.json")["others"] + J("main_salt0.json")["primary"] if x["b"] == "position"), "no model beats position reliably on TRAIL"; x = J("stepfinder.json"); assert x["weaver"]["crps_change"]["lo"] > 0 and all(x[k]["crps"]["magentic"][1] > x[k]["crps"]["magentic"][0] and x[k]["crps"]["magentic"][1] - x[k]["crps"]["magentic"][0] > x[k]["crps"]["captain"][1] - x[k]["crps"]["captain"][0] for k in ("weaver", "lightgbm")), "extra training data hurt, most on Magentic-One"; assert OUT["AblCrossing"]["text"] == "all", "every ablation interval includes zero"; assert OUT["AblLongNoEnergyHi"]["text"].startswith("$-") and abs(J("ablation_scores.json")["longrca"]["variants"]["no relations"]["change"]["hi"]) < 0.0025, "no useful effect of the relations on LongRCA Bench"
    c = next(x for x in J("untouched_longrca.json")["comparisons"] if x["b"] == "constant" and x["metric"] == "crps")["by"]; assert c["swe_bench_pro"]["hi"] < 0 < c["travelplanner"]["lo"] and c["terminal_bench_2"]["diff"] < 0 and all(c[k]["lo"] < 0 < c[k]["hi"] for k in ("terminal_bench_2", "vitabench", "webarena_verified")) and c["terminal_bench_2"]["hi"] < 0.005, "gain over the constant by source of LongRCA Bench"; assert z["late"]["webarena_verified"]["mean"][20] < 0.01, "almost nothing left after twenty nodes in WebArena Verified"; assert x["lightgbm"]["crps_change"]["lo"] > 0, "extra training data made LightGBM worse too"
    v = J("ablation_scores.json"); assert v["main"]["variants"]["random labels"]["against_constant"]["hi"] > 0 and v["longrca"]["variants"]["random labels"]["against_constant"]["lo"] > 0, "random labels: no better than the constant, worse on LongRCA Bench"; assert max(max(q.values()) for q in ({s_: w_["mean_abs"] for s_, w_ in y_.items()} for y_ in list(z["hidden"].values()) + list(z["counter"].values()))) < 0.01, "hidden prompt parts and token counters move the shares by less than 0.01"
    assert min(v["mean"] for v in list(a["systems"].values()) + list(J("measure_longrca.json")["systems"].values())) == a["systems"]["trail-gai"]["mean"]; assert a["pays"]["magentic"]["own_share"] < 0.5, "most energy after errors in Magentic-One is spent by roles that had not erred"; assert OUT["OwnTra"]["text"] and a["pays"]["trail-gai"]["own_share"] > 0.7

if __name__ == "__main__":
    old = os.path.join(ROOT, "results", "macros.json"); OUT_OLD = json.load(open(old)) if os.path.exists(old) else {}; root = sys.argv[1]; priv = os.path.join(ROOT, "data", "private"); main, trail = (C.load(root, C.CORPORA[c], priv) for c in ("main", "trail"))
    logs = sorted(glob.glob(f"{root}/Agents_Failure_Attribution/Who&When/Hand-Crafted/*.json"))
    if logs: os.makedirs(priv, exist_ok=True); json.dump(sum(len(json.load(open(f))["history"]) for f in logs), open(os.path.join(priv, "maglines.json"), "w"))
    example(main); overlap(main, trail); measurement(); main_results(); others(); reading(); untouched()
    for f in ("surface", "sensitivity", "errors", "tree", "ablation", "transfer", "salts", "cost", "inside", "added", "extra"):
        if f in globals(): globals()[f]()
    claims()
    json.dump(OUT, open(old, "w"), indent=1); open(os.path.join(ROOT, "paper/build/results_macros.tex"), "w").write("% Written by scripts/make_macros.py. Do not edit: every value comes from a result file (results/macros.json names it).\n" + "".join(f"\\newcommand{{\\{k}}}{{{v['text']}}}\n" for k, v in OUT.items())); print(len(OUT), "macros")
