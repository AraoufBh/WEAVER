"""LaTeX tables of the article and its appendices, written from the result files. No number is typed by hand.
Usage: python make_tables.py   Results: paper/build/table_*.tex"""
import csv, json, os, sys
import numpy as np
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); OUT = os.path.join(ROOT, "paper", "build")

def load(name): p = os.path.join(ROOT, "results", name); return json.load(open(p)) if os.path.exists(p) else None
def save(name, text): open(os.path.join(OUT, name), "w").write(text)
def ranked(rows, cols, fmt="{:.3f}", low=True, skip=()):
    """Cells as text, best value of each column in bold and second best in italic (ties share the mark). rows: list of (name, {column: value})."""
    out = {n: {} for n, _ in rows}
    for c in cols:
        v = {n: r[c] for n, r in rows if n not in skip and r.get(c) is not None and np.isfinite(r[c])}; seen = sorted({fmt.format(x) for x in v.values()}, key=float, reverse=not low)
        for n, r in rows:
            x = r.get(c)
            if x is None or not np.isfinite(x): out[n][c] = "n/a"; continue
            t = fmt.format(x); k = seen.index(t) if n not in skip else 9; out[n][c] = rf"\textbf{{{t}}}" if k == 0 else rf"\textit{{{t}}}" if k == 1 else t
    return out
def pct(x, d=1): return f"{100 * x:.{d}f}"
def big(x): return f"{x:,.0f}"

SYS = [("captain", "CaptainAgent", "main, first definition"), ("magentic", "Magentic-One", "main, first definition"), ("trail-gai", "TRAIL, GAIA", "main, second definition"), ("trail-swe", "TRAIL, SWE-bench", "side check"), ("tau", r"$\tau$-bench retail", "untouched"),
       ("swe_bench_pro", "LongRCA, SWE-bench Pro", "untouched"), ("terminal_bench_2", "LongRCA, Terminal-Bench 2", "untouched"), ("travelplanner", "LongRCA, TravelPlanner", "untouched"), ("vitabench", "LongRCA, VitaBench", "untouched"), ("webarena_verified", "LongRCA, WebArena Verified", "untouched")]

def corpus():
    m = load("measure.json")["systems"] | load("measure_longrca.json")["systems"]; L = []
    for k, name, use in SYS:
        s = m[k]; L.append(" & ".join([name, str(s["runs"]), big(s["calls"]), f"{s['calls_median']:.0f}", f"{pct(s['mean'])} [{pct(s['mean_ci'][0])}, {pct(s['mean_ci'][1])}]", pct(s["weighted"]), f"{pct(s['low'])} to {pct(s['high'])}", f"{pct(s['ordered_low'])} to {pct(s['ordered_high'])}", pct(s["scenario_range"]), pct(s["counted"]), big(s["joules_run"])]) + r" \\")
    save("table_corpus.tex", r"""\begin{table*}[t]
\centering
\caption{Corpora of failed runs and the share of their estimated energy spent after the decisive error. Shares are in percent of the energy of a run, in the central cost scenario. Pooled share: all energy after errors over all energy of the corpus. Any cost: mean of the two bounds of Proposition~1. Ordered cost: the same when a cached token costs no more than a fresh one and a fresh one no more than a generated one. Scenario spread: mean difference between the largest and the smallest share over the seven scenarios. Error counted: mean share when the erroneous node is included.}\label{tab:corpus}
\vspace{3pt}
\footnotesize
\setlength{\tabcolsep}{4.6pt}
\begin{tabular}{@{}lrrrcrccrrr@{}}
\toprule
 & & & Nodes & Mean share & Pooled & \multicolumn{2}{c}{Range of the share} & Scenario & Error & Energy \\
\cmidrule(lr){7-8}
Corpus & Runs & Nodes & per run & [95\% interval] & share & any cost & ordered cost & spread & counted & per run (J) \\
\midrule
\multicolumn{11}{@{}l}{\emph{Main corpus}} \\
""" + "\n".join(L[:3]) + "\n\\addlinespace\n\\multicolumn{11}{@{}l}{\\emph{Side check}} \\\\\n" + L[3] + "\n\\addlinespace\n\\multicolumn{11}{@{}l}{\\emph{Untouched until every choice was final}} \\\\\n" + "\n".join(L[4:]) + r"""
\bottomrule
\end{tabular}

\smallskip
\begin{minipage}{0.97\textwidth}\footnotesize Nodes per run: median. Energy per run: mean, scenario Qwen3.6-35B-A3B on A100 with prompt caching. The logs come from other models, so joules state what these token counts would cost in that scenario.\end{minipage}
\end{table*}
""")

ORDER = ["constant", "uniform", "position", "ridge", "quantile", "lightgbm", "flat_nocontent", "flat", "gru", "transformer", "gcn", "weaver"]
NAME = {"constant": "Constant", "first": "First call", "second": "Second call", "middle": "Middle call", "last": "Last call", "uniform": "All calls equal", "position": "Position only", "ridge": "Ridge on the whole run", "quantile": "Quantile boosting on the whole run", "lightgbm": "LightGBM per call",
        "flat_nocontent": "Network without relations or content", "flat": "Network without relations", "gru": "Recurrent network", "transformer": "Transformer", "gcn": "Graph convolution, AFANet style", "weaver": "WEAVER"}

def main_table():
    r = load("main_salt0.json"); S = r["summary"]; t = load("measure.json")["teams"]; sy = ["captain", "magentic", "trail-gai"]; names = [m for m in ORDER if m in S]
    rows = [(m, {f"c{i}": S[m][s]["crps"] for i, s in enumerate(sy)} | {"cm": S[m]["mean"]["crps"]} | {f"a{i}": S[m][s]["mae"] for i, s in enumerate(sy)} | {"role": S[m]["mean"]["role"]}) for m in names]; C = ranked(rows, ["c0", "c1", "c2", "cm", "a0", "a1", "a2", "role"]); L = []
    for m in names:
        o = S[m]["mean"]; ex = "n/a" if not np.isfinite(o["exact"]) else pct(o["exact"], 0); L.append(" & ".join([NAME[m], C[m]["c0"], C[m]["c1"], C[m]["c2"], C[m]["cm"], f"[{o['crps_ci'][0]:.3f}, {o['crps_ci'][1]:.3f}]" if "crps_ci" in o else "", C[m]["a0"], C[m]["a1"], C[m]["a2"], C[m]["role"], pct(o["cinside"], 0) if np.isfinite(o["cinside"]) else "n/a", f"{o['cwidth']:.2f}" if np.isfinite(o["cwidth"]) else "n/a", ex]) + r" \\")
    save("table_main.tex", r"""\begin{table*}[t]
\centering
\caption{Main comparison by nested cross-validation over tasks, with ten seeds. Energy score, absolute error of the median share and error by role are in shares of the energy of a run, and lower is better. The interval of the mean score comes from a bootstrap over tasks. Coverage and width belong to the calibrated 80\% interval. Best value in bold, second best in italic.}\label{tab:main}
\vspace{3pt}
\footnotesize
\setlength{\tabcolsep}{3.6pt}
\begin{tabular}{@{}lcccccccccccc@{}}
\toprule
 & \multicolumn{5}{c}{Energy score} & \multicolumn{3}{c}{Absolute error of the share} & Error & \multicolumn{2}{c}{80\% interval} & Exact \\
\cmidrule(lr){2-6}\cmidrule(lr){7-9}\cmidrule(lr){11-12}
Model & Captain & Magentic & TRAIL & Mean & [95\% interval] & Captain & Magentic & TRAIL & by role & cover (\%) & width & call (\%) \\
\midrule
""" + "\n".join(L[:2]) + "\n" + "\n".join(L[2:]) + r"""
\midrule
Two annotation teams (""" + str(t["runs"]) + r""" runs) & & & & & & & """ + f"{t['share_diff']:.3f}" + r""" & & """ + f"{t['role_error']:.3f}" + r""" & & & """ + pct(t["same_call"] / t["runs"], 0) + r""" \\
\bottomrule
\end{tabular}

\smallskip
\begin{minipage}{0.97\textwidth}\footnotesize Captain: CaptainAgent, """ + str(runs()["captain"]) + r""" runs. Magentic: Magentic-One, """ + str(runs()["magentic"]) + r""" runs. TRAIL: runs on GAIA, """ + str(runs()["trail-gai"]) + r""". All models are our implementations and get the same folds and 20 configurations. The two regressions predict the share without naming a call. The last row is the difference between two teams of annotators on the same runs.\end{minipage}
\end{table*}
""")

def table(name, caption, label, spec, head, rows, note=None, env="table", size="\\small", sep=None, place="htbp"):
    save(name, f"\\begin{{{env}}}[{place}]\n\\centering\n\\caption{{{caption}}}\\label{{{label}}}\n\\vspace{{3pt}}\n{size}\n" + (f"\\setlength{{\\tabcolsep}}{{{sep}}}\n" if sep else "") + f"\\begin{{tabular}}{{{spec}}}\n\\toprule\n{head}\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}" + (f"\n\n\\smallskip\n\\begin{{minipage}}{{0.97\\linewidth}}\\footnotesize {note}\\end{{minipage}}" if note else "") + f"\n\\end{{{env}}}\n")
def signed(x, d=3): t = f"{abs(x):.{d}f}"; return t if x >= 0 or float(t) == 0 else f"$-${t}"
def ci(c, d=3): return f"{signed(c['diff'], d)} [{signed(c['lo'], d)}, {signed(c['hi'], d)}]"
def pv(p): return "$<$0.001" if p < 0.001 else f"{p:.3f}" if p < 0.0995 else f"{p:.2f}"
LABEL = {"captain": "CaptainAgent", "magentic": "Magentic-One", "trail-gai": "TRAIL, GAIA", "swe_bench_pro": "SWE-bench Pro", "terminal_bench_2": "Terminal-Bench 2", "travelplanner": "TravelPlanner", "vitabench": "VitaBench", "webarena_verified": "WebArena Verified"}

def hidden():
    from weaver import data as D; z = load("sensitivity.json"); R = [r"Image tokens of one screenshot & " + big(D.IMG) + r" & WebSurfer, web agent \\", r"Tool descriptions & " + f"{D.TOOLS:,}" + r" & Agents with tools \\", r"Ledger instructions & " + str(D.LEDGER) + r" & Orchestrator \\", r"System prompt and other instructions & " + str(D.SMALL) + r" & All other calls \\"]
    f = lambda k, s: z["hidden"][k][s]; note = "Effect on the wasted share, mean absolute change (largest change). All four halved: " + "; ".join(f"{LABEL[s]} {f('halved', s)['mean_abs']:.3f} ({f('halved', s)['largest']:.3f})" for s in ("captain", "magentic")) + ". All four doubled: " + "; ".join(f"{LABEL[s]} {f('doubled', s)['mean_abs']:.3f} ({f('doubled', s)['largest']:.3f})" for s in ("captain", "magentic")) + ". Another token counter: " + "; ".join(k + ", " + ", ".join(f"{LABEL[s]} {v[s]['mean_abs']:.3f} ({v[s]['largest']:.3f})" for s in ("captain", "magentic")) for k, v in z["counter"].items()).replace("_", r"\_") + ". TRAIL has recorded counts and is not affected."
    table("table_hidden.tex", "Prompt parts that the logs do not show, in tokens per call, and what changing them does.", "tab:hidden", "@{}lrl@{}", r"Part & Tokens & Used for \\", R, note, size="\\footnotesize", sep="5pt", place="!ht")

def scenarios():
    """Mean wasted share in the seven cost scenarios. The published costs themselves stand in the text, with their citation."""
    from weaver import data as D; name = {"35B-A3B/A100": "Qwen3.6-35B-A3B, A100", "35B-A3B/B200": "Qwen3.6-35B-A3B, B200", "27B/B200": "Qwen3.6-27B, B200"}; m = load("measure.json")["systems"]; key = dict(zip(D.SCENARIOS, m["captain"]["scenario_means"])); R = []
    for title, cache in (("With prompt caching", True), ("Without prompt caching", False)):
        R.append(rf"\multicolumn{{4}}{{@{{}}l}}{{\emph{{{title}}}}} \\")
        for k, n in list(name.items()) + ([] if cache else [("glm", "Mistral-Small-2603, two H200")]): R.append(f"{n} & " + " & ".join(pct(m[s]["scenario_means"][key[k, cache]]) for s in ("captain", "magentic", "trail-gai")) + r" \\")
        if cache: R.append(r"\addlinespace")
    table("table_scenarios.tex", "Mean wasted share of the three main systems in the seven cost scenarios, in percent of the energy of a run. The first row is the central scenario.", "tab:scenarios", "@{}lrrr@{}", r"Cost scenario & CaptainAgent & Magentic-One & TRAIL \\", R, size="\\footnotesize", sep="5pt", place="t")

FEATURES = [("Position (4)", "index of the node divided by the number of nodes; logarithm of the nodes before; logarithm of the nodes after; whether the run has at most 10 nodes"), ("Energy (3)", "share of the energy of the run before the node, in it, and after it (central scenario)"), ("Agent (9)", "whether the agent speaks for the first time; role in eight classes (plan, step or ledger, final answer, web, file, coder, checker, other expert)"),
            ("Wording (3)", "words of error (such as error, failed, unable, not found), of doubt (such as assume, probably, approximately) and of conclusion (such as final answer, verified, therefore), each per 500 characters"), ("Code and tools (3)", "contains code; got a tool result; the tool reported an error"), ("Size (1)", "logarithm of the generated tokens"),
            ("Content (6)", "share of the words of the node that it introduced; logarithm of the reuses of its words by later nodes; its share of all reuses in the run; share of the words of the final answer that it introduced; share that it contains; share introduced earlier"),
            ("Ledger flags (4)", "a stall is flagged in one of the next two nodes; a loop is flagged there; a stall was flagged up to here; logarithm of the number of stall flags so far"), ("Text (0, 6 or 12)", "TF-IDF weights (at most 6,000 words that occur in at least three nodes, sublinear counts) reduced by truncated singular value decomposition, both fitted on the training folds")]
def features():
    table("table_features.tex", "Features of a node and relations between nodes. All features are standardized with the mean and deviation of the training folds.", "tab:features", r"@{}l>{\raggedright\arraybackslash}p{15.3cm}@{}", r"Group (number) & Content \\", [a + " & " + b + r" \\" for a, b in FEATURES] + [r"\midrule", r"Relations (6) & previous node; next node; same agent, before; same agent, after; reuses words of (weight: fraction of the reused words of the node that the other one introduced, kept from 0.15); words reused by (its reverse) \\"],
          "A word is a number, or a string of at least five letters, digits or hyphens that starts with a letter. Introduced: no earlier node contains the word. Words of the task are ignored in the relations.", env="table*", size="\\footnotesize", place="t")

def calls():
    """Call models of the systems, with the assumed prompt parts filled in from the code."""
    from weaver import data as D, longrca as G; i, t, l, m, h = (f"{v:,}" for v in (D.IMG, D.TOOLS, D.LEDGER, D.SMALL, G.LEDGER_OUT)); R = [
        ("CaptainAgent", "Every message of an expert. Record 0 is the message of the manager, even where it carries the name of an expert; only its part after ``Task and suggestions from manager'' is generated.", "System prompt of the expert (logged) and the whole chat.", "Output of the code executor."),
        ("Magentic-One", "Initial or new plan: two calls (facts, then plan). ``Updated Ledger'': one call; the lines ``Orchestrator (-> agent)'' and ``Next speaker'' copy parts of it. Final answer: one call. WebSurfer: two calls (choice of the action, then transcription of the screenshot). FileSurfer: one call (30 tokens). Assistant: one call.", f"Chat, plus instructions [{m}], ledger instructions [{l}], tool list [{t}] and screenshot [{i}] where they apply. A new plan resets the chat to the task and the plan.", "Page text and metadata returned by the browser, text of files, terminal output, copies of ledger fields."),
        ("TRAIL", "Every span of kind LLM; agent spans repeat the counts of their children and are skipped.", "Recorded token counts.", "Tool spans."),
        (r"$\tau$-bench retail", "Every message of the assistant and of the simulated user.", f"Assistant: policy, tools [{t}] and the whole exchange with tool results. User: the talk only [{m}].", "Tool results."),
        ("LongRCA, SWE-bench Pro and Terminal-Bench 2", "Every message of the lead agent, the coder and the judge.", f"Own history plus tool list [{t}]. A coder or judge starts with an empty history each time a task is handed over, and only its final report returns to the lead agent.", "Terminal output, reports copied by the system."),
        ("LongRCA, TravelPlanner", f"Plan: two calls. Instruction and ``Next speaker'' line: one ledger call, whose hidden reasons and flags add {h} output tokens (median of the Magentic-One ledgers of Who\\&When). Consecutive records of one specialist without a tool result between them: one call.", "Group chat; tool results stay in the context of the specialist until its turn ends. The writer of the final itinerary starts from a fresh prompt. A new plan or a restart of the run resets the chat.", "Tool results, also when they are repeated as a Python dictionary; run markers; empty records."),
        ("LongRCA, VitaBench", "Every message of the assistant and of the simulated user.", r"As for $\tau$-bench.", "Tool results, the first greeting (fixed text), run markers."),
        ("LongRCA, WebArena Verified", "Planner, web agent and critic: one call per turn. A turn of the web agent that starts with an action description counts the first sentence as output; a turn that starts with a reading of the page counts two calls.", f"The orchestration packet that precedes the turn, which the log shows in full, plus instructions [{m}], or tools and screenshot for the web agent. The common beginning of two packets of the same agent is cached.", "Orchestration packets (templates), terminal output, repeated final answer.")]; c = r">{\raggedright\arraybackslash}"
    table("table_calls.tex", "Call models. ``Chat'' is the conversation that all agents see. Numbers in brackets are assumed prompt parts, in tokens.", "tab:calls", rf"@{{}}{c}p{{2.35cm}}{c}p{{5.95cm}}{c}p{{5.5cm}}{c}p{{3.15cm}}@{{}}", r"System & Records that are calls & Prompt of the call & Not generated text \\", (" \\\\\n\\addlinespace\n".join(" & ".join(r) for r in R) + r" \\").split("\n"), env="table", size="\\footnotesize", place="!ht")

def space():
    from weaver import models as Z; n = {"hidden": "hidden units", "dropout": "dropout", "lr": "learning rate", "wd": "weight decay", "epochs": "epochs", "text": "text dimensions", "loss": "loss", "layers": "layers", "objective": "objective", "leaves": "leaves", "trees": "trees", "leaf": "smallest leaf", "l2": "L2 penalty", "cols": "feature fraction", "alpha": "penalty", "temper": "factor on the residuals"}
    word = {"energy": "energy score", "step": "exact call", "both": "mean of both", "softmax": "softmax over the run", "binary": "binary"}; show = lambda v: ", ".join(word.get(x, f"{x:g}" if isinstance(x, (int, float)) else str(x)) for x in v); R = []
    for m, t in (("weaver", "WEAVER, networks without relations"), ("gcn", "Graph convolution"), ("gru", "Recurrent network"), ("transformer", "Transformer (2 heads)"), ("lightgbm", "LightGBM per call"), ("quantile", "Quantile boosting"), ("ridge", "Ridge")):
        S = Z.SPACE[m]; d = "; ".join(f"{n[k]}: " + (f"{v[0]:g}, or one of {len(v) - 1} values from {min(v):g} to {max(v):,.0f} on a log scale" if k == "alpha" else show(v)) for k, v in S.items()); R.append(f"{t} & {d}" + r" \\")
    table("table_space.tex", "Search spaces. Twenty configurations per model; the first value of each list is the default. Position only uses the space of WEAVER without text.", "tab:space", r"@{}>{\raggedright\arraybackslash}p{3.3cm}>{\raggedright\arraybackslash}p{14.3cm}@{}", r"Model & Values \\", R, env="table", size="\\footnotesize", place="!ht")

LONG = ["swe_bench_pro", "terminal_bench_2", "travelplanner", "vitabench", "webarena_verified"]
def runs(): return {k: v["runs"] for n in ("measure.json", "measure_longrca.json") for k, v in load(n)["systems"].items()}
def pick(S, b, metric="crps"): return next((c for c in S if c.get("a", "weaver") == "weaver" and c["b"] == b and c.get("metric", "crps") == metric), None)
MOVES = ["Who&When to TRAIL", "CaptainAgent to Magentic-One", "Magentic-One to CaptainAgent"]
def new_systems():
    """Runs that played no part in the design, and transfer between systems, with paired differences. The baselines added later are marked."""
    F, T, A, N = {k: load(f"untouched_{k}.json") for k in ("longrca", "tau")}, load("transfer_scores.json")["who"], load("added_scores.json") or {}, runs(); cols = ["long", "tau", "t0", "t1", "t2"]
    rows = [(m, {"long": F["longrca"]["summary"][m]["mean"]["crps"], "tau": F["tau"]["summary"][m]["mean"]["crps"]} | {f"t{i}": T[k]["score"][m] for i, k in enumerate(MOVES)}) for m in ("constant", "position", "lightgbm", "flat", "weaver")]
    more = [(m, {"long": A[m]["LongRCA Bench"]["score"], "tau": A[m]["tau-bench"]["score"]} | {f"t{i}": A[m][k]["score"] for i, k in enumerate(MOVES)}) for m in ("gru", "transformer", "gcn") if m in A]; rows = rows[:4] + more + rows[4:]
    for _, r in rows: r["mean"] = float(np.mean([r[c] for c in cols]))
    cols.append("mean"); C = ranked(rows, cols); L = [" & ".join([NAME[m] + (r"$^{\dagger}$" if m in A else "")] + [C[m][c] for c in cols]) + r" \\" for m, _ in rows]; D = []
    for b in ("constant", "position", "lightgbm", "flat"):
        c = [pick(F["longrca"]["comparisons"], b), pick(F["tau"]["comparisons"], b)] + [T[k]["comparisons"][b] for k in MOVES]; D += [("" if b == "lightgbm" else NAME[b][0].lower()) + (NAME[b] if b == "lightgbm" else NAME[b][1:]) + " & " + " & ".join(signed(x["diff"]) for x in c) + r" & \\[-1pt]", " & " + " & ".join(f"[{signed(x['lo'])}, {signed(x['hi'])}]" for x in c) + r" & \\[1.5pt]"]
    table("table_new.tex", r"Energy score on new systems (lower is better), and paired differences of WEAVER with 95\% intervals (negative: WEAVER is better). Frozen: trained on Who\&When, applied to all runs of a new corpus. Transfer: trained on one side, tested on the other, without shared tasks. Best in bold, second best in italic.", "tab:new", "@{}lcccccc@{}",
          r" & \multicolumn{2}{c}{Frozen} & \multicolumn{3}{c}{Transfer} & \\"+"\n"+r"\cmidrule(lr){2-3}\cmidrule(lr){4-6}"+"\n"+r" & LongRCA & $\tau$-bench & Who\&When & CaptainAgent & Magentic-One & Mean \\"+"\n"+r"Model & Bench & retail & to TRAIL & to Magentic-One & to CaptainAgent & of five \\",
          L + [r"\midrule", r"\multicolumn{7}{@{}l}{\emph{WEAVER minus}} \\"] + D, rf"Runs tested: LongRCA Bench {sum(N[s] for s in LONG):,}, $\tau$-bench {N['tau']}, TRAIL {N['trail-gai']}, Magentic-One {N['magentic']}, CaptainAgent {N['captain']}. LongRCA score: mean over the five sources. Constant: the shares of the training runs." + (r" $^{\dagger}$Added after the other scores were known; configurations chosen in the same way, on the training systems only." if more else ""), env="table*", size="\\footnotesize", sep="5pt", place="t")

def cost_table():
    r = load("cost.json"); L = []
    for m in ("position", "lightgbm", "flat", "weaver"):
        t, p = r[m]["train"], r[m]["predict"]; b = p["by"]; L.append(f"{NAME[m]} & {t['parameters'] or 'n/a'} & {t['total_seconds']:.1f} & {b['captain']['total_ms']:.1f} & {b['magentic']['total_ms']:.1f} & {b['magentic']['slowest_ms']:.0f} & {p['size_kb']:,.0f}" + r" \\")
    save("table_cost.tex", r"""\begin{table}[t]
\centering
\caption{Cost of the estimate on two processor cores. Training: ten seeds on the 184 runs of Who\&When, text projection included. Time per run: from the parsed calls to the interval, median, and slowest run of Magentic-One.}\label{tab:cost}
\vspace{3pt}
\footnotesize
\setlength{\tabcolsep}{3.2pt}
\begin{tabular}{@{}lrrrrrr@{}}
\toprule
 & Para- & Train- & \multicolumn{3}{c}{Time per run (ms)} & Weights \\
\cmidrule(lr){4-6}
Model & meters & ing (s) & Capt. & Mag. & slowest & (kB) \\
\midrule
""" + "\n".join(L) + r"""
\bottomrule
\end{tabular}
\end{table}
""")

def full_main():
    """Every model and rule, with the metrics that the article leaves out."""
    Q = load("main_salt0.json")["summary"]; sy = ["captain", "magentic", "trail-gai"]; names = [m for m in ["constant", "first", "second", "middle", "last"] + ORDER[1:] if m in Q]; R = []
    for m in names:
        o = Q[m]; f = lambda k, d=3: " & ".join(f"{o[s][k]:.{d}f}" for s in sy); g = lambda k: " & ".join("n/a" if not np.isfinite(o[s][k]) else pct(o[s][k], 0) for s in sy); R.append(f"{NAME[m]} & {f('crps')} & {f('role')} & {g('inside')} & {g('cinside')} & " + " & ".join(signed(100 * o[s]["bias"], 0) for s in sy) + f" & {g('exact')}" + r" \\")
    table("table_full.tex", "All models and rules on the three main systems. Coverage of the raw and of the calibrated 80\\% interval, relative bias of the estimated energy after the error summed over all runs, and accuracy on the exact node, in percent.", "tab:full", "@{}l*{18}{r}@{}", r" & \multicolumn{3}{c}{Energy score} & \multicolumn{3}{c}{Error by role} & \multicolumn{3}{c}{Raw cover} & \multicolumn{3}{c}{Calibrated cover} & \multicolumn{3}{c}{Bias of the total} & \multicolumn{3}{c}{Exact node} \\"+"\n"+"".join(rf"\cmidrule(lr){{{2+3*k}-{4+3*k}}}" for k in range(6))+"\n"+"Model" + r" & Cap & Mag & Tra" * 6 + r" \\", R, "Cap: CaptainAgent. Mag: Magentic-One. Tra: TRAIL on GAIA. n/a: the model does not name a node.", env="table", size="\\scriptsize", sep="3.1pt", place="!ht")

def tests():
    """All paired comparisons of WEAVER, energy score and absolute error side by side. Families A, B and C as in the plan. The baselines added later are marked."""
    r, u, I, X, A = load("main_salt0.json"), {k: load(f"untouched_{k}.json")["comparisons"] for k in ("longrca", "tau")}, load("inside_longrca.json"), load("transfer_scores.json"), load("added_scores.json") or {}; from weaver import evaluate as E; R = []
    fam = [pick(u[k], b) for k in ("longrca", "tau") for b in ("position", "lightgbm")]; E.family(fam); cell = lambda x: f"{ci(x)} & {pv(x['p'])} & {pv(x['p_holm']) if 'p_holm' in x else 'n/a'}" if x else "n/a & &"
    late = lambda key: [dict(b=m, late=True, diff=-c["diff"], lo=-c["hi"], hi=-c["lo"], p=c["p"]) for m in A for c in [A[m][key]["comparisons"]["weaver"]]]                                       # saved as the added model minus WEAVER
    def block(title, S, names): R.extend([r"\addlinespace"] * bool(R) + [rf"\multicolumn{{7}}{{@{{}}l}}{{\emph{{{title}}}}} \\"] + [f"{NAME[b]}{r'$^{{\dagger}}$' if pick(S, b).get('late') else ''} & {cell(pick(S, b))} & {cell(pick(S, b, 'mae') if not pick(S, b).get('late') else None)}" + r" \\" for b in names if pick(S, b)])
    S = r["primary"] + r["exploratory"]; assert all(x["a"] == "weaver" for x in S) and len(S) == 2 * len({x["b"] for x in S}); block("Three main systems, nested cross-validation", S, ["constant", "last"] + ORDER[1:-1]); few = ["constant", "position", "lightgbm", "flat_nocontent", "flat", "gru", "transformer", "gcn"]
    block("LongRCA Bench, frozen models", u["longrca"] + late("LongRCA Bench"), few); block(r"$\tau$-bench retail, frozen models", u["tau"] + late("tau-bench"), few)
    for k in MOVES: block("Transfer, " + k.replace("&", r"\&"), [dict(c, b=b) for b, c in X["who"][k]["comparisons"].items()] + late(k), few)
    block("LongRCA Bench, trained on four sources and tested on the fifth", [dict(c, b=b) for b, c in X["longrca"]["comparisons"].items()], few); block("LongRCA Bench, cross-validation inside the corpus", I["comparisons"], few)
    table("table_tests.tex", "Paired differences between WEAVER and the other models (negative: WEAVER is better), with 95\\% intervals from a bootstrap over tasks, $p$-values from sign flips over tasks, and Holm's correction inside each family of tests.", "tab:tests", "@{}lrrrrrr@{}", r" & \multicolumn{3}{c}{Energy score} & \multicolumn{3}{c}{Absolute error of the share} \\"+"\n"+r"\cmidrule(lr){2-4}\cmidrule(l){5-7}"+"\n"+r"WEAVER minus & Difference [95\% interval] & $p$ & Holm & Difference [95\% interval] & $p$ & Holm \\", R,
          "Primary family: position only and LightGBM on the energy score of the main systems. Second family: the same two on the energy score of LongRCA Bench and of $\\tau$-bench, frozen models. Third family: all other tests on the main systems. n/a in the column of Holm: outside the families, not corrected. Other n/a: not computed. $^{\\dagger}$Added after the other scores were known.", env="table", size="\\scriptsize", sep="9pt", place="!ht")

def long_table():
    """LongRCA Bench by source: frozen models, baselines added later, training on the other sources, and cross-validation inside the corpus."""
    U, X, I = load("untouched_longrca.json")["summary"], load("transfer_scores.json")["longrca"]["score"], load("inside_longrca.json"); A = load("added_scores.json") or {}; R = []
    def block(title, S, names, late=()):
        rows = [(m, {s: S[m][s]["crps"] for s in LONG} | {"mean": S[m]["mean"]["crps"], "mae": S[m]["mean"]["mae"]}) for m in names if m in S]; k = [m for m, _ in rows].index("weaver"); more = [(m, A[m]["LongRCA Bench"]["by"] | {"mean": A[m]["LongRCA Bench"]["score"], "mae": A[m]["LongRCA Bench"]["mae"]}) for m in late if m in A]; rows = rows[:k] + more + rows[k:]
        C = ranked(rows, LONG + ["mean", "mae"]); R.extend([r"\addlinespace"] * bool(R) + [rf"\multicolumn{{10}}{{@{{}}l}}{{\emph{{{title}}}}} \\"])
        for m, _ in rows: o = S[m]["mean"] if m in S and "inside" in S[m]["mean"] else None; R.append(" & ".join([NAME[m] + (r"$^{\dagger}$" if m in late else "")] + [C[m][k] for k in LONG + ["mean", "mae"]] + ([pct(o["inside"], 0), pct(o["cinside"], 0) if np.isfinite(o["cinside"]) else "n/a"] if o else ["n/a", "n/a"])) + r" \\")
    names = ["constant", "uniform", "position", "lightgbm", "flat_nocontent", "flat", "gru", "transformer", "gcn", "weaver"]; block("Frozen models trained on Who\\&When, applied once", U, names, ("gru", "transformer", "gcn"))
    block("Trained on the four other sources", {m: {s: {"crps": v[s]} for s in LONG} | {"mean": {"crps": v["mean"], "mae": float("nan")}} for m, v in X.items()}, names); block("Cross-validation inside LongRCA Bench", I["summary"], names)
    table("table_long.tex", "LongRCA Bench by source: energy score, its mean over the five sources, absolute error of the median share, and coverage of the raw and of the calibrated 80\\% interval. The calibrated levels come from Who\\&When. Best value in bold, second best in italic.", "tab:long", "@{}lrrrrrrrrr@{}", r" & \multicolumn{6}{c}{Energy score} & Absolute & \multicolumn{2}{c}{Coverage (\%)} \\"+"\n"+r"\cmidrule(lr){2-7}\cmidrule(l){9-10}"+"\n"+r"Model & SWE-bench & Terminal & Planner & Vita & WebArena & Mean & error & raw & calibrated \\", R, "SWE-bench: SWE-bench Pro. Terminal: Terminal-Bench 2. Planner: TravelPlanner. Vita: VitaBench. WebArena: WebArena Verified. n/a: not computed." + (r" $^{\dagger}$Added after the other scores were known; not trained inside LongRCA Bench, where one fold of the graph convolution took half an hour." if A else ""), env="table*", size="\\footnotesize", sep="6pt", place="t")

VAR = [("no relations", "No relations"), ("no previous call", "No relation: previous node"), ("no next call", "No relation: next node"), ("no same agent, before", "No relation: same agent, before"), ("no same agent, after", "No relation: same agent, after"), ("no reuses words of", "No relation: reuses words of"), ("no words reused by", "No relation: words reused by"), ("no order", "No order relations"), ("no same agent", "No agent relations"), ("no content edges", "No content relations"),
       ("no content features", "No content features"), ("no content at all", "No content features or relations"), ("no energy features", "No energy features"), ("no ledger flags", "No ledger flags"), ("no text", "No text"), ("12 text dimensions", "12 text dimensions"), ("loss: exact call", "Loss: exact call"), ("loss: energy score", "Loss: energy score"), ("loss: both", "Loss: mean of both"), ("4 hidden units", "4 hidden units"), ("64 hidden units", "64 hidden units"), ("random labels", "Random training labels")]
def ablation():
    A = load("ablation_scores.json")
    if not A or "main" not in A: return
    M_, L_ = A["main"]["variants"], A.get("longrca", {}).get("variants", {}); R = [f"WEAVER, complete & {M_['full']['score']:.4f} & & & {L_['full']['score']:.4f} & &" + r" \\" if L_ else f"WEAVER, complete & {M_['full']['score']:.4f} & & & & &" + r" \\"]
    def cells(V, k):
        if k not in V: return "n/a & &"
        c = V[k]["change"]; return f"{V[k]['score']:.4f} & {signed(c['diff'], 4)} [{signed(c['lo'], 4)}, {signed(c['hi'], 4)}] & {pv(c['p_holm']) if 'p_holm' in c else pv(c['p'])}"
    for k, t in VAR:
        if k in M_: R.append(f"{t} & {cells(M_, k)} & {cells(L_, k)}" + r" \\")
    table("table_ablation.tex", "Ablation. Energy score of WEAVER retrained with one part removed or changed, and its change against the complete model with a 95\\% interval (positive: the change hurts). $p$-values with Holm's correction over the variants; random labels are a control and stand outside.", "tab:ablation", "@{}lrrrrrr@{}", r" & \multicolumn{3}{c}{Three main systems} & \multicolumn{3}{c}{LongRCA Bench} \\"+"\n"+r"\cmidrule(lr){2-4}\cmidrule(l){5-7}"+"\n"+r"Variant & Score & Change & $p$ & Score & Change & $p$ \\", R, "Ten seeds on the main systems, three on LongRCA Bench. The configuration is the one chosen for the complete model in each fold. n/a: not tested there.", env="table", size="\\footnotesize", sep="5pt", place="!ht")
    W = A["main"]["weights"] | A.get("longrca", {}).get("weights", {}); n = {"main": "Who\\&When", "trail": "TRAIL", "longrca": "LongRCA Bench"}; from weaver.features import RELATIONS; R = []
    for i, r in enumerate(RELATIONS): R.append(f"{r.replace('call', 'node')} & " + " & ".join(f"{signed(w['mean'][i], 2)} & {w['sd_seeds'][i]:.2f} & {w['sd_folds'][i]:.2f} & {pct(w['positive'][i], 0)} & {w['push'][i]:.3f}" for w in W.values()) + r" \\")
    table("table_weights.tex", "The six relation weights of WEAVER: mean, standard deviation over seeds and over folds, percentage of networks with a positive weight, and mean absolute contribution to the score of a node.", "tab:weights", "@{}l" + "rrrrr" * len(W) + "@{}", " & " + " & ".join(rf"\multicolumn{{5}}{{c}}{{{n[k]} ({w['networks']} networks)}}" for k, w in W.items()) + r" \\"+"\n"+"".join(rf"\cmidrule(lr){{{2+5*k}-{6+5*k}}}" for k in range(len(W)))+"\n"+"Relation" + r" & mean & seeds & folds & \% $>0$ & push" * len(W) + r" \\", R, "The sign of the symptom evidence is fixed so that it is larger after the marked node than before it; the weights can then be compared across networks.", env="table*", size="\\footnotesize", sep="3.6pt", place="t")

def sensitivity():
    """The main comparison again: other cost scenarios, the erroneous node counted, other assignments of tasks to folds."""
    z, Y = load("sensitivity.json"), load("salts.json"); name = {"35B-A3B/A100": "Qwen3.6-35B-A3B, A100", "35B-A3B/B200": "Qwen3.6-35B-A3B, B200", "27B/B200": "Qwen3.6-27B, B200", "glm": "Mistral-Small-2603, two H200"}; M = ("constant", "position", "lightgbm", "flat", "weaver"); B = ("position", "lightgbm", "flat")
    def label(k): a, b = k.rsplit("/", 1); return name[a] + ("" if a == "glm" else ", caching" if b == "cache" else ", no caching")
    line = lambda t, v, c: f"{t} & " + " & ".join(f"{v[m]:.3f}" for m in M) + " & " + " & ".join(ci(c[b]) for b in B) + r" \\"; head = lambda t: rf"\multicolumn{{9}}{{@{{}}l}}{{\emph{{{t}}}}} \\"
    report = lambda t, v: line(t, {m: v["score"][m]["mean"] for m in M}, {b: v["weaver_" + b] for b in B})
    R = [head("Cost scenario, same predictions")] + [report(label(k), v) for k, v in z["scenarios"].items()] + [r"\addlinespace", head("Central scenario, erroneous node counted as well"), report("Qwen3.6-35B-A3B, A100, caching", z["counted"]), r"\addlinespace", head("Assignment of tasks to folds, whole nested procedure repeated")]
    R += [line(f"Assignment {int(k) + 1}" + (" (this article)" if k == "0" else ""), {m: v["score"][m]["mean"] for m in M}, v["comparisons"]) for k, v in Y["salts"].items()] + [line("Mean per run", Y["mean"], Y["pooled"]), "Standard deviation & " + " & ".join(f"{Y['sd'][m]:.3f}" for m in M) + r" & & & \\"]
    table("table_sensitivity.tex", "Sensitivity of the main comparison: energy score, mean over the three main systems, and paired differences of WEAVER with 95\\% intervals (negative: WEAVER is better). The first row and the first assignment repeat the main result.", "tab:sensitivity", "@{}lcccccrrr@{}", r" & Con- & Posi- & Light- & No re- & & \multicolumn{3}{c}{WEAVER minus} \\"+"\n"+r"\cmidrule(l){7-9}"+"\n"+r"Case & stant & tion & GBM & lations & WEAVER & position only & LightGBM & no relations \\", R, env="table*", size="\\footnotesize", sep="2.7pt", place="t")

def rules():
    """The two shallow trees as rules. Conditions on the same feature are joined into one."""
    t = load("tree.json"); word = {"stalls": "log stall flags so far", "size": "log generated tokens", "reused": "log reuses of its words", "share": "share of the energy", "answer_before": "answer words introduced earlier", "place": "relative place", "log_i": "log nodes before"}; R = []
    def rule(path):
        out = []
        for f in dict.fromkeys(a for a, _, _ in path):
            lo, hi = [x for a, o, x in path if a == f and o != "<="], [x for a, o, x in path if a == f and o == "<="]
            if f == "new_agent": assert len(lo + hi) == 1; out.append("agent speaks for the first time" if lo else "agent has spoken before"); continue
            out.append((f"{max(lo):.2f} $<$ {word[f]} $\\le$ {min(hi):.2f}" if lo and hi else f"{word[f]} $>$ {max(lo):.2f}" if lo else f"{word[f]} $\\le$ {min(hi):.2f}"))
        return "; ".join(out)
    for k, title in (("main", "Who\\&When"), ("trail", "TRAIL")):
        v = t[k]; R += [r"\addlinespace"] * bool(R) + [rf"\multicolumn{{4}}{{@{{}}l}}{{\emph{{{title}: $R^2$ on held-out tasks {v['fidelity']:.2f}, rank correlation {v['rank']:.2f}}}}} \\"] + [f"{rule(r['path'])} & {r['calls']:,} & {signed(r['score'], 2)} & {r['lift']:.2f}" + r" \\" for r in v["rules"]]
    table("table_rules.tex", "Shallow trees fitted to the scores of WEAVER (log-probability relative to an even split). Lift: share of marked nodes in a leaf, relative to chance.", "tab:rules", r"@{}lrrr@{}", r"Rule & Nodes & Score & Lift \\", R, env="table*", size="\\footnotesize", sep="9pt", place="t")

if __name__ == "__main__":
    sys.path.insert(0, ROOT)
    for f in (features, corpus, scenarios, main_table, new_systems, long_table, ablation, rules, sensitivity, cost_table, calls, hidden, space, full_main, tests): f()
    print(sorted(f for f in os.listdir(OUT) if f.startswith("table_")))
