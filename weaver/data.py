"""Annotated failures as sequences of LLM calls with token counts.
Usage: python -m weaver.data <folder with the four clones>"""
import glob, hashlib, json, os, re, sys
from datetime import datetime
import numpy as np

try:                                   # exact GPT-4o tokens if the vocabulary is on disk, else an estimate
    import tiktoken
    ENC = tiktoken.get_encoding("o200k_base")
    def tok(s): return len(ENC.encode(s, disallowed_special=()))
except Exception:
    def tok(s): return len(re.findall(r"\w{1,6}|[^\w\s]", s))

IMG, TOOLS, LEDGER, SMALL = 1105, 1500, 700, 300      # prompt parts that the logs do not show (assumptions)
NOISE = re.compile(r"^(?:/workspace/scenario\.py.*|\s+response = await .*|SCENARIO\.PY.*|RUN\.SH.*)$", re.M)

def norm(s): return re.sub(r"[^a-z0-9]+", " ", str(s).lower()).strip()
def fold(question, k=5): return int(hashlib.sha256(norm(question)[:160].encode()).hexdigest(), 16) % k

def finish(run, calls, step, step2=None):
    """The decisive call is the last LLM call logged at or before the annotated record."""
    def call_of(s): return max([k for k, c in enumerate(calls) if c["rec"] <= s] or [0])
    seen = {}
    for c in calls:                    # prompt tokens already read by the same agent count as cached
        last = seen.get(c["agent"], 0)
        c["cached"] = min(last, c["prompt"]); c["fresh"] = c["prompt"] - c["cached"]
        seen[c["agent"]] = c["prompt"] + c["out"]
    run.update(calls=calls, err=call_of(step), err2=None if step2 is None else call_of(step2))
    return run

def magentic(history):
    """Magentic-One. Several log lines come from one LLM call, and tool output is not generated text."""
    calls, ctx, base = [], 0, 0
    def add(i, agent, text, out, prompt, n=1): calls.append(dict(rec=i, agent=agent, text=text, out=out, prompt=prompt, n=n))
    for i, h in enumerate(history):
        role, x = h["role"], NOISE.sub("", h["content"]).strip()
        if role == "human": base = ctx = tok(x)
        elif role == "Orchestrator (thought)":
            if x.startswith(("Initial plan", "New plan")):           # facts, then plan: two calls; a new plan resets the chat
                out = tok(x.split("fact sheet to consider:")[-1])
                add(i, "Orchestrator", x, out, 2 * (ctx + SMALL) + out // 2, 2); ctx = base + tok(x)
            elif x.startswith("Updated Ledger"): add(i, "Orchestrator", x, tok(x), ctx + LEDGER)
        elif role.startswith("Orchestrator (->"): ctx += tok(x)      # text copied from the ledger, no call
        elif role == "Orchestrator (termination condition)":
            if "FINAL ANSWER" in x: add(i, "Orchestrator", x, tok(x.split("FINAL ANSWER")[-1]), ctx + SMALL)
        elif role == "WebSurfer":                                    # tool choice, then transcription of the screenshot
            head, _, ocr = x.partition("Automatic OCR")
            add(i, role, x, tok(head[:300].split("\n")[0]) + tok(ocr), ctx + TOOLS + 2 * IMG, 2); ctx += tok(x)
        elif role == "FileSurfer": add(i, role, x, 30, ctx + TOOLS); ctx += tok(x)
        elif role == "Assistant": add(i, role, x, tok(x), ctx + SMALL); ctx += tok(x)
        else:                                                        # ComputerTerminal is a tool
            if calls and role == "ComputerTerminal": calls[-1]["obs"] = x
            ctx += tok(x)
    return calls

def captain(history, prompts):
    """CaptainAgent group chat: every expert reads its system prompt and the whole chat."""
    calls, ctx = [], 0
    for i, h in enumerate(history):
        who, x = h.get("name") or h.get("role"), h["content"]
        if who == "Computer_terminal":
            if calls: calls[-1]["obs"] = x
            ctx += tok(x); continue
        if i == 0:                                                   # kickoff message written by the manager
            made = tok(x.split("# Task and suggestions from manager")[-1]); calls.append(dict(rec=0, agent="Captain", text=x, out=made, prompt=tok(x) - made + SMALL, n=1))
        else: calls.append(dict(rec=i, agent=who, text=x, out=tok(x), prompt=ctx + tok(prompts.get(who, "")), n=1))
        ctx += tok(x)
    return calls

def who_when(root):
    rx = {}
    for g in json.load(open(f"{root}/AgentRx/data/ground_truth/magentic_one_ground_truth.json")):
        s = [f["step_number"] for f in g["failures"] if str(f["failure_id"]) == str(g["root_cause"]["failure_id"])]
        rx[g["trajectory_id"]] = s[0] - 1                            # AgentRx counts records from 1
    for f in sorted(glob.glob(f"{root}/Agents_Failure_Attribution/Who&When/*/*.json")):
        j = json.load(open(f)); hand = "Hand" in f
        calls = magentic(j["history"]) if hand else captain(j["history"], j.get("system_prompt") or {})
        run = dict(source="magentic" if hand else "captain", id=j["question_ID"], question=j["question"], agent=j["mistake_agent"])
        yield finish(run, calls, int(j["mistake_step"]), rx.get(j["question_ID"]) if hand else None)

def tau(root):
    """An assistant and a simulated user, both LLMs. Kept for the final check: do not look at these labels earlier."""
    b = f"{root}/AgentRx/data"; G = {g["trajectory_id"]: g for g in json.load(open(f"{b}/ground_truth/tau_ground_truth.json"))}
    for t in json.load(open(f"{b}/tau_retail/tau_dataset_failed.json")):
        g, calls, full, talk = G[t["task_id"]], [], 0, 0             # the user sees the talk, the assistant also sees policy and tools
        for m in t["traj"]:
            x = str(m.get("content") or "") + " ".join(f"{c['function']['name']} {c['function']['arguments']}" for c in m.get("tool_calls") or [])
            if m["role"] in ("assistant", "user"):
                calls.append(dict(rec=m["index"], agent=m["role"], text=x, out=tok(x), prompt=(full + TOOLS if m["role"] == "assistant" else talk + SMALL), n=1)); talk += tok(x)
            elif m["role"] == "tool" and calls: calls[-1]["obs"] = x
            full += tok(x)
        step = [f["step_number"] for f in g["failures"] if str(f["failure_id"]) == str(g["root_cause"]["failure_id"])][0]
        yield finish(dict(source="tau", id=str(t["task_id"]), question=t["info"]["task"]["instruction"], agent=None), calls, step)

def trail(root):
    """Recorded token counts. The error call is the first one with a HIGH impact error."""
    def when(s): return datetime.fromisoformat(s["timestamp"].replace("Z", "+00:00"))
    def flat(spans, agent="main"):       # the agent is the nearest enclosing AGENT span
        for s in spans:
            inner = s["span_id"] if s["span_attributes"].get("openinference.span.kind") == "AGENT" else agent
            yield s, agent; yield from flat(s.get("child_spans") or [], inner)
    def question(s):
        text = str(s["span_attributes"].get("input.value", "")).replace("\\n", "\n")
        return re.split(r"\n+(?:```|To solve the task above)", re.split(r"Here is the task:\n(?:```\n)?|<issue>\n", text)[-1])[0]
    b = f"{root}/trail-benchmark/benchmarking"
    for d, a in (("GAIA", "processed_annotations_gaia"), ("SWE Bench", "processed_annotations_swe_bench")):
        for f in sorted(glob.glob(f"{b}/data/{d}/*.json")):
            spans = list(flat(json.load(open(f))["spans"])); at = {s["span_id"]: when(s) for s, _ in spans}
            llm = sorted(((when(s), s, p) for s, p in spans if s["span_attributes"].get("openinference.span.kind") == "LLM"), key=lambda t: t[0])
            calls = [dict(rec=k, agent=p, text=str(s["span_attributes"].get("output.value", "")), out=int(s["span_attributes"].get("llm.token_count.completion") or 0),
                          prompt=int(s["span_attributes"].get("llm.token_count.prompt") or 0), n=1) for k, (_, s, p) in enumerate(llm)]
            errors = json.loads(re.sub(r",(\s*[\]}])", r"\1", open(f"{b}/{a}/{os.path.basename(f)}").read()))["errors"]
            hit = [sum(t <= at[e["location"]] for t, *_ in llm) - 1 for e in errors if str(e["impact"]).upper() == "HIGH" and e["location"] in at]
            if calls and hit: yield finish(dict(source="trail-" + d[:3].lower(), id=os.path.basename(f)[:-5], question=question(llm[0][1]), agent=None), calls, max(min(hit), 0))

# mJ per fresh prompt token, cached prompt token and generated token: Table 2 of arXiv 2605.27787
COEF = {"35B-A3B/A100": (30.50, 1.36, 967), "35B-A3B/B200": (6.43, 0.54, 660), "27B/B200": (33.97, 2.04, 3512)}

def energy(run, coef="35B-A3B/A100", cache=True):
    """Joules per call. "glm" is the model of Table 2 of arXiv 2610.39621: Wh, no cache, a fixed cost per call."""
    f, c, o, n = (np.array([x[k] for x in run["calls"]], float) for k in ("fresh", "cached", "out", "n"))
    if coef == "glm":
        i, o = (f + c) / n, o / n
        return 3600 * n * (7.66e-2 + 3.47e-6 * i + 9.97e-11 * i ** 2 + 5.67e-4 * o + 8.59e-9 * i * o)
    a, b, g = COEF[coef]
    return (a * f + (b if cache else a) * c + g * o) / 1000

def wasted(run, e, err="err"): return e[run[err] + 1:].sum() / e.sum()

def bounds(run, err="err", ordered=False):
    """Whatever the non-negative costs per call and per token, the wasted share lies between these two values.
    ordered: a cached token costs no more than a fresh one, and a fresh one no more than a generated one. The cost is then a
    non-negative sum over calls, generated tokens, fresh and generated tokens, and all tokens."""
    k, shares = run[err] + 1, []; n, f, c, o = (np.array([x[name] for x in run["calls"]], float) for name in ("n", "fresh", "cached", "out"))
    for v in (n, o, o + f, o + f + c) if ordered else (n, f, c, o):
        if v.sum(): shares.append(v[k:].sum() / v.sum())
    return min(shares), max(shares)

def load(root): return list(who_when(root)) + list(trail(root)) + list(tau(root))

SCENARIOS = [(c, k) for c in COEF for k in (True, False)] + [("glm", False)]

if __name__ == "__main__":
    runs = load(sys.argv[1])
    print("source     runs calls questions | wasted share: mean, median, energy-weighted | range over 7 cost scenarios | worst-case bounds")
    for s in ("captain", "magentic", "trail-gai", "trail-swe"):
        R = [r for r in runs if r["source"] == s]
        w, b = np.array([wasted(r, energy(r)) for r in R]), np.array([bounds(r) for r in R]).mean(0)
        J = np.array([energy(r).sum() for r in R]); m = np.array([[wasted(r, energy(r, *c)) for c in SCENARIOS] for r in R])
        print(f"{s:10s} {len(R):4d} {sum(len(r['calls']) for r in R):5d} {len({norm(r['question'])[:160] for r in R}):9d} | {w.mean():.3f} {np.median(w):.3f} {(w * J).sum() / J.sum():.3f} | {(m.max(1) - m.min(1)).mean():.3f} | {b[0]:.3f} {b[1]:.3f}")
    T = [r for r in runs if r["source"] == "tau"]; print(f"tau        {len(T):4d} {sum(len(r['calls']) for r in T):5d} (labels kept for the final check)")
    D = [r for r in runs if r["err2"] is not None]; a, b = (np.array([wasted(r, energy(r), k) for r in D]) for k in ("err", "err2"))
    print(f"two annotation teams: {len(D)} runs, same call {sum(r['err'] == r['err2'] for r in D)}, wasted share: mean absolute difference {abs(a - b).mean():.3f}, correlation {np.corrcoef(a, b)[0, 1]:.3f}")
