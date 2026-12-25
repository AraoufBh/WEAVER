"""Call models of the five sources of LongRCA Bench, written after reading ten runs of each without their labels.

Rules shared by all sources: a record is a call only if a language model wrote it; prompt templates, markers and tool results are not calls;
consecutive records of one agent without a tool result in between belong to one call."""
import glob, json, os, pickle, re
import numpy as np
from . import corpus as C, data as D, features as F
from .data import IMG, LEDGER, SMALL, TOOLS, tok
LEDGER_OUT = 222      # median hidden part of a ledger call in the Magentic-One logs of Who&When: reasons and flags that TravelPlanner logs leave out
SOURCES = ("swe_bench_pro", "terminal_bench_2", "travelplanner", "vitabench", "webarena_verified"); MARK = ("Orchestration (", "Run finished")
ECHO = re.compile(r"\[?\{'")                         # Python form of a tool result, repeated as the last message of a turn: not generated
PLAN, STEP, FINAL, WEB, CODER, CHECK, EXPERT = 0, 1, 2, 3, 5, 6, 7                          # roles of features.role

def call(i, agent, text, out, prompt, cached, kind, n=1): return dict(rec=i, agent=agent, text=text, out=out, prompt=prompt, cached=min(cached, prompt), kind=kind, n=n)

def coding(H):
    """SWE-bench Pro and Terminal-Bench 2: a lead agent works alone or hands a task to a coder or a judge, each in a fresh context."""
    calls, root, sub, name, last, used = [], 0, 0, None, {}, set()
    for i, h in enumerate(H):
        who, x = h["name"], h["content"].strip(); t = tok(x)
        if who == "human": root += t
        elif who == "Computer_terminal":
            if x.startswith("Delegated agent finished"): root += t; name = None
            elif name: sub += t
            else: root += t
            if calls: calls[-1]["obs"] = (calls[-1].get("obs", "") + "\n" + x).strip()
        else:
            a, _, to = who.partition(" (-> "); lead = a == "DiagnostAgent"; k = "lead" if lead else "sub"; p = (root if lead else sub) + TOOLS
            calls.append(call(i, a, x, t, p, last.get(k, TOOLS if a in used else 0), PLAN if to else EXPERT if lead else CODER if a == "ActionAgent" else CHECK)); last[k] = p + t; used.add(a)
            if lead: root += t
            else: sub += t
            if to: name, sub = to.rstrip(")"), t; last.pop("sub", None)
    return calls

def travel(H):
    """TravelPlanner: a Magentic-One style orchestrator (plan: two calls; ledger: one call logged as instruction and next speaker) and tool-using specialists."""
    calls, chat, own, last, used, task, i = [], 0, {}, {}, set(), tok(H[0]["content"]), 1
    def add(k, agent, x, out, p, kind, n=1): calls.append(call(k, agent, x, out, p, last.get(agent, SMALL if agent in used else 0), kind, n)); last[agent] = p / n + out; used.add(agent)
    chat, ended, writer = task, 0, 0
    while i < len(H):
        who, x = H[i]["name"], H[i]["content"].strip()
        if x.startswith(MARK) or not x: i += 1; continue
        if x.startswith("Build the final itinerary"): writer = tok(x) + SMALL; i += 1; continue             # the writer starts from a fresh prompt
        if ECHO.match(x) and who != "Computer_terminal": chat += tok(x); ended = 0; i += 1; continue
        if x.startswith("Plan this TravelPlanner"): chat, own, last, ended = tok(x), {}, {}, 0; i += 1; continue      # the run starts again
        if who == "Computer_terminal":
            t = tok(x); a = calls[-1]["agent"] if calls else None
            if calls: calls[-1]["obs"] = (calls[-1].get("obs", "") + "\n" + x).strip()
            own[a] = own.get(a, 0) + t; ended += t; i += 1; continue
        if who == "Task_Planner":
            if ended: chat += ended; ended = 0                                                    # the last tool results of a turn go to the group
            if x.startswith("We are working to address"):
                out = tok(x.split("fact sheet to consider:")[-1]); again = any(c["kind"] == PLAN for c in calls); add(i, who, ("New plan: " if again else "Initial plan: ") + x, out, 2 * (chat + SMALL) + out // 2, PLAN, 2)
                chat, own, last = tok(x), {}, {}; i += 1; continue
            j = i
            while j < len(H) and H[j]["name"] == who and H[j]["content"].strip() and not H[j]["content"].strip().startswith(MARK + ("Next speaker", "We are working to address")): j += 1
            spoke = j < len(H) and H[j]["content"].strip().startswith("Next speaker"); text = "\n".join(H[k]["content"].strip() for k in range(i, j + spoke)); t = tok(text)
            add(i, who, text, t + (LEDGER_OUT if spoke else 0), chat + (LEDGER if spoke else SMALL), STEP if spoke else FINAL); chat += t; i = max(j + spoke, i + 1); continue
        j = i
        while j < len(H) and H[j]["name"] == who and H[j]["content"].strip() and not H[j]["content"].strip().startswith(MARK) and not ECHO.match(H[j]["content"].strip()): j += 1
        text = "\n".join(H[k]["content"].strip() for k in range(i, j)); t = tok(text)
        if writer: last.pop(who, None); used.discard(who)
        add(i, who, text, t, writer or chat + own.get(who, 0) + TOOLS, CHECK if who.startswith("verifier") else EXPERT); ended = writer = 0
        if "Tool call:" in text: own[who] = own.get(who, 0) + t
        else: chat += t
        i = j
    return calls

def web(H):
    """WebArena Verified: planner, web agent and critic, each called once per cycle on a prompt that the log shows in full."""
    calls, packet, before, i = [], None, {}, 0
    while i < len(H):
        who, x = H[i]["name"], H[i]["content"].strip()
        if x.startswith("Orchestration target:"): packet = x; i += 1; continue
        if who == "Computer_terminal" or x.startswith(MARK) or x.startswith("Final answer:") or packet is None: i += 1; continue
        j = i
        while j < len(H) and H[j]["name"] == who and not H[j]["content"].strip().startswith(("Orchestration", "Final answer:")): j += 1
        text = "\n".join(H[k]["content"].strip() for k in range(i, j)); same = tok(os.path.commonprefix([packet, before.get(who, "")])); p = tok(packet); extra, n, out = SMALL, 1, tok(text)
        if who == "Action_Expert":
            extra = TOOLS + IMG
            if re.match(r"I (?:clicked|typed|scrolled|entered|input|navigated|visited|hovered|waited|pressed|selected)|Web surfing", text): out = tok(re.split(r"(?<=\.) The | Here is |\n", text)[0][:300])
            else: n, out = 2, 30 + tok(text)                                                       # choice of the reading tool, then the answer
        kind = {"Task_Planner": STEP, "Action_Expert": WEB}.get(who, CHECK); calls.append(call(i, who, text, out, n * (p + extra), (same + extra - IMG * (who == "Action_Expert") if who in before else 0) + (n - 1) * (p + extra), kind, n)); before[who] = packet; i = j
    return calls

def service(H):
    """VitaBench: an assistant with tools and a simulated user, both language models. The first greeting is a fixed text."""
    calls, full, talk, last = [], 0, 0, {}
    for i, h in enumerate(H):
        x = h["content"].strip(); t = tok(x)
        if x.startswith(MARK): continue
        if i == 0 and h["name"] == "Action_Expert": full += t; talk += t; continue
        if x.startswith("Tool result from"):
            full += t
            if calls: calls[-1]["obs"] = x
            continue
        a = "assistant" if h["name"] == "Action_Expert" else "user"; p = full + TOOLS if a == "assistant" else talk + SMALL
        calls.append(call(i, a, x, t, p, last.get(a, 0), EXPERT)); last[a] = p + t; full += t
        if not x.startswith("Tool call:"): talk += t
    return calls

MODEL = dict(swe_bench_pro=coding, terminal_bench_2=coding, travelplanner=travel, webarena_verified=web, vitabench=service)
NAMES = {"DiagnostAgent": "Lead agent", "ActionAgent": "Coder", "JudgeAgent": "Judge", "Task_Planner": "Planner", "Action_Expert": "Web agent", "Verification_Expert": "Critic", "transport_agent": "Transport agent", "stay_agent": "Lodging agent", "food_attr_agent": "Food agent", "manager_agent": "Manager", "verifier_agent": "Verifier", "assistant": "Assistant", "user": "Simulated user"}

def task(source, H):
    x = H[0]["content"]
    if source == "travelplanner": return x.split("query:", 1)[-1].split("\norigin:")[0]
    if source == "swe_bench_pro": return x.split("Problem Statement", 1)[-1]
    if source == "vitabench":
        m = re.search(r"用户id': '(\w+)'", " ".join(h["content"] for h in H)); return (f"user {m[1]} " if m else "") + H[1]["content"]
    return x

def question(source, H):
    """Key of the task, used for grouping only."""
    t = task(source, H)
    if source == "vitabench": m = re.match(r"user (\w+) ", t); return m[1] if m else t.encode("unicode_escape").decode()
    return t

def parse(source, H):
    calls = MODEL[source](H)
    for c in calls: c["cached"] = int(c["cached"]); c["prompt"] = int(c["prompt"]); c["fresh"] = c["prompt"] - c["cached"]
    return calls

def load(root, cache=None, sources=SOURCES):
    f = cache and os.path.join(cache, "runs_longrca.pkl")
    if f and os.path.exists(f): return pickle.load(open(f, "rb"))
    if not os.path.isdir(os.path.join(root, "longrca")): return C.read_features(sources)
    runs = []
    for s in sources:
        for p in sorted(glob.glob(f"{root}/longrca/{s}/*.json")):
            j = json.load(open(p)); H = j["history"]; calls = parse(s, H); step = int(j["mistake_step"]); r = dict(source=s, id=j["question_ID"], question=task(s, H), agent=j["mistake_agent"], calls=calls, err=max([k for k, c in enumerate(calls) if c["rec"] <= step] or [0]), err2=None, roles=[NAMES[c["agent"]] for c in calls])
            F.prepare([r]); r.update(key=C.key(r), group=question(s, H)); r["q"] = C.question_key(dict(question=r["group"])); runs.append(r)
    if f: pickle.dump(runs, open(f, "wb"))
    return runs
