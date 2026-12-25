"""Estimate of the energy spent after the decisive error of one failed run, from its log.

Usage: python -m weaver.cli <log.json> [--system auto|captain|magentic|calls|<LongRCA source>] [--cost 35B-A3B/A100] [--model weaver|flat|lightgbm|position] [--json]

Two kinds of log are read.
  history   the JSON files of Who&When and LongRCA Bench: {"question": ..., "history": [{"role" or "name": ..., "content": ...}, ...]}
  calls     any other system: {"question": ..., "calls": [{"agent": ..., "text": ..., "prompt_tokens": ..., "completion_tokens": ...,
            "cached_tokens": ... (optional), "tool_output": ... (optional), "requests": ... (optional, default 1)}, ...]}
The result is an estimate for a run that is over and has failed. It is no measurement, and it does not say what stopping the run would have saved."""
import argparse, json, sys
import numpy as np
from . import data as D, features as F, longrca as L, metrics as M
from .frozen import Frozen

def read_log(path, system="auto"):
    j = json.load(open(path, encoding="utf-8")); q = str(j.get("question", ""))
    if "calls" in j:
        calls = [dict(rec=i, agent=str(c["agent"]), text=str(c.get("text", "")), out=int(c["completion_tokens"]), prompt=int(c["prompt_tokens"]), n=int(c.get("requests", 1)), **({"obs": str(c["tool_output"])} if c.get("tool_output") else {})) for i, c in enumerate(j["calls"])]
        run = D.finish(dict(source="log", id=path, question=q, agent=None), calls, 0)
        for c, x in zip(run["calls"], j["calls"]):
            if "cached_tokens" in x: c["cached"] = min(int(x["cached_tokens"]), c["prompt"]); c["fresh"] = c["prompt"] - c["cached"]
        return run
    H = j["history"]; who = {str(h.get("role") or h.get("name")) for h in H}
    if system == "auto": system = "magentic" if any(w.startswith("Orchestrator (") for w in who) else "captain"
    if system in L.MODEL: calls = L.parse(system, H); return dict(source=system, id=path, question=q, agent=None, calls=calls, err=0, err2=None)
    return D.finish(dict(source=system, id=path, question=q, agent=None), D.magentic(H) if system == "magentic" else D.captain(H, j.get("system_prompt") or {}), 0)

def estimate(run, frozen=None, model="weaver", cost="35B-A3B/A100"):
    """Distribution of the wasted share. The call probabilities use the central scenario; the shares use the scenario asked for."""
    frozen = frozen or Frozen(); F.prepare([run]); p = frozen.predict(model, [run])[0]; J = D.energy(run, *((cost, False) if cost == "glm" else (cost,))); e = J / J.sum(); r = dict(run, e=e, tail=np.r_[e[::-1].cumsum()[::-1][1:], 0.0]); d = M.of_calls(r, p); level = frozen.level(model)
    after = M.waste_by_call(r, d); names = [str(c["agent"]) for c in run["calls"]]; top = np.argsort(-p)[:5]; lo, hi = M.interval(d, level); raw = M.interval(d); b, g = (D.bounds(dict(run, err=int(top[0])), ordered=o) for o in (False, True))
    return dict(calls=len(p), llm_requests=int(sum(c["n"] for c in run["calls"])), cost_scenario=cost, estimated_joules=float(J.sum()), share_after_error=dict(median=M.quantile(d, 0.5), mean=M.mean(d), interval_80=[lo, hi], interval_80_raw=list(raw)), expected_joules_after_error=float(M.mean(d) * J.sum()),
                expected_share_after_error_by_agent=dict(sorted(((a, float(sum(after[i] for i in range(len(p)) if names[i] == a))) for a in dict.fromkeys(names)), key=lambda x: -x[1])),
                likely_decisive_calls=[dict(call=int(i) + 1, agent=names[i], probability=float(p[i]), share_after=float(r["tail"][i])) for i in top], bounds_if_first_is_right=dict(any_linear_cost=[float(x) for x in b], cached_below_fresh_below_generated=[float(x) for x in g]), model=model)

def main(argv=None):
    a = argparse.ArgumentParser(prog="weaver", description=__doc__.split("\n")[0]); a.add_argument("log"); a.add_argument("--system", default="auto"); a.add_argument("--cost", default="35B-A3B/A100", choices=list(D.COEF) + ["glm"]); a.add_argument("--model", default="weaver", choices=["weaver", "flat", "lightgbm", "position"]); a.add_argument("--json", action="store_true")
    o = a.parse_args(argv); run = read_log(o.log, o.system)
    if len(run["calls"]) < 2: sys.exit("The log holds fewer than two language-model calls.")
    r = estimate(run, model=o.model, cost=o.cost)
    if o.json: print(json.dumps(r, indent=1)); return r
    s = r["share_after_error"]; print(f"{r['calls']} calls, {r['estimated_joules']:.0f} J estimated in the scenario {r['cost_scenario']}\nshare of the energy spent after the decisive error: {s['median']:.2f} (80% interval {s['interval_80'][0]:.2f} to {s['interval_80'][1]:.2f})")
    print("expected share after the error, by agent: " + ", ".join(f"{k} {v:.2f}" for k, v in r["expected_share_after_error_by_agent"].items())); print("most likely decisive calls:")
    for c in r["likely_decisive_calls"]: print(f"  call {c['call']:>3} {c['agent'][:28]:<28} probability {c['probability']:.2f}, share after it {c['share_after']:.2f}")
    b, g = r["bounds_if_first_is_right"].values(); print(f"if the first of these calls is the decisive one, the share lies between {b[0]:.2f} and {b[1]:.2f} for every non-negative linear cost,\nand between {g[0]:.2f} and {g[1]:.2f} if a cached token costs no more than a fresh one and a fresh one no more than a generated one"); return r

if __name__ == "__main__": main()
