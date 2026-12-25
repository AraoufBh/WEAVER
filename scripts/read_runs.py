"""Print random runs in short form, to check the call models by eye (labels are not shown).
Usage: python read_runs.py <data folder> <captain|magentic|trail-gai> [n] [chars]"""
import os, random, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from weaver import data as W
root, src = sys.argv[1:3]; n, ch = (int(x) for x in (sys.argv[3:] + ["10", "60"])[:2])
runs = [r for r in (W.trail(root) if src.startswith("trail") else W.who_when(root)) if r["source"] == src]
for r in random.Random(7).sample(runs, n):
    print(f"# {r['id'][:8]} calls {len(r['calls'])} | {' '.join(r['question'].split())[:110]}")
    for c in r["calls"]:
        t = " ".join(c["text"].split()); o = " ".join(c.get("obs", "").split())
        print(f"{c['rec']}:{c['agent'][:14]} n{c['n']} p{c['prompt']} o{c['out']} {t[:ch]}" + (f" >> {o[:30]}" if o else ""))
