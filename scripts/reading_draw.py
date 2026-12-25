"""Draw 40 Who&When runs (20 per system) for the blind reading and write them without label, reason or reference answer.
Each call is cut to 1,500 characters. The texts stay in a private folder and are not part of the repository.
Usage: python reading_draw.py <data folder> <output folder>"""
import json, os, random, re, sys
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); sys.path.insert(0, ROOT)
from weaver import corpus as C, data as D
CUT = 1500
root, out = sys.argv[1:]; os.makedirs(out, exist_ok=True); runs = list(D.who_when(root)); draw, tok = [], 0

def compact(t):
    """White space and the brackets of the ledger's JSON carry no information for a reader."""
    t = re.sub(r"\s+", " ", t); return re.sub(r'[{}"]+ ?', "", t) if t.startswith("Updated Ledger") else t

for s in ("captain", "magentic"):
    R = sorted((r for r in runs if r["source"] == s), key=C.key); pick = random.Random(2026).sample(R, 20); lens = []
    for k, r in enumerate(pick):
        rid = f"{s[0].upper()}{k + 1:02d}"; L = [f"=== {rid} | {len(r['calls'])} calls | TASK: {' '.join(r['question'].split())}"]
        for i, c in enumerate(r["calls"]):
            t = c["text"] + (f" [TOOL OUTPUT] {c['obs']}" if c.get("obs") else ""); L.append(f"[{i}] {c['agent']}: {compact(t[:CUT])}")
        text = "\n".join(L); open(f"{out}/{rid}.txt", "w").write(text); n = D.tok(text); tok += n; lens.append(n); draw.append(dict(id=rid, key=C.key(r), source=s, calls=len(r["calls"]), tokens=n))
    print(s, "tokens", sum(lens), sorted(lens))
os.makedirs(os.path.join(ROOT, "results/reading"), exist_ok=True); json.dump(draw, open(os.path.join(ROOT, "results/reading/draw.json"), "w"), indent=1); print("total", tok)
