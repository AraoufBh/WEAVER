"""Print random LongRCA runs without their labels, to write the call models. Usage: python read_longrca.py <data folder> <source> <n> <detailed> <records> <chars>"""
import glob, json, random, sys, collections
root, s = sys.argv[1:3]; n, d, rec, ch = map(int, sys.argv[3:7]); F = sorted(glob.glob(f"{root}/longrca/{s}/*.json")); pick = random.Random(11).sample(F, n)
for k, f in enumerate(pick):
    j = json.load(open(f)); j = {"history": j["history"]}; H = j["history"]                # labels dropped here
    print(f"# run {k} records {len(H)} chars {sum(len(h['content']) for h in H)} roles {dict(collections.Counter((h['name'], h['role'][:4]) for h in H).most_common(8))}")
    R, C = (rec, ch) if k < d else (6, 90)
    for h in H[:R] + (H[-3:] if k < d else []): t = " ".join(h["content"].split()); print(f"{h['step']}:{h['name']}/{h['role'][:4]} [{len(h['content'])}] {t[:C]}" + (f" ... {t[-60:]}" if len(t) > C + 60 and k < d else ""))
