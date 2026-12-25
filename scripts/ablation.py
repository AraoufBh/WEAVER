"""Experiment 5: WEAVER with one part removed or changed, retrained with the configuration chosen in each outer fold.
Also keeps the six relation weights of every seed and fold, and the control with random training labels.
Usage: python ablation.py <data folder> <main|trail|longrca> [seeds]   Results: results/ablation/<corpus>.json"""
import copy, json, os, sys, time
import numpy as np
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); sys.path.insert(0, ROOT)
from weaver import corpus as C, longrca, models as Z, nets as N
from weaver.features import CONTENT, ENERGY, FLAGS, RELATIONS

def cut(runs, relations):
    out = []
    for r in runs: k = ~np.isin(r["edges"][2], relations); q = dict(r); q["edges"] = tuple(x[k] for x in r["edges"]); out.append(q)
    return out

def shuffled(runs, seed):
    rng = np.random.default_rng(seed); out = []
    for r in runs: q = dict(r); q["err"] = int(rng.integers(len(r["e"]))); q["w"] = r["tail"][q["err"]]; out.append(q)
    return out

VARIANTS = {"full": {}, "no relations": dict(kind="flat"), **{f"no {n}": dict(relations=[k]) for k, n in enumerate(RELATIONS)}, "no order": dict(relations=[0, 1]), "no same agent": dict(relations=[2, 3]), "no content edges": dict(relations=[4, 5]),
            "no content features": dict(drop=CONTENT), "no content at all": dict(drop=CONTENT, relations=[4, 5]), "no energy features": dict(drop=ENERGY), "no ledger flags": dict(drop=FLAGS), "no text": dict(cfg=dict(text=0)), "12 text dimensions": dict(cfg=dict(text=12)),
            "loss: exact call": dict(cfg=dict(loss="step")), "loss: energy score": dict(cfg=dict(loss="energy")), "loss: both": dict(cfg=dict(loss="both")), "4 hidden units": dict(cfg=dict(hidden=4)), "64 hidden units": dict(cfg=dict(hidden=64)), "random labels": dict(random=True)}
SHORT = ["full", "no relations", "no order", "no same agent", "no content edges", "no content features", "no content at all", "no energy features", "random labels"]

if __name__ == "__main__":
    root, corpus = sys.argv[1:3]; seeds = range(int(sys.argv[3]) if len(sys.argv) > 3 else 10); priv = os.path.join(ROOT, "data", "private"); runs = longrca.load(root, priv) if corpus == "longrca" else C.load(root, C.CORPORA[corpus], priv)
    folds = np.array([C.fold(r) for r in runs]); K = sorted(set(folds)); cfgs = json.load(open(os.path.join(ROOT, f"results/cv/{corpus}_salt0/weaver.json")))["configs"]; words = Z.Words(runs); out = os.path.join(ROOT, f"results/ablation/{corpus}.json"); names = SHORT if corpus == "longrca" else list(VARIANTS)
    pred, weights, size, t0 = {v: {} for v in names}, [], {}, time.time()
    for f, c0 in zip(K, cfgs):
        sp = Z.Split([r for r, a in zip(runs, folds) if a != f], [r for r, a in zip(runs, folds) if a == f], words=words)
        for v in names:
            o = VARIANTS[v]; c = c0 | o.get("cfg", {}); cols = sp.cols(drop=tuple(o.get("drop", ()))); F, G = [x[:, cols] for x in sp.F], [x[:, cols] for x in sp.G]; act = Z._active(sp, cols, [c]); kind = o.get("kind", "blame"); tr, te = cut(sp.train, o.get("relations", [])), cut(sp.test, o.get("relations", [])); b = N.Flat(te, G); P = 0
            for s in seeds:
                net = N.fit(shuffled(tr, s) if o.get("random") else tr, F, [c], s, kind, act); P = P + net.predict(b)[0] / len(seeds); size.setdefault(v, []).append(net.parameters())
                if v == "full":                                                          # sign of the symptom evidence fixed: larger after the marked call than before it
                    a = N.Flat(tr, F); p = {k: x.detach() for k, x in net.p.items()}; import torch; h = torch.nn.functional.gelu(torch.matmul(a.x, p["W"] * net.xm) + p["b"]) * net.hm; z = torch.tanh(torch.matmul(h, p["sym"][..., None]).squeeze(-1) + p["sym0"])[0].numpy(); after = np.arange(len(z)) > a.t[a.run].numpy()
                    sign = 1.0 if z[after].mean() >= z[~after].mean() else -1.0; w = sign * p["rel"][0].numpy(); push = [float(np.abs(np.bincount(a.dst[a.rel == k].numpy(), (sign * z[a.src[a.rel == k].numpy()] * a.w[a.rel == k].numpy() * w[k]), len(z))).mean()) for k in range(6)]; weights.append(dict(fold=int(f), seed=int(s), weight=w.tolist(), push=push))
            pred[v].update({r["key"]: x for r, x in zip(te, np.split(P, b.start[1:]))})
        print(corpus, "fold", f, round(time.time() - t0), "s", flush=True)
    C.save(out, pred={}, variants={v: C.pack(p) for v, p in pred.items()}, weights=weights, parameters={v: [int(min(x)), int(max(x))] for v, x in size.items()})
