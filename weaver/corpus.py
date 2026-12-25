"""Corpora ready for training, hashed keys, folds and storage of predictions."""
import hashlib, json, os, pickle
import numpy as np
from . import data as D, features as F, metrics as M

def key(run): return hashlib.sha256(f"{run['source']}|{run['id']}".encode()).hexdigest()[:16]
def question_key(run): return hashlib.sha256(D.norm(run["question"])[:160].encode()).hexdigest()[:16]
def fold(run, salt=0):
    if "folds" in run: return run["folds"][salt]                  # feature files carry the folds, not the question
    return D.fold((f"salt{salt} " if salt else "") + run.get("group", run["question"]))

def role_name(run, c):
    """Readable role of a call, for the accounts by role."""
    a, s = str(c["agent"]), run["source"]
    if s == "captain": return "Manager" if a == "Captain" else "Verifier" if F.role(c) == 6 else "Domain expert"
    if s == "magentic": return "Orchestrator (ledger)" if F.role(c) == 1 else "Orchestrator (plan, answer)" if a == "Orchestrator" else a
    if s.startswith("trail"): return "Answer writer" if a == "main" else "Manager" if a == run["calls"][0]["agent"] else "Search agent"
    return a

def load(root, sources, cache=None):
    """Runs of the given sources with features; cached because word tracking takes a while. Without the logs, the feature files of the repository are used."""
    f = cache and os.path.join(cache, "runs_" + "_".join(sources) + ".pkl")
    if f and os.path.exists(f): return pickle.load(open(f, "rb"))
    if not os.path.isdir(os.path.join(root, "AgentRx")): return read_features(sources)
    runs = [r for g in (D.who_when, D.trail) for r in g(root) if r["source"] in sources] if not set(sources) <= {"tau"} else list(D.tau(root))
    F.prepare(runs)
    for r in runs: r.update(key=key(r), q=question_key(r), roles=[role_name(r, c) for c in r["calls"]])
    if f: os.makedirs(cache, exist_ok=True); pickle.dump(runs, open(f, "wb"))
    return runs

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "features")
SALTS = 6; CALL = ("n", "fresh", "cached", "prompt", "out")

def write_features(runs, folder=HERE):
    """One file per source with numbers only: features, edges, token counts, marked calls, hashed keys, folds and role names. No text of a log or a question."""
    os.makedirs(folder, exist_ok=True)
    for s in sorted({r["source"] for r in runs}):
        R = [r for r in runs if r["source"] == s]; roles = sorted({x for r in R for x in r["roles"]}); E = [r["edges"] for r in R]
        agent = np.concatenate([[list(dict.fromkeys(c["agent"] for c in r["calls"])).index(c["agent"]) for c in r["calls"]] for r in R])          # agents numbered by first appearance
        np.savez_compressed(os.path.join(folder, s + ".npz"), names=R[0]["names"], X=np.vstack([r["X"] for r in R]).astype(np.float32), nodes=[len(r["e"]) for r in R], edges=[len(e[0]) for e in E], src=np.concatenate([e[0] for e in E]).astype(np.int16), dst=np.concatenate([e[1] for e in E]).astype(np.int16), rel=np.concatenate([e[2] for e in E]).astype(np.int8), weight=np.concatenate([e[3] for e in E]).astype(np.float32),
                            counts=np.array([[c[k] for k in CALL] for r in R for c in r["calls"]], np.int64), role=np.array([roles.index(x) for r in R for x in r["roles"]], np.int8), role_names=roles, agent=agent.astype(np.int16), err=[r["err"] for r in R], err2=[-1 if r.get("err2") is None else r["err2"] for r in R], key=[r["key"] for r in R], q=[r["q"] for r in R], folds=np.array([[fold(r, k) for k in range(SALTS)] for r in R], np.int8))

def read_features(sources, folder=HERE):
    out = []
    for s in sources:
        z = {k: v for k, v in np.load(os.path.join(folder, s + ".npz")).items()}; a, b = np.r_[0, z["nodes"].cumsum()], np.r_[0, z["edges"].cumsum()]
        for i in range(len(z["key"])):
            n, m = slice(a[i], a[i + 1]), slice(b[i], b[i + 1]); calls = [dict(zip(CALL, map(int, c)), agent=f"agent {g}") for c, g in zip(z["counts"][n], z["agent"][n])]
            r = dict(source=s, id=str(z["key"][i]), key=str(z["key"][i]), q=str(z["q"][i]), calls=calls, err=int(z["err"][i]), err2=None if z["err2"][i] < 0 else int(z["err2"][i]), names=[str(x) for x in z["names"]], X=z["X"][n].astype(float), roles=[str(z["role_names"][k]) for k in z["role"][n]], folds=[int(x) for x in z["folds"][i]],
                     edges=(z["src"][m].astype(int), z["dst"][m].astype(int), z["rel"][m].astype(int), z["weight"][m])); e = D.energy(r); e = e / e.sum(); r.update(e=e, tail=e[::-1].cumsum()[::-1] - e); r["w"] = r["tail"][r["err"]]; out.append(r)
    return out

CORPORA = {"main": ("captain", "magentic"), "trail": ("trail-gai",), "longrca": ("swe_bench_pro", "terminal_bench_2", "travelplanner", "vitabench", "webarena_verified")}

def pack(pred):
    """JSON form of predictions: probabilities of the calls, or values and probabilities of a share distribution."""
    return {k: ({"v": np.round(x[0], 7).tolist(), "p": np.round(x[1], 7).tolist()} if isinstance(x, tuple) else np.round(x, 7).tolist()) for k, x in pred.items()}

def unpack(d): return {k: (M.atoms(x["v"], x["p"]) if isinstance(x, dict) else np.array(x) / np.sum(x)) for k, x in d.items()}
def save(path, **k): os.makedirs(os.path.dirname(path), exist_ok=True); json.dump(k, open(path + ".tmp", "w")); os.replace(path + ".tmp", path)
def read(path): j = json.load(open(path)); j["pred"] = unpack(j["pred"]); return j
