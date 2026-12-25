"""The frozen models: load the weights and score the calls of new runs."""
import hashlib, json, os, re
import numpy as np, torch, lightgbm as lgb
from . import metrics as M, models as Z, nets as N

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models")

class Frozen:
    def __init__(self, folder=HERE):
        self.folder = folder; self.meta = json.load(open(os.path.join(folder, "frozen.json"))); z = np.load(os.path.join(folder, "preprocessing.npz"), allow_pickle=False); self.names = [str(x) for x in z["names"]]
        self.mean, self.scale, self.idf, self.comp = z["mean"], z["scale"], z["idf"], z["components"]; self.index = {str(t): i for i, t in enumerate(z["tokens"])}; self.nets = {}; self.trees = None
    def text(self, doc):
        """Same TF-IDF weights and projection as in training; words are looked up by hash."""
        v = np.zeros(len(self.idf)); w, n = np.unique(re.findall(r"[A-Za-z_]{3,}", doc.lower()), return_counts=True)
        for a, b in zip(w, n):
            i = self.index.get(hashlib.sha1(a.encode()).hexdigest()[:12])
            if i is not None: v[i] = (1 + np.log(b)) * self.idf[i]
        s = np.linalg.norm(v); return self.comp @ (v / s if s else v)
    def matrix(self, run): return (np.c_[run["X"], np.array([self.text(d) for d in run["docs"]])] - self.mean) / self.scale
    def _net(self, name):
        if name not in self.nets:
            z = np.load(os.path.join(self.folder, name + ".npz")); m = self.meta["models"][name]; c = m["config"]; k = len(z["own"]); net = N.Net(z["W"].shape[1], [c] * k, 0, Z.KIND[name], np.repeat(z["active"], k, 0))
            net.p = {p: torch.as_tensor(z[p]) for p in net.p}; self.nets[name] = (net, [self.names.index(x) for x in m["columns"]])
        return self.nets[name]
    def predict(self, name, runs, X=None):
        """Mean over ten seeds of the probability that each call is the decisive one."""
        X = X or [self.matrix(r) for r in runs]
        if name == "lightgbm":
            m = self.meta["models"][name]; self.trees = self.trees or [lgb.Booster(model_file=os.path.join(self.folder, f"lightgbm_{k}.txt")) for k in self.meta["seeds"]]
            return [np.mean([Z._softmax_runs(t.predict(np.asarray(x)[:, m["keep"]], raw_score=True), np.array([0])) for t in self.trees], 0) for x in X]
        net, c = self._net(name); out = []
        for i in range(0, len(runs), 64): b = N.Flat(runs[i:i + 64], [x[:, c] for x in X[i:i + 64]]); out += np.split(net.predict(b).mean(0), b.start[1:])
        return out
    def level(self, name="weaver"): return self.meta["models"][name]["level"]
