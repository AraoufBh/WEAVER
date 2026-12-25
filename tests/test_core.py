"""Checks of the accounting, the score, the networks and the folds. Needs the data folder in WEAVER_DATA for the tests on real runs."""
import copy, os, sys
import numpy as np, pytest, torch
sys.path.insert(0, os.path.dirname(__file__)); sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from weaver import data as D, features as F, metrics as M, models as Z, nets as N, stats as S
import reference_model as R

DATA = os.environ.get("WEAVER_DATA", "")
need = pytest.mark.skipif(not os.path.isdir(os.path.join(DATA, "AgentRx")), reason="data folder not available")
rng = np.random.default_rng(0)

def fake(n, seed):
    g = np.random.default_rng(seed); e = g.exponential(size=n); e /= e.sum(); t = int(g.integers(n)); tail = np.r_[e[::-1].cumsum()[::-1][1:], 0.0]
    j = np.r_[np.arange(n - 1), np.arange(1, n)]; i = np.r_[np.arange(1, n), np.arange(n - 1)]
    return dict(e=e, tail=tail, err=t, w=tail[t], edges=(j, i, np.r_[np.zeros(n - 1, int), np.ones(n - 1, int)], np.ones(2 * n - 2, np.float32)))

def test_energy_score_closed_form():
    gap = 0
    for k in range(300):
        r = fake(int(rng.integers(1, 40)), k); p = rng.dirichlet(np.ones(len(r["e"])) * 0.4); v, w = r["tail"], r["w"]
        by_definition = (p * abs(v - w)).sum() - 0.5 * (p[:, None] * p[None] * abs(v[:, None] - v[None])).sum()     # E|X-w| - E|X-X'|/2
        gap = max(gap, abs(by_definition - M.crps_calls(r, p)), abs(by_definition - M.crps(M.of_calls(r, p), w)))
    assert gap < 1e-9

def test_score_is_proper():
    for k in range(50):
        r = fake(12, k); p = rng.dirichlet(np.ones(12)); q = rng.dirichlet(np.ones(12)); s = lambda f: sum(p[t] * M.crps_calls({**r, "err": t, "w": r["tail"][t]}, f) for t in range(12))
        assert s(p) <= s(q) + 1e-12

def test_torch_score_matches():
    runs = [fake(int(n), 100 + n) for n in range(1, 30)]; X = [np.zeros((len(r["e"]), 1)) for r in runs]; b = N.Flat(runs, X); s = torch.randn(2, len(b.x)); lp = N.log_softmax(s, b); v = N.energy_score(lp, b)
    for k in range(2):
        p = np.split(lp[k].exp().numpy(), b.start[1:]); assert abs(np.mean([M.crps_calls(r, q) for r, q in zip(runs, p)]) - float(v[k])) < 1e-5

def test_boosting_gradients():
    runs = [fake(int(n), n) for n in (3, 7, 12)]; n = np.array([3, 7, 12]); st = np.r_[0, n.cumsum()[:-1]]; y = np.zeros(22); y[st + [r["err"] for r in runs]] = 1; ne = np.concatenate([np.r_[r["e"][1:], 0] for r in runs]); s = rng.normal(size=22)
    tot = {"softmax": lambda z: -np.log(Z._softmax_runs(z, st)[y == 1]).sum(), "energy": lambda z: 10 * sum(M.crps_calls(r, p) for r, p in zip(runs, np.split(Z._softmax_runs(z, st), st[1:])))}
    for kind, L in tot.items():
        g = Z._objective(kind, st, y, ne)(s, None)[0]; num = [(L(s + 1e-5 * np.eye(22)[i]) - L(s - 1e-5 * np.eye(22)[i])) / 2e-5 for i in range(22)]; assert np.allclose(g, num, atol=1e-5)

def test_level_and_conformal():
    r = fake(15, 3); d = M.of_calls(r, rng.dirichlet(np.ones(15))); need = M.level_needed(d, r["w"]); assert M.covered(d, r["w"], min(1, need + 1e-6)) and (need < 1e-6 or not M.covered(d, r["w"], need - 1e-6))
    hits = []
    for k in range(400):
        q = [fake(12, 1000 * k + i) for i in range(41)]; U = np.full(12, 1 / 12); lv = [M.level_needed(M.of_calls(x, U), x["w"]) for x in q]; hits.append(lv[-1] <= M.conformal_level(lv[:-1]) + 1e-12)
    assert np.mean(hits) > 0.76

def test_waste_by_call():
    for k in range(20):
        r = fake(10, k); p = rng.dirichlet(np.ones(10)); assert np.allclose(M.waste_by_call(r, M.of_calls(r, p)), r["e"] * np.r_[0, np.cumsum(p)[:-1]])

def test_statistics():
    q = np.repeat(np.arange(40), 2); s = np.tile(["a", "b"], 40); x = rng.normal(size=80); assert abs(S.estimate(x, s, q) - (x[::2].mean() + x[1::2].mean()) / 2) < 1e-12
    assert S.permutation(x + 2, s, q) < 0.01 < S.permutation(x - S.estimate(x, s, q), s, q); assert np.allclose(S.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])

@pytest.fixture(scope="module")
def runs(): return [r for r in list(D.who_when(DATA)) + list(D.trail(DATA))]

@need
def test_counts(runs):
    n = {s: (sum(r["source"] == s for r in runs), sum(len(r["calls"]) for r in runs if r["source"] == s)) for s in ("captain", "magentic", "trail-gai", "trail-swe")}
    assert n == {"captain": (126, 796), "magentic": (58, 1536), "trail-gai": (96, 1250), "trail-swe": (14, 189)}

@need
def test_bounds(runs):
    for r in runs:
        lo, hi = D.bounds(r); c = [np.array([x[k] for x in r["calls"]], float) for k in ("n", "fresh", "cached", "out")]
        for _ in range(20): w = D.wasted(r, sum(a * v for a, v in zip(rng.exponential(size=4) * 10.0 ** rng.uniform(-3, 3, 4), c))); assert lo - 1e-9 <= w <= hi + 1e-9
        for s in D.SCENARIOS: w = D.wasted(r, D.energy(r, *s)); assert s[0] == "glm" or lo - 1e-9 <= w <= hi + 1e-9
        a, b = D.bounds(r, ordered=True); assert lo - 1e-9 <= a <= b <= hi + 1e-9
        for _ in range(20): n, *x = rng.exponential(size=4) * 10.0 ** rng.uniform(-3, 3, 4); k, f, o = sorted(x); w = D.wasted(r, n * c[0] + f * c[1] + k * c[2] + o * c[3]); assert a - 1e-9 <= w <= b + 1e-9      # cached <= fresh <= generated
        for s in D.SCENARIOS[:-1]: assert a - 1e-9 <= D.wasted(r, D.energy(r, *s)) <= b + 1e-9

@need
def test_folds_do_not_share_questions(runs):
    for salt in ("", "a"):
        seen = {}
        for r in runs: k = D.norm(r["question"])[:160]; assert seen.setdefault(k, D.fold(salt + r["question"] if salt else r["question"])) == D.fold(salt + r["question"] if salt else r["question"])

@need
def test_same_as_reference(runs):
    q = [copy.deepcopy(r) for r in runs if r["source"] in ("captain", "magentic")][100:150]; ref = [R.build(copy.deepcopy(r)) for r in q]; new = F.prepare(q)
    for a, b in zip(ref, new): assert a["names"] == b["names"] and np.allclose(a["X"], b["X"]) and np.isclose(a["w"], b["w"]) and len(b["edges"][0]) == np.count_nonzero(a["rel"])
    X = [r["X"] for r in ref]; torch.manual_seed(0); net = R.Blame(X[0].shape[1]).eval(); net.weight.data = torch.randn(6); x, rel, m, e, t = R.pack(ref, X); s = net(x, rel, m)
    mine = N.Net(X[0].shape[1], [dict(hidden=16, dropout=0.0)], 0); P = {"W": net.enc[0].weight.data.T, "b": net.enc[0].bias.data[None], "own": net.own.weight.data[0], "own0": net.own.bias.data, "sym": net.symptom.weight.data[0], "sym0": net.symptom.bias.data, "rel": net.weight.data}
    mine.p = {k: v[None] for k, v in P.items()}; b = N.Flat(new, X); z = mine.scores(b); assert np.allclose(z[0].detach().numpy(), s[m].detach().numpy(), atol=1e-4)
    lp = N.log_softmax(z, b); assert abs(float(R.loss(s, e, t, "energy")) - 10 * float(N.energy_score(lp, b)[0])) < 1e-4 and abs(float(R.loss(s, e, t, "step")) + float(lp[0, b.t].mean())) < 1e-4
    assert N.Net(45, [dict(hidden=16, dropout=0.3)], 0).parameters() == 776 == sum(p.numel() for p in R.Blame(45).parameters())

@need
def test_label_and_reference_answer_do_not_enter_features(runs):
    a = [copy.deepcopy(r) for r in runs[120:150]]; b = copy.deepcopy(a)
    for r in b: r["err"] = 0; r["agent"] = None
    for x, y in zip(F.prepare(a), F.prepare(b)): assert np.array_equal(x["X"], y["X"]) and x["docs"] == y["docs"]

@need
def test_split_is_fitted_on_training_part(runs):
    q = F.prepare([copy.deepcopy(r) for r in runs if r["source"] == "captain"]); [r.update(key=str(i)) for i, r in enumerate(q)]; fast = Z.Split(q[:80], q[80:], words=Z.Words(q)); slow = Z.Split(q[:80], q[80:])
    assert fast.text[0].vocabulary_ == slow.text[0].vocabulary_ and all(np.allclose(x, y, atol=1e-6) for x, y in zip(fast.F + fast.G, slow.F + slow.G)); a = Z.Split(q[:80], q[80:100]); b = Z.Split(q[:80], q[100:]); assert all(np.array_equal(x, y) for x, y in zip(a.F, b.F)) and a.text[0].vocabulary_ == b.text[0].vocabulary_
