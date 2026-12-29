"""scripts/tryandkeep_ww.py and tryandkeep_ww_score.py on toy genomes, toy ES runs and 60-step episodes."""
import dataclasses
import json
import os
import shutil
import sys
import types

import numpy as np
import pytest

pytest.importorskip("pettingzoo.sisl")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, ROOT)
from evo_devo_net.devnet import game as G  # noqa: E402
from evo_devo_net.genome.es import ep_seed  # noqa: E402


def patch(mp):
    import tryandkeep_ww as V
    import tryandkeep_ww_score as Q
    from evo_devo_net.tasks2 import waterworld as WW
    mp.setattr(WW, "T_EP", 60)
    mp.setattr(V, "CFG", dataclasses.replace(V.CFG, T_d=400, K=60, offer_tk=8, tk_every=8))
    mp.setattr(Q, "RUN", dict(Q.RUN, pairs=1, ga_mu=2, iters=3, eval_seeds=2))
    mp.setattr(Q, "N_VAL_ES", 1)
    mp.setattr(Q, "VAL", (2, 1))
    mp.setattr(Q, "TEST", (3, 2))
    for k, v in dict(SEL=(2, 1), SIGHT=(1, 1), N_POL=3).items():
        mp.setattr(V, k, v)
    return V, Q


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    d = tmp_path_factory.mktemp("es")
    with pytest.MonkeyPatch.context() as mp:
        V, Q = patch(mp)
        import train_devnet as D
        from evo_devo_net.devnet import closed as C
        mp.setattr(C, "N_TEST", 1)
        np.save(d / "s_theta.npy", V.theta(1))
        fl = {k: v for k, v in Q.es_cfg().dict().items() if v != getattr(G.Cfg(), k)}
        fl.update({k: v for k, v in Q.RUN.items() if v not in ("", None)}, workers=1, init_theta=str(d / "s_theta.npy"))
        for s in (0, 1):
            fl.update(seed=s, log=str(d / f"ES_s{s}.log"))
            mp.setattr(sys, "argv", ["x"] + [z for k, v in fl.items() for z in ("--" + k.replace("_", "-"), str(v))])
            D.main()
    return d


@pytest.fixture
def toy(runs, tmp_path, monkeypatch):
    shutil.copytree(runs, tmp_path / "r")
    d = tmp_path / "r"
    V, Q = patch(monkeypatch)
    calls, play = [], V.play
    log = d / "score.log"

    def spy(net, seed, n, blind=False):
        calls.append((seed in V.seeds(Q.TEST_STREAM, Q.TEST[0]), log.exists() and open(log).read().count('"key": "a_final_')))
        return play(net, seed, n, blind)
    monkeypatch.setattr(V, "play", spy)
    rep = Q.replayed

    def spy2(net, seed, n):
        calls.append((seed in V.seeds(Q.TEST_STREAM, Q.TEST[0]), open(log).read().count('"key": "a_final_')))
        return rep(net, seed, n)
    monkeypatch.setattr(Q, "replayed", spy2)
    grown = []
    monkeypatch.setattr(Q.CT, "load_theta", lambda p: (V.theta(2), p))
    monkeypatch.setattr(Q.CT, "grow", lambda p: grown.append(p) or (V.grow(V.theta(2), 7), 2))

    def go(steps):
        monkeypatch.setattr(sys, "argv", ["x", "--runs", f"{d}/ES_s0.log,{d}/ES_s1.log", "--start", f"{d}/s_theta.npy",
                                          "--steps", steps, "--log", str(log)])
        Q.main()
    return types.SimpleNamespace(V=V, Q=Q, calls=calls, go=go, d=d, log=log, grown=grown)


def units(p):
    return {(v := json.loads(x[5:]))["key"]: v for x in open(p) if x.startswith("DATA ")}


def test_test_only_after_step_a_then_full_run_and_resume(toy):
    with pytest.raises(AssertionError, match="TEST refused"):
        toy.go("b")
    assert toy.calls == []
    toy.go("a")
    assert len(toy.calls) == 2 * 2 * 2 * 2 and not any(t for t, _ in toy.calls)     # runs, parents, developments, normal / zeroed
    txt = open(toy.log).read()
    open(toy.log, "w").writelines(x for x in txt.splitlines(True) if '"a_final_ES_s1"' not in x)
    toy.calls.clear()
    with pytest.raises(AssertionError, match="TEST refused"):
        toy.go("b")
    with pytest.raises(AssertionError, match="TEST refused"):
        toy.Q.test_unit(toy.V.S.K.Log(str(toy.log)), [dict(name="ES_s0"), dict(name="ES_s1")], toy.V.theta(1), 5, 0)
    assert toy.calls == []
    toy.go("a,b,c")
    te = [n for t, n in toy.calls if t]
    assert len(te) == 3 * (2 + 2 * 6) and set(te) == {2}
    assert toy.grown == ["runs/closed/ww_gg_screen_s1.log"]                          # the blind reference is grown once
    u = units(toy.log)
    for r in ("ES_s0", "ES_s1"):
        ps = np.load(toy.d / f"{r}_parents/it2.npy")
        m = [np.mean(u[f"a_val_{r}_p{i}"]["ret"]) for i in range(2)]
        assert u[f"a_final_{r}"]["parent"] == int(np.argmax(m))
        assert np.array_equal(u[f"a_final_{r}"]["theta"], ps[int(np.argmax(m))])
        for k in range(3):
            f = u[f"b_{r}_final_k{k}"]
            for a in toy.Q.ARMS:
                c = u[f"CONTROL_b_{r}_{a}_k{k}"]
                assert (c["N"], c["E"], c["E_in"], c["learn_fwd_dev"]) == (f["N"], f["E"], f["E_in"], f["learn_fwd_dev"])
                if a == "replayed":
                    assert c["recorded"] == f["each"]
                if a == "layerswap":
                    assert 0 <= c["stuck"] <= 1 and c["path_in"] <= c["E_in"] and c["path_rec"] <= c["E"]
                if a in ("zeroed", "replayed", "wperm", "layerswap"):
                    assert (c["motors"], c["reached"]) == (f["motors"], f["reached"])
                    assert c["io_depth"] == f["io_depth"] or np.isnan(f["io_depth"])
    out = open(toy.log).read()
    assert out.count("RESULT ES_s") == 4 and out.count("RESULT OVERALL") == 2
    toy.calls.clear()
    toy.go("a,b,c")
    assert toy.calls == []


@pytest.mark.parametrize("how", ["no TEST line", "no last parents", "other parents", "other flags"])
def test_unfinished_or_other_run_is_refused(toy, how):
    p, f = toy.d / "ES_s1.log", toy.d / "ES_s1_parents/it2.npy"
    x = open(p).read()
    if how == "no TEST line":
        open(p, "w").write("".join(y for y in x.splitlines(True) if not y.startswith("TEST")))
    elif how == "no last parents":
        os.remove(f)
    elif how == "other parents":
        np.save(f, np.load(f)[::-1])
    else:
        open(p, "w").write(x.replace('"n_val": 1', '"n_val": 3', 1))
    with pytest.raises(AssertionError):
        toy.go("a")
    assert toy.calls == []


def test_es_log_line_and_saved_parents(runs):
    x = [y for y in open(runs / "ES_s0.log") if y.startswith("it ")]
    assert len(x) == 3 and all("motors reached from input: top " in y for y in x)
    z = np.load(runs / "ES_s0_ckpt.npz")
    assert int(z["it"]) == 1 and np.array_equal(z["parents"], np.load(runs / "ES_s0_parents/it1.npy"))


def test_selection_uses_the_return_only(toy, monkeypatch, tmp_path):
    fake = {0: (1.0, 0.0, 9), 1: (5.0, 5.0, 0), 2: (2.0, -50.0, 9)}         # best return is blind and unreached: still chosen
    ths = [toy.V.theta(p) for p in range(3)]

    def unit(th, sds, n, blind=True):
        r, z, m = fake[[np.array_equal(th, t) for t in ths].index(True)]
        return dict(ret=[[r]], zeroed=[[z]], N=[9], E=[9], E_in=[9], learn_fwd_dev=[1.0], reached=[m], motors=[9],
                    ch_per_motor=[0])
    monkeypatch.setattr(toy.V, "unit", unit)
    monkeypatch.setattr(sys, "argv", ["x", "--steps", "select", "--log", str(tmp_path / "s.log"), "--export", str(tmp_path / "t.npy")])
    toy.V.main()
    assert np.array_equal(np.load(tmp_path / "t.npy"), ths[1])


def test_sight_reads_saved_parents(toy, monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "argv", ["x", "--steps", "sight", "--every", "2", "--run", str(toy.d / "ES_s0.log"), "--log",
                                      str(tmp_path / "s.log")])
    toy.V.main()
    assert set(units(tmp_path / "s.log")) == {"sight_ES_s0_it0", "sight_ES_s0_it2"}


def verdicts(path, fin, ctl, blind=80, sd=3.0, stuck=0.1, cost=None):
    """Step c on made-up scores. ctl in the order of ARMS; None = exactly the final's returns. cost: {unit key: value}."""
    import tryandkeep_ww_score as Q
    log, rng, K = Q.V.S.K.Log(str(path)), np.random.default_rng(0), Q.TEST[0]

    def put(pre, mean):
        z = rng.normal(0, sd, K)
        for k in range(K):
            log.d[f"{pre}_k{k}"] = dict(ret=mean + z[k], each=[k], learn_fwd_dev=1.5, N=9, E=9, reached=1, motors=2,
                                        io_depth=float("nan"), ch_per_motor=1, ls_edges_same=0, ls_vec_same=0, ls_vec=1,
                                        stuck=stuck, path_rec=5, path_rec_same=1, path_in=5, path_in_same=1)
    put("CONTROL_blind_ref", blind)
    put("b_start", 45)
    for r in ("R0", "R1"):
        put(f"b_{r}_final", fin)
        for a, m in zip(Q.ARMS, ctl):
            put(f"CONTROL_b_{r}_{a}", fin if m is None else m)
            if m is None:
                for k in range(K):
                    log.d[f"CONTROL_b_{r}_{a}_k{k}"]["ret"] = log.d[f"b_{r}_final_k{k}"]["ret"]
        log.d[f"a_val_{r}_p0"] = dict(learn_fwd_dev=[1.5, 1.6])
    for key, v in (cost or {}).items():
        log.d[key]["learn_fwd_dev"] = v
    Q.step_c(log, [dict(name="R0"), dict(name="R1")])
    t = open(path).read()
    return ("(i) in every run: PASS" in t, "(ii) in every run: PASS" in t), t


L = (90, 90, 90, 90, 90)


@pytest.mark.parametrize("fin,ctl,want", [(120, L, (True, True)), (80, (60,) * 5, (False, True)), (55, (0,) * 5, (False, True))]
                         + [(120, tuple(None if j == q else 90 for j in range(5)), (True, False)) for q in range(5)])
def test_every_arm_must_be_beaten(tmp_path, fin, ctl, want):
    got, t = verdicts(tmp_path / "v.log", fin, ctl)
    assert got == want
    assert ("a better blind policy" in t) == (want[0] and None in ctl[:2])


def test_floor_is_a_one_sample_test_against_the_blind_reference(tmp_path):
    from scipy import stats
    import tryandkeep_ww_score as Q
    assert verdicts(tmp_path / "1", 120, L, blind=80)[0][0] and "floor max(85, mean) = 85.00" in open(tmp_path / "1").read()
    got, t = verdicts(tmp_path / "2", 120, L, blind=125)                    # blind net better than +85 raises the floor
    assert not got[0] and "floor max(85, mean) = 12" in t
    assert not verdicts(tmp_path / "3", 95, L, sd=40.0)[0][0]               # mean above the floor, but not significantly
    x = np.random.default_rng(1).normal(90, 9, 20)
    assert np.allclose(Q.ttest(x, [85.0] * 20)[1], stats.ttest_1samp(x, 85.0, alternative="greater").pvalue)


def test_layerswap_uninformative_flag(tmp_path):
    a, t = verdicts(tmp_path / "1", 120, L, stuck=0.6)
    assert t.count("uninformative") == 2 and a == (True, True)              # printed, does not change the verdict
    assert "uninformative" not in verdicts(tmp_path / "2", 120, L, stuck=0.5)[1]


@pytest.mark.parametrize("key,v,name", [("a_val_R1_p0", [1.5, 2.0], "a_val_R1_p0 development 1 (2.000)"),
                                        ("b_start_k3", 2.3, "b_start_k3 (2.300)"), ("b_R0_final_k0", 2.1, "b_R0_final_k0 (2.100)")])
def test_cost_fail_is_named_and_beside_every_verdict(tmp_path, key, v, name):
    ok = verdicts(tmp_path / "1", 120, L)[1]
    assert "COST FAIL" not in ok
    t = verdicts(tmp_path / "2", 120, L, cost={key: v})[1].splitlines()
    res = [x for x in t if x.startswith("RESULT")]
    assert len(res) == 6 and all("COST FAIL (1/" in x for x in res) and f"COST FAIL net {name}" in t


def test_replayed_input_is_the_next_episode_step_by_step(toy):
    s, V, Q = 5, toy.V, toy.Q
    seen = []

    class Spy(Q.Replay):
        def reset(self):
            seen.append([super().reset()])
            return seen[-1][0]

        def step(self, y):
            u, r, d = super().step(y)
            seen[-1].append(u)
            return u, r, d
    env, net = Q.Rec(s), V.grow(V.theta(1), 3)
    net.frozen_flag = True
    r0 = Q.C.live(net, env, 0, 3, 2)[0]
    assert r0 == Q.C.live(net, V.W.Env(s), 0, 3, 2)[0] and [len(e) for e in env.eps] == [61] * 3      # reset + 60 steps
    Q.C.live(net, Spy(s, env.eps[1:] + env.eps[:1]), 0, 3, 2)
    for e in range(3):
        assert np.array_equal(seen[e], env.eps[(e + 1) % 3]) and not np.array_equal(seen[e], env.eps[e])
    assert Q.C.live(net, Q.Replay(s, env.eps), 0, 3, 2)[0] == r0            # own tape at the right moment: same returns
    for bad in (env.eps[0][:-5], env.eps[0] + env.eps[0][:5]):              # shorter / longer donor: refused
        with pytest.raises(AssertionError, match="episode lengths differ"):
            Q.C.live(net, Q.Replay(s, [bad] * 3), 0, 3, 2)


def test_stuck_share_counts_path_synapses_only(toy):
    Q = toy.Q
    net = G.Net(toy.V.CFG, 0)
    A = np.flatnonzero(net.alive)
    col = net.pos[A, 1]
    i0, i1 = A[col == 0][:2]
    h0, h1, h2 = A[col == net.cfg.in_cols][:3]
    m = A[col == net.cfg.W - 1]
    net.src[:], net.w[:], net.wu[:] = net.cap, 0.0, 0.0
    net.wu[i0, net._in_mask(i0)[:3]], net.wu[i1, net._in_mask(i1)[:2]] = 1.0, 2.0
    net.src[h0, 0], net.src[h1, 0], net.src[m[0], 0], net.src[m[1], 0] = i0, i1, h0, h1
    net.src[h2, 0] = h0                                                      # reads the input but reaches no motor: not on a path
    old = net.src.copy(), net.wu.copy(), *Q.depths(net, m)
    q = Q.stuck_share(net, *old)
    assert (q["path_rec"], q["path_rec_same"], q["path_in"], q["path_in_same"], q["stuck"]) == (4, 4, 5, 5, 1.0)
    net.src[h0, 0], net.src[h1, 0] = i1, i0
    assert Q.stuck_share(net, *old)["stuck"] == 7 / 9
    net.wu[[i0, i1]] = net.wu[[i1, i0]]
    assert Q.stuck_share(net, *old)["stuck"] == 2 / 9
    net.wu[:] = 0.0
    assert Q.stuck_share(net, net.src, net.wu, *Q.depths(net, m))["stuck"] == 1.0          # no input -> motor path at all


def test_seed_streams_are_disjoint():
    import tryandkeep_ww as V
    import tryandkeep_ww_score as Q
    s = [x for st, n in ((V.SEL_STREAM, V.SEL[0]), (V.NOISE_STREAM, V.NOISE[0]), (V.SIGHT_STREAM, V.SIGHT[0]),
                         (Q.VAL_STREAM, Q.VAL[0]), (Q.TEST_STREAM, Q.TEST[0])) for x in V.seeds(st, n)]
    s += [ep_seed(sd, it, 1000 + k) for sd in range(4) for it in range(40) for k in range(8)]
    assert len(set(s)) == len(s)


def test_game_gene_runs_with_range(tmp_path, monkeypatch):
    """Waterworld ES with evolved games: scored in the decoded game, reach twin and repairs printed."""
    import train_devnet as D
    from evo_devo_net.devnet import closed as C
    V, Q = patch(monkeypatch)
    monkeypatch.setattr(C, "N_TEST", 1)
    monkeypatch.setattr(V, "CFG", dataclasses.replace(V.CFG, K=50))
    old = V.theta(1)
    np.save(tmp_path / "s_theta.npy", old)
    blind = V.grow(old, 7)
    monkeypatch.setattr(Q.CT, "load_theta", lambda p: (old, p))
    monkeypatch.setattr(Q.CT, "grow", lambda p: (blind, 2))
    fl = {k: v for k, v in dataclasses.replace(Q.es_cfg(), offer_range=1).dict().items() if v != getattr(G.Cfg(), k)}
    fl.update({k: v for k, v in Q.RUN.items() if v not in ("", None)}, workers=1, init_theta=str(tmp_path / "s_theta.npy"), game_gene=1,
              gg_sigma=0.01)
    for s in (0, 1):
        fl.update(seed=s, log=str(tmp_path / f"ES_s{s}.log"))
        monkeypatch.setattr(sys, "argv", ["x"] + [z for k, v in fl.items() for z in ("--" + k.replace("_", "-"), str(v))])
        D.main()
    log = tmp_path / "score.log"
    monkeypatch.setattr(sys, "argv", ["x", "--runs", f"{tmp_path}/ES_s0.log,{tmp_path}/ES_s1.log", "--start", f"{tmp_path}/s_theta.npy",
                                      "--steps", "a,b,c", "--log", str(log)])
    try:
        Q.main()
    finally:
        V.GENE = None
    t = open(log).read()
    assert t.count("| yoked - yoked_reach ") == 2 and t.count("reach sd between HNs") == 2 and t.count("decoded game [tk8+range") == 2
    assert "yoked_reach: short repairs" in t
