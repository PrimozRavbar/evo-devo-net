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

    def go(steps):
        monkeypatch.setattr(sys, "argv", ["x", "--runs", f"{d}/ES_s0.log,{d}/ES_s1.log", "--start", f"{d}/s_theta.npy",
                                          "--steps", steps, "--log", str(log)])
        Q.main()
    return types.SimpleNamespace(V=V, Q=Q, calls=calls, go=go, d=d, log=log)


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
    assert len(te) == 3 * (1 + 2 * 5) and set(te) == {2}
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
                if a in ("zeroed", "wperm", "layerswap"):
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


@pytest.mark.parametrize("fin,ctl,want", [(120, (90, 90, 90, 90), (True, True)), (80, (60, 60, 60, 60), (False, True)),
                                          (120, (120, 90, 90, 90), (True, False)), (55, (0, 0, 0, 0), (False, True)),
                                          (120, (90, 90, 90, 120), (True, False))])
def test_verdicts(tmp_path, fin, ctl, want):
    import tryandkeep_ww_score as Q
    log, rng = Q.V.S.K.Log(str(tmp_path / "v.log")), np.random.default_rng(0)

    def put(pre, mean):
        for k in range(Q.TEST[0]):
            log.d[f"{pre}_k{k}"] = dict(ret=mean + rng.normal(0, 3), each=[0], learn_fwd_dev=1.5, N=9, E=9, reached=1, motors=2,
                                        io_depth=float("nan"), ch_per_motor=1, ls_edges_same=0, ls_vec_same=0, ls_vec=1)
    put("b_start", 45)
    for r in ("R0", "R1"):
        put(f"b_{r}_final", fin)
        for a, m in zip(Q.ARMS, ctl):
            put(f"CONTROL_b_{r}_{a}", m)
    if ctl[0] == fin:                                                       # an input-blind net: exactly the same returns
        for r in ("R0", "R1"):
            for k in range(Q.TEST[0]):
                log.d[f"CONTROL_b_{r}_zeroed_k{k}"]["ret"] = log.d[f"b_{r}_final_k{k}"]["ret"]
    Q.step_c(log, [dict(name="R0"), dict(name="R1")])
    t = open(tmp_path / "v.log").read()
    assert ("(i) in every run: PASS" in t, "(ii) in every run: PASS" in t) == want


def test_seed_streams_are_disjoint():
    import tryandkeep_ww as V
    import tryandkeep_ww_score as Q
    s = [x for st, n in ((V.SEL_STREAM, V.SEL[0]), (V.NOISE_STREAM, V.NOISE[0]), (V.SIGHT_STREAM, V.SIGHT[0]),
                         (Q.VAL_STREAM, Q.VAL[0]), (Q.TEST_STREAM, Q.TEST[0])) for x in V.seeds(st, n)]
    s += [ep_seed(sd, it, 1000 + k) for sd in range(4) for it in range(40) for k in range(8)]
    assert len(set(s)) == len(s)
