"""scripts/look_score.py on toy ES runs of both games. The real TEST split is never opened (tests/test_tryandkeep_score.py patch)."""
import json
import os
import sys

import numpy as np
import pytest

from evo_devo_net.devnet import game as G
from evo_devo_net.devnet import look as LK
from evo_devo_net.tasks2 import gsc as GS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "scripts"), ROOT, os.path.dirname(os.path.abspath(__file__))]
from test_tryandkeep_score import patch, units  # noqa: E402

pytestmark = pytest.mark.skipif(not os.path.exists(os.path.join(GS.DIR, "gsc_mel40_test_y.npy")), reason="data missing")


def train(d, seeds=(2, 3)):
    """Finished toy runs of both games through train_devnet.py."""
    import look_score as L
    import train_devnet as D
    with pytest.MonkeyPatch.context() as mp:
        Q, K, _, _ = patch(mp)
        np.save(d / "s_theta.npy", K.theta(1)[0])
        for look in (1, 0):
            with L.game(look):
                fl = {k: v for k, v in Q.es_cfg().dict().items() if v != getattr(G.Cfg(), k)}
            fl.update({k: v for k, v in Q.RUN.items() if v not in ("", None)}, workers=1, init_theta=str(d / "s_theta.npy"))
            for s in seeds:
                fl.update(seed=s, log=str(d / f"ES_{'look' if look else 'long'}_s{s}.log"))
                mp.setattr(sys, "argv", ["x"] + [z for k, v in fl.items() for z in ("--" + k.replace("_", "-"), str(v))])
                D.main()


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    d = tmp_path_factory.mktemp("es")
    train(d)
    return d


@pytest.fixture
def toy(runs, tmp_path, monkeypatch):
    import look_score as L
    Q, K, calls, spy = patch(monkeypatch)
    spy.log = str(tmp_path / "score.log")
    p = lambda g: ",".join(str(runs / f"ES_{g}_s{s}.log") for s in (2, 3))  # noqa: E731

    def go(steps, look=p("look"), long=p("long")):
        monkeypatch.setattr(sys, "argv", ["x", "--look", look, "--long", long, "--start", str(runs / "s_theta.npy"), "--iters", "3",
                                          "--steps", steps, "--log", spy.log])
        L.main()
    return dict(L=L, Q=Q, K=K, calls=calls, go=go, log=spy.log, p=p)


def test_full_run_both_games_test_only_after_all_choices(toy):
    L, Q, K, calls, go, path = (toy[k] for k in ("L", "Q", "K", "calls", "go", "log"))
    cfg, run = K.CFG, dict(Q.RUN)
    with pytest.raises(AssertionError, match="TEST refused"):
        go("b")
    assert calls == []
    go("a")
    assert calls and not any(t for t, _ in calls)
    txt = open(path).read()
    for name in ("ES_look_s3", "ES_long_s3"):                              # one choice of EITHER game missing: refused
        open(path, "w").writelines(x for x in txt.splitlines(True) if f'"a_final_{name}"' not in x)
        calls.clear()
        with pytest.raises(AssertionError, match="TEST refused"):
            go("b")
        assert calls == []
    go("a,b,c")
    te = [n for t, n in calls if t]
    assert len(te) == 3 * (2 * (1 + 2 + 3) + 2 * (1 + 3)) and set(te) == {4}
    assert K.CFG == cfg and Q.RUN == run                                   # the shared modules are as before
    u = units(path)
    for g in ("look", "long"):
        for s in (2, 3):
            n = f"ES_{g}_s{s}"
            assert len(u[f"a_final_{n}"]["theta"]) == (348 if g == "look" else 325)
            for k in range(3):
                f = u[f"b_{n}_final_k{k}"]
                assert ("look" in f) == (g == "look")
                c = u[f"CONTROL_b_{n}_sparse_k{k}"]
                assert (c["N"], c["E"], c["E_in"]) == (f["N"], f["E"], f["E_in"])
                assert c["setting"] == int(np.argmax(c["val_each"])) and c["acc_val_full"] == max(c["val_each"])
                for a in L.ARMS if g == "look" else ():
                    c = u[f"CONTROL_b_{n}_{a}_k{k}"]
                    assert 0 <= c["m_changed"] <= c["look"]["looks"] and 0 <= c["hn_cannot"] <= c["N"]
    assert not any("long" in k and ("mperm" in k or "mzero" in k) for k in u)
    out = open(path).read()
    assert out.count("RESULT (") == 3 and out.count("look intervals 1/2/4/8/16") == 2 and out.count("HNs mperm cannot change") == 2
    calls.clear()
    go("a,b,c")
    assert calls == []


def test_look_nets_equal_a_direct_development(toy):
    """The scored look net is the ES episode's net: same seed, same flags -> same N, E, cost."""
    from evo_devo_net.tasks2 import gsc as M
    L, Q = toy["L"], toy["Q"]
    with L.game(1):
        th = G.spec_for(Q.es_cfg()).init(1)
        net, c = Q.grow(th, 77), Q.es_cfg()
        r = G.episode_seqcls(th, G.spec_for(c), c, 77)
    assert net.lk and (net.N, net.edges(), LK.stats(net)) == (r["N"], r["E"], r["look"])
    assert net.cnt["obs"] + net.cnt["pol"] == r["learn"] and M.NCLS


@pytest.mark.parametrize("how", ["look as long", "long as look", "other flags", "seeds"])
def test_wrong_runs_are_refused(toy, how):
    p = toy["p"]
    kw = {"look as long": dict(long=p("look")), "long as look": dict(look=p("long")), "seeds": dict(long=p("long").split(",")[0]),
          "other flags": {}}[how]
    if how == "other flags":
        toy["Q"].RUN["pairs"] = 2
    with pytest.raises(AssertionError):
        toy["go"]("a", **kw)
    assert toy["calls"] == []


def test_welch_and_paired_bounds():
    import look_score as L
    from scipy import stats
    x, y = [0.52, 0.55, 0.49, 0.53], [0.50, 0.57, 0.51, 0.56]
    for paired in (False, True):
        d, lo, hi = L.bounds(x, y, paired)
        r = stats.ttest_rel(x, y) if paired else stats.ttest_ind(x, y, equal_var=False)
        ci = r.confidence_interval(0.90)                                   # two-sided 90% = two one-sided 95% bounds
        assert np.allclose((d, lo, hi), (np.mean(x) - np.mean(y), ci.low, ci.high))
    assert L.bounds([0.5, 0.5], [0.4, 0.4]) == (pytest.approx(0.1),) * 3


@pytest.mark.parametrize("lo,hi,want", [(-0.04, 0.03, "not worse"), (-0.09, -0.01, "worse"), (-0.08, 0.02, "undecided"),
                                        (-0.05, 0.02, "undecided"), (0.01, 0.05, "not worse"), (-0.04, -0.01, "worse")])
def test_verdict_b(lo, hi, want):
    import look_score as L
    assert L.verdict_b(lo, hi) == want


def made_up(tmp_path, monkeypatch, look=0.55, long=0.55, arm=0.45, cost=None):
    import look_score as L
    monkeypatch.setattr(L.Q, "N_TEST_SEEDS", 10)
    log, rng = L.S.K.Log(str(tmp_path / "v.log")), np.random.default_rng(0)
    rs = [dict(name=f"{g}{s}", seed=s, look=int(g == "L")) for g in "LR" for s in range(4)]
    iv = dict(looks=30, checks=90, synapses=20, draws=5, hn_calls=20, iv=[0, 0, 30, 0, 0], oiv=[0, 0, 5, 0, 0], lk_fl=1.0)
    for r in rs:
        m = (look if r["look"] else long) + 0.01 * (r["seed"] - 1.5)
        for k in range(10):
            z = lambda v: dict(acc_test=v + rng.normal(0, 0.01), learn_fwd_dev=0.7 if r["look"] else 1.5, N=9, E=9, E_in=9,  # noqa: E731
                               setting=1, look=iv, m_changed=3, hn_cannot=2)
            log.d[f"b_{r['name']}_final_k{k}"] = z(m)
            log.d[f"CONTROL_b_{r['name']}_sparse_k{k}"] = z(0.5)
            for a in L.ARMS if r["look"] else ():
                log.d[f"CONTROL_b_{r['name']}_{a}_k{k}"] = z(arm if a == "mzero" or r["seed"] else m if arm is None else arm)
        log.d[f"a_val_{r['name']}_p0_k0"] = dict(learn_fwd_dev=0.7 if r["look"] else 1.5)
    for k, v in (cost or {}).items():
        log.d[k]["learn_fwd_dev"] = v
    L.step_c(log, rs)
    return open(tmp_path / "v.log").read()


def test_verdict_lines(tmp_path, monkeypatch):
    t = made_up(tmp_path, monkeypatch)
    assert "(a) COST learn/fwd_dev < 1 for every scored look net (44, step a included): OK" in t
    assert "-> not worse" in t and "in every look run: YES (4/4)" in t and "less': allowed" in t
    assert "looks/synapse 1.50" in t and "HNs mperm cannot change (never two synapses of a kind at a look) 20/90" in t


def test_cost_offenders_are_named_and_block_the_claim(tmp_path, monkeypatch):
    t = made_up(tmp_path, monkeypatch, cost={"a_val_L2_p0_k0": 1.0, "b_L1_final_k3": 1.2, "b_R1_final_k3": 1.9})
    assert "COST FAIL net a_val_L2_p0_k0 (1.000)" in t and "COST FAIL net b_L1_final_k3 (1.200)" in t and "net b_R" not in t
    assert "FAIL (2)" in t and "NOT allowed" in t


def test_worse_and_no_memory(tmp_path, monkeypatch):
    t = made_up(tmp_path, monkeypatch, look=0.45, arm=0.45)
    assert "-> worse" in t and "NOT allowed" in t and "in every look run: NO" in t


def test_existing_scorer_file_and_output_untouched(toy, tmp_path):
    """look_score leaves tryandkeep_score.py as it was: same file, and the same step-a log before and after its use."""
    import subprocess
    r = subprocess.run(["git", "diff", "--quiet", "eee591c", "--", "scripts/tryandkeep_score.py", "scripts/tryandkeep_ww_score.py",
                        "scripts/sparse_random_control.py"], cwd=ROOT)
    assert r.returncode in (0, 128)                                        # 128: history not available
    L, Q, logs = toy["L"], toy["Q"], []
    run = [Q.read_run(toy["p"]("long").split(",")[0], "s_theta.npy")]
    for j in range(2):
        log = Q.S.K.Log(str(tmp_path / f"o{j}.log"))
        Q.step_a(log, run)
        logs.append([{k: v for k, v in x.items() if k != "sec"} for x in log.d.values()])
        with L.game(1, "mzero", 7):
            assert Q.S.CFG.look == 1 and Q.RUN["iters"] == 7
    assert logs[0] == logs[1] and json.dumps(logs[0])
