"""scripts/tryandkeep_score.py (RULE v2) on toy genomes and toy ES runs. The real TEST split is never opened here."""
import json
import os
import shutil
import sys
import types

import numpy as np
import pytest

from evo_devo_net.devnet import game as G
from evo_devo_net.tasks2 import gsc as GS
from evo_devo_net.tasks2 import shd as SH

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, ROOT)
pytestmark = pytest.mark.skipif(not os.path.exists(os.path.join(GS.DIR, "gsc_mel40_test_y.npy")), reason="data missing")
CFG = G.Cfg(task="shd", H=8, W=8, K=50, T_d=600, hidden=8, syn_head=1, in_vec=1, in_layout="group", in_C=5, in_cols=4,
            protect_io=1, offer=8, offer_tk=8, tk_every=8)


def patch(mp):
    """Tiny constants; evaluate_ds never opens TEST: a TEST request is recorded and answered from the val pool."""
    import tryandkeep_score as Q
    import tryandkeep_speech as K
    ev, calls = SH.evaluate_ds, []

    def spy(ds, q, seed, test=True, n_fit=None, n_val=None, chunk=500):
        calls.append((bool(test), os.path.exists(spy.log) and open(spy.log).read().count('"key": "a_final_')))
        r = ev(ds, q, seed, False, 60, 40)
        return dict(r, acc_test=r["acc_val"]) if test else r
    spy.log = "/nonexistent"
    mp.setattr(SH, "evaluate_ds", spy)
    mp.setattr(K, "CFG", CFG)
    mp.setattr(Q, "RUN", dict(Q.RUN, pairs=1, ga_mu=2, iters=3))
    mp.setattr(Q, "N_VAL_SEEDS", 2)
    mp.setattr(Q, "N_TEST_SEEDS", 3)
    return Q, K, calls, spy


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    """Two finished toy ES runs through train_devnet.py."""
    d = tmp_path_factory.mktemp("es")
    with pytest.MonkeyPatch.context() as mp:
        Q, K, _, _ = patch(mp)
        import train_devnet as D
        np.save(d / "s_theta.npy", K.theta(1)[0])
        fl = {k: v for k, v in Q.es_cfg().dict().items() if v != getattr(G.Cfg(), k)}
        fl.update({k: v for k, v in Q.RUN.items() if v not in ("", None)}, workers=1, init_theta=str(d / "s_theta.npy"))
        for s in (0, 1):
            fl.update(seed=s, log=str(d / f"ES_s{s}.log"))
            mp.setattr(sys, "argv", ["x"] + [z for k, v in fl.items() for z in ("--" + k.replace("_", "-"), str(v))])
            D.main()
    return d


@pytest.fixture
def toy(runs, tmp_path, monkeypatch):
    for f in os.listdir(runs):
        shutil.copy(runs / f, tmp_path / f)
    Q, K, calls, spy = patch(monkeypatch)
    spy.log = str(tmp_path / "score.log")

    def go(steps, log="score.log"):
        monkeypatch.setattr(sys, "argv", ["x", "--runs", f"{tmp_path}/ES_s0.log,{tmp_path}/ES_s1.log", "--start",
                                          f"{tmp_path}/s_theta.npy", "--steps", steps, "--log", str(tmp_path / log)])
        Q.main()
    return types.SimpleNamespace(Q=Q, K=K, calls=calls, go=go, d=tmp_path, log=tmp_path / "score.log")


def units(p):
    return {(v := json.loads(x[5:]))["key"]: v for x in open(p) if x.startswith("DATA ")}


def test_no_test_read_before_step_a_is_logged_then_full_run_and_resume(toy):
    es0 = {f: open(toy.d / f, "rb").read() for f in os.listdir(toy.d)}
    with pytest.raises(AssertionError, match="TEST refused"):
        toy.go("b")
    assert toy.calls == []
    toy.go("a")
    assert toy.calls and not any(t for t, _ in toy.calls)                # step a: no TEST
    n_a = len(toy.calls)
    assert n_a == 2 * (4 * 2 + 2 * 2)                                    # 2 runs x (replay 4 cands x 2 + 2 parents x 2 seeds)
    a_txt = open(toy.log).read()
    # one run's choice missing: TEST still refused, also when a unit is called directly
    open(toy.log, "w").writelines(x for x in a_txt.splitlines(True) if '"a_final_ES_s1"' not in x)
    toy.calls.clear()
    with pytest.raises(AssertionError, match="TEST refused"):
        toy.go("b")
    with pytest.raises(AssertionError, match="TEST refused"):
        toy.Q.test_unit(toy.K.K.Log(str(toy.log)), [dict(name="ES_s0"), dict(name="ES_s1")], toy.K.theta(1)[0], 5, 0)
    assert toy.calls == []
    toy.go("a,b,c")
    te = [n for t, n in toy.calls if t]
    assert len(te) == 3 * (1 + 2 * 4) and set(te) == {2}                 # every TEST call saw both choices in the log
    u = units(toy.log)
    assert all(k.startswith(("b_", "CONTROL_b_")) for k, v in u.items() if "acc_test" in v)
    for k in range(3):
        for r in ("ES_s0", "ES_s1"):
            f = u[f"b_{r}_final_k{k}"]
            for a in toy.Q.ARMS:
                c = u[f"CONTROL_b_{r}_{a}_k{k}"]
                assert (c["N"], c["E"], c["E_in"], c["learn_fwd_dev"]) == (f["N"], f["E"], f["E_in"], f["learn_fwd_dev"])
            w = u[f"CONTROL_b_{r}_wperm_k{k}"]
            assert 0 <= w["wperm_cannot"] <= w["wperm_unchanged"] <= w["N"]
            assert {"absw_rec", "absw_in", "pos_in", "nbr_corr_in", "spec_rad", "acc_test"} <= set(f)
    for r in ("ES_s0", "ES_s1"):
        m = [np.mean([u[f"a_val_{r}_p{i}_k{k}"]["acc_val"] for k in range(2)]) for i in range(2)]
        assert u[f"a_final_{r}"]["parent"] == int(np.argmax(m)) and u[f"a_final_{r}"]["val_mean"] == m
    txt = open(toy.log).read()
    assert txt.count("(i) final - start") == 2 and txt.count("RESULT OVERALL") == 2 and "shared by all runs" in txt
    toy.calls.clear()
    toy.go("a,b,c")                                                      # resume: nothing recomputed
    assert toy.calls == []
    assert all(open(toy.d / f, "rb").read() == v for f, v in es0.items())   # ES files untouched


def test_parents_are_those_after_the_last_iteration(toy):
    """Independent check: an ES run one iteration longer checkpoints exactly the parents step a rebuilds."""
    import train_devnet as D
    r = toy.Q.read_run(str(toy.d / "ES_s0.log"), "s_theta.npy")
    got = toy.Q.last_parents(toy.K.K.Log(str(toy.log)), r)
    assert np.array_equal(got[0], np.load(toy.d / "ES_s0_theta.npy")) and len(got) == 2
    shutil.copy(toy.d / "ES_s0_ckpt.npz", toy.d / "L_ckpt.npz")
    fl = {k: v for k, v in toy.Q.es_cfg().dict().items() if v != getattr(G.Cfg(), k)}
    fl.update({k: v for k, v in toy.Q.RUN.items() if v not in ("", None)}, iters=4, workers=1, seed=0, log=str(toy.d / "L.log"))
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(sys, "argv", ["x"] + [z for k, v in fl.items() for z in ("--" + k.replace("_", "-"), str(v))])
        D.main()
    z = np.load(toy.d / "L_ckpt.npz")
    assert int(z["it"]) == 2 and np.array_equal(z["parents"], np.array(got))


@pytest.mark.parametrize("how", ["no TEST line", "no theta", "old checkpoint", "other flags", "other start"])
def test_unfinished_or_other_run_is_refused(toy, how):
    p = toy.d / "ES_s1.log"
    x = open(p).read()
    if how == "no TEST line":
        open(p, "w").write("".join(y for y in x.splitlines(True) if not y.startswith("TEST")))
    elif how == "no theta":
        os.remove(toy.d / "ES_s1_theta.npy")
    elif how == "old checkpoint":
        z = dict(np.load(toy.d / "ES_s1_ckpt.npz"))
        np.savez(toy.d / "ES_s1_ckpt.npz", **{**z, "it": 0})
    elif how == "other flags":
        open(p, "w").write(x.replace('"sigma": 0.05', '"sigma": 0.1', 1))
    else:
        open(p, "w").write(x.replace("s_theta.npy", "z_theta.npy"))
    with pytest.raises(AssertionError):
        toy.go("a")
    assert toy.calls == [] and not toy.log.exists()


def test_tampered_replay_is_refused(toy):
    p = toy.d / "ES_s0.log"
    x = open(p).read()
    i = x.index("it 2 top_parent acc_val ") + len("it 2 top_parent acc_val ")
    open(p, "w").write(x[:i] + "9.9999" + x[i + 6:])
    with pytest.raises(AssertionError, match="replay differs"):
        toy.go("a")


def test_ttest_and_verdicts(tmp_path, monkeypatch):
    import tryandkeep_score as Q
    from scipy import stats
    rng = np.random.default_rng(0)
    a, b = rng.normal(0.02, 0.03, 10), rng.normal(0, 0.03, 10)
    assert np.allclose(Q.ttest(a, b), (np.mean(a - b), stats.ttest_rel(a, b, alternative="greater").pvalue))
    assert Q.ttest(a, a) == (0.0, 1.0)

    def verdict(name, fin, ctl):
        """fin[r], ctl[r][arm] = offsets over the start scores of the two runs."""
        log = Q.S.K.Log(str(tmp_path / name))
        st, nz = 0.5 + rng.normal(0, 0.02, 10), rng.normal(0, 0.004, (99, 10))
        put = lambda pre, v: log.d.update({f"{pre}_k{k}": dict(acc_test=float(v[k]), learn_fwd_dev=1.5, N=9)  # noqa: E731
                                           for k in range(10)})
        put("b_start", st)
        for r in range(2):
            put(f"b_R{r}_final", st + fin[r] + nz[r])
            for j, arm in enumerate(Q.ARMS):
                put(f"CONTROL_b_R{r}_{arm}", st + ctl[r][j] + nz[10 + 3 * r + j])
        Q.step_c(log, [dict(name="R0"), dict(name="R1")])
        t = open(tmp_path / name).read()
        return ["(i) genome improved, in every run: PASS" in t, "(ii) above every control, in every run: PASS" in t,
                "individual synapse choices matter" in t and "NOT that" not in t, t]
    lo = (0.0, 0.0, 0.0)
    assert verdict("1", (0.06, 0.06), (lo, lo))[:3] == [True, True, True]
    assert verdict("2", (0.06, 0.0), (lo, lo))[:3] == [False, False, False]       # one run fails
    v = verdict("3", (0.06, 0.06), ((0.0, 0.06, 0.0), (0.0, 0.06, 0.0)))          # wperm as good
    assert v[:3] == [True, False, False] and "NOT that" in v[3]
    assert verdict("4", (0.012, 0.012), ((-.05,) * 3,) * 2)[:3] == [False, True, False]   # significant but < 0.02


def test_seeds_are_fresh_and_distinct():
    import tryandkeep_score as Q
    s = Q.val_seeds() + Q.test_seeds()
    assert len(set(s)) == 18 and Q.val_seeds() == Q.val_seeds()
    es = {Q.ep_seed(sd, it, 1000 + k) for sd in range(4) for it in range(30) for k in range(2)}
    assert not es & set(s) and not {G.data_seeds(x)[0] for x in es} & {G.data_seeds(x)[0] for x in s}


def test_offer_range_is_read_from_the_logs(tmp_path, monkeypatch):
    """Runs of game CHOOSE RANGE from an older start genome: scored with their logged flag, one more CONTROL arm, no verdict of it."""
    import dataclasses
    import train_devnet as D
    Q, K, calls, spy = patch(monkeypatch)
    spy.log = str(tmp_path / "score.log")
    np.save(tmp_path / "s_theta.npy", K.theta(1)[0])
    for s, rg in ((0, 1), (1, 1), (2, 0)):
        fl = {k: v for k, v in dataclasses.replace(Q.es_cfg(), offer_range=rg).dict().items() if v != getattr(G.Cfg(), k)}
        fl.update({k: v for k, v in Q.RUN.items() if v not in ("", None)}, workers=1, seed=s, init_theta=str(tmp_path / "s_theta.npy"),
                  log=str(tmp_path / f"ES_s{s}.log"))
        monkeypatch.setattr(sys, "argv", ["x"] + [z for k, v in fl.items() for z in ("--" + k.replace("_", "-"), str(v))])
        D.main()

    def go(steps, a, b):
        monkeypatch.setattr(sys, "argv", ["x", "--runs", f"{tmp_path}/ES_s{a}.log,{tmp_path}/ES_s{b}.log", "--start",
                                          f"{tmp_path}/s_theta.npy", "--steps", steps, "--log", spy.log])
        Q.main()
    calls.clear()
    with pytest.raises(AssertionError, match="different --offer-range"):
        go("a", 0, 2)
    p = tmp_path / "ES_s2.log"
    x = open(p).read()
    open(p, "w").write(x.replace('"offer_range": 0, ', ""))
    assert '"offer_range"' not in open(p).read() and Q.logged_range([str(p)]) == 0 and calls == []
    go("a,b,c", 0, 1)
    assert Q.S.CFG.offer_range == 1
    u, t = units(spy.log), open(spy.log).read()
    assert len(u["a_final_ES_s0"]["theta"]) == 334
    for k in range(3):
        f, c, y = (u[z.format(k)] for z in ("b_ES_s0_final_k{}", "CONTROL_b_ES_s0_yoked_reach_k{}", "CONTROL_b_ES_s0_yoked_k{}"))
        assert (c["N"], c["E"], c["E_in"]) == (f["N"], f["E"], f["E_in"]) == (y["N"], y["E"], y["E_in"])
        assert y["made"] == c["made"] >= y["short"] >= 0 and f["reach_rounds"] > 0 and f["reach_sd"] == y["reach_sd"]
    assert t.count("| yoked - yoked_reach ") == 2 and t.count("reach sd between HNs") == 2 and "yoked: short repairs " in t and "(ii) final above yoked, wperm and inswap" in t


@pytest.mark.parametrize("off", [False, True])
def test_game_gene_runs_are_scored_in_their_decoded_game(tmp_path, monkeypatch, off):
    """Two tasks in the ES, scored on GSC. off: finals whose evolved game has no try-and-keep, so no yoked twin."""
    import dataclasses
    import train_devnet as D
    from evo_devo_net.devnet import gamegene as GG
    Q, K, calls, spy = patch(monkeypatch)
    monkeypatch.setenv("SEQCLS_ANY_PROTOCOL", "1")
    spy.log = str(tmp_path / "score.log")
    b = dataclasses.replace(Q.es_cfg(), look=1, tasks="shd,gsc")
    gs, old = GG.GeneSpace(b), K.theta(1)[0]
    g = gs.lift(old, GG.encode({**GG.base_values(b), "tk": 0, "model": "plain"})) if off else old
    np.save(tmp_path / "s_theta.npy", g)
    for s in (0, 1):
        fl = {k: v for k, v in b.dict().items() if v != getattr(G.Cfg(), k)}
        fl.update({k: v for k, v in Q.RUN.items() if v not in ("", None)}, workers=1, seed=s, init_theta=str(tmp_path / "s_theta.npy"),
                  game_gene=1, gg_sigma=0.01, max_learn=0.9 if off else 2.0, log=str(tmp_path / f"ES_s{s}.log"))
        monkeypatch.setattr(sys, "argv", ["x"] + [z for k, v in fl.items() for z in ("--" + k.replace("_", "-"), str(v))])
        D.main()
    monkeypatch.setattr(sys, "argv", ["x", "--runs", f"{tmp_path}/ES_s0.log,{tmp_path}/ES_s1.log", "--start", f"{tmp_path}/s_theta.npy",
                                      "--steps", "a,b,c", "--log", spy.log])
    keep = Q.GENE, dict(Q.GENE_ES)
    try:
        Q.main()                                                          # step a replays the last iteration: same scores as the ES log
        th = np.array(units(spy.log)["a_final_ES_s0"]["theta"])
        c = Q.play_cfg(th)[1]
        assert (c.task, c.look, c.offer_tk) == (("gsc", 0, 0) if off else ("gsc", 1, 8)) and th.size == gs.P
    finally:
        Q.GENE = keep[0]
        Q.GENE_ES.clear()
        Q.GENE_ES.update(keep[1])
    u, t = units(spy.log), open(spy.log).read()
    assert t.count("decoded game [" + ("plain" if off else "tk8+look ")) == 2 and ("it has no yoked twin" in t) == off
    f, y = u["b_ES_s0_final_k0"], u["CONTROL_b_ES_s0_yoked_k0"]
    assert (f["N"], f["E"]) == (y["N"], y["E"]) and np.isnan(y["acc_test"]) == off and np.isnan(u["CONTROL_b_ES_s0_yoked_reach_k0"]["acc_test"])
    assert np.isfinite(u["CONTROL_b_ES_s0_inswap_k0"]["acc_test"])
    if off:
        assert "(ii) above every control, in every run: FAIL" in t
