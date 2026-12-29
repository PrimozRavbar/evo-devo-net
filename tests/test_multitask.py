"""--xt-rank and scripts/multitask_score.py."""
import dataclasses
import json
import os
import re
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
import multitask_score as MS  # noqa: E402
import tryandkeep_speech as S  # noqa: E402
from evo_devo_net.devnet import closed as C  # noqa: E402
from evo_devo_net.devnet import game as G  # noqa: E402
from evo_devo_net.devnet import gamegene as GG  # noqa: E402
from evo_devo_net.devnet import xtask as XE  # noqa: E402
from evo_devo_net.tasks2 import gsc as GS  # noqa: E402
from evo_devo_net.tasks2 import seqcls as SQ  # noqa: E402
from evo_devo_net.tasks2 import xtask as XT  # noqa: E402

XS = "cheetah_fb,gsc_g1"


def test_rank_score_on_a_toy_population():
    def pop(A, B):                                          # A, B: candidates x seeds
        return [dict(members=["a", "b"], raw_a=float(A[j][k]), raw_b=float(B[j][k])) for j in range(len(A)) for k in range(2)]
    A = [[0, 5], [0, 1], [7, 1], [9, 1]]
    B = [[.1, .4], [.2, .3], [.3, .2], [.4, .1]]
    a0, a1 = np.array([.5, .5, 2, 3]) / 3 - .5, np.array([3, 1, 1, 1]) / 3 - .5
    b0, b1 = np.arange(4) / 3 - .5, np.arange(4)[::-1] / 3 - .5
    want = (a0 + a1 + b0 + b1) / 4
    got = XE.rank_scores(pop(A, B), 4)
    assert np.allclose(got, want) and abs(got.sum()) < 1e-12
    assert np.allclose(XE.rank_scores(pop(np.exp(np.array(A)) * 1e3 - 5, B), 4), want)          # only the order inside a member counts
    s = GG.eligible_scores(got, [1, 1, 1, 2.5], 2.0)
    assert np.argmin(s) == 3 and np.array_equal(s[:3], got[:3])


def test_dead_band_and_unequal_seeds():
    """2 candidates' worth of jitter counts as standing still, on locomotion only; each member counts once whatever its seeds."""
    def r(ms, **raw):
        return dict(members=list(ms), **{f"raw_{k}": v for k, v in raw.items()})
    A, B = "cheetah_fb", "gsc_g1"
    run = [[0.05, 3, 3, 3], [-0.1, 2, 2, 2], [0.11, 1, 1, 1]]                                    # locomotion, 4 evaluations
    sp = [[.50, .1], [.55, .2], [.45, .3]]                                                       # speech, 2
    res = [r((A, B), cheetah_fb=run[j][k], gsc_g1=sp[j][k]) if k < 2 else r((A,), cheetah_fb=run[j][k]) for j in range(3) for k in range(4)]
    loco = np.mean([[-.25, -.25, .5]] + [[.5, 0, -.5]] * 3, 0)                                   # 0.05 and -0.1 tie at 0, 0.11 does not
    speech = np.mean([[0, .5, -.5], [-.5, 0, .5]], 0)
    assert np.allclose(XE.rank_scores(res, 3, 0.1), (loco + speech) / 2)
    loco0 = np.mean([[0, -.5, .5]] + [[.5, 0, -.5]] * 3, 0)
    assert np.allclose(XE.rank_scores(res, 3), (loco0 + speech) / 2) and res[0]["raw_cheetah_fb"] == 0.05
    same = [r((B,), gsc_g1=x) for x in (0.01, 0.02)]
    assert XE.rank_scores(same, 2, 0.1).tolist() == [-.5, .5]                                    # no dead band on speech
    assert XE.plan("cheetah_fb,gsc_g1,walker_fb", 2, 4) == [("cheetah_fb", "gsc_g1", "walker_fb")] * 2 + [("cheetah_fb", "walker_fb")] * 2
    by = [dict(learn_by_task=dict(a=(1, 1), b=(1, 4))), dict(learn_by_task=dict(a=(3, 1)))]
    assert GG.worst_ratio(by) == 2.0 and GG.worst_ratio(by[::-1]) == 2.0


def test_unset_refs_are_fine_with_ranks_but_held_out_tasks_are_not(monkeypatch, tmp_path):
    import train_devnet as D
    assert XT.check_es(XS, 1) == XS.split(",")
    for t in XT.HELD_OUT:
        with pytest.raises(AssertionError, match="held out"):
            XT.check_es("cheetah_fb," + t, 1)
        monkeypatch.setattr(sys, "argv", ["x", "--task", "xtask", "--xtasks", "cheetah_fb," + t, "--xt-rank", "1", "--log", str(tmp_path / "a.log")])
        with pytest.raises(AssertionError, match="held out"):
            D.main()
    monkeypatch.setattr(sys, "argv", ["x", "--task", "cheetah_fb", "--xt-rank", "1", "--log", str(tmp_path / "a.log")])
    with pytest.raises(AssertionError, match="xt-rank"):
        D.main()


def small(monkeypatch):
    monkeypatch.setattr(C, "N_TEST", 2)
    for g in ("gsc_g1", "gsc_g5"):
        monkeypatch.setattr(SQ.module(g), "N_TEST", 60)


def es(tmp_path, monkeypatch, name, start, **kw):
    import train_devnet as D
    b = dataclasses.replace(S.CFG, task="xtask", xtasks=XS, xt_rank=1, look=1, offer_range=1, T_d=800, loco_len=40, sq_fit=600, sq_val=300)
    fl = {k: v for k, v in b.dict().items() if v != getattr(G.Cfg(), k)}
    fl.update(dict(iters=3, pairs=2, ga_mu=2, eval_seeds=1, xt_loco_seeds=2, xt_dead=0.1, workers=1, seed=0, init_theta=start, log=str(tmp_path / f"{name}.log")), **kw)
    monkeypatch.setattr(sys, "argv", ["x"] + [z for k, v in fl.items() for z in ("--" + k.replace("_", "-"), str(v))])
    D.main()
    return b, open(tmp_path / f"{name}.log").read()


@pytest.mark.skipif(not GS.WORDS, reason="no GSC data")
def test_es_resume_and_final_scores(monkeypatch, tmp_path):
    small(monkeypatch)
    b0 = dataclasses.replace(S.CFG, look=1, offer_range=1)
    start = str(tmp_path / "start.npy")
    np.save(start, 3 * G.spec_for(b0).init(1))
    base, t = es(tmp_path, monkeypatch, "G", start, game_gene=1, gg_sigma=0.05)
    assert "evaluations per candidate and iteration: cheetah_fb,gsc_g1 | cheetah_fb" in t
    its = [x for x in t.splitlines() if x.startswith("it ")]
    assert len(its) == 3 and all("rank_score" in x and "raw per candidate" in x and "cum ES flops" in x and " s nan" not in x for x in its)
    # the top parent of an iteration is the first candidate: its raw scores are logged twice
    raw = re.search(r"raw per candidate cheetah_fb \[(\S+)", its[1])[1]
    assert float(re.search(r"top cheetah_fb raw (\S+)", its[1])[1]) == pytest.approx(float(raw), abs=1e-3)
    # resume: 2 iterations, then on to 3 = the uninterrupted run
    es(tmp_path, monkeypatch, "H", start, game_gene=1, gg_sigma=0.05, iters=2)
    _, r = es(tmp_path, monkeypatch, "H", start, game_gene=1, gg_sigma=0.05, resume=1)
    assert "resume from" in r and np.array_equal(np.load(tmp_path / "G_theta.npy"), np.load(tmp_path / "H_theta.npy"))
    cut = lambda x: re.sub(r"\| \d+s", "", x)  # noqa: E731
    assert cut(its[2]) == cut([x for x in r.splitlines() if x.startswith("it 2 ")][-1])
    es(tmp_path, monkeypatch, "F", start)                                                   # CONTROL arm F: fixed game
    assert MS.read_run(f"{tmp_path}/G.log")[1] == base == MS.read_run(f"{tmp_path}/F.log")[1]
    # final scores
    monkeypatch.setattr(MS, "DEV", 2)
    monkeypatch.setattr(MS, "EPS", 2)
    monkeypatch.setattr(XT, "HELD_OUT", ("gsc_g5", "ant_fb"))
    log = tmp_path / "score.log"
    monkeypatch.setattr(sys, "argv", ["x", "--runs", f"{tmp_path}/G.log,{tmp_path}/F.log", "--start", start, "--log", str(log)])
    MS.main()
    t = open(log).read()
    u = {d["key"]: d for d in (json.loads(x[5:]) for x in t.splitlines() if x.startswith("DATA "))}
    assert len(u) == 3 * 4 * 2 and t.count(" HELD OUT ") == 2 and t.count("CONTROL yoked +") >= 1 and "RUN F: game gene off" in t
    assert "  start: N mean " in t and "| ES ops total 0 (no ES)" in t and "  F: N mean " in t and "| grid 16x16 | active P 357 |" in t
    assert "GENOME F: active P 357" in t and "GENOME G: active P" in t
    # grown = the ES episode with the same seed (locomotion: 2 of its 4 episodes)
    monkeypatch.setitem(XT.NVAL, "cheetah_fb", 2)
    th, sd = G.spec_for(base).map_theta(np.load(start)), MS.ep_seed(MS.STREAM, 0, 1)
    raw, _, o, _, _ = XE.member_episode(th, G.spec_for(base), base, "cheetah_fb", sd)
    x = u["start_cheetah_fb_k1"]
    assert (x["grown"], x["N"], x["E"]) == (raw, o["N"], o["E"]) and x["learn_fwd_dev"] == pytest.approx(o["learn"] / o["fwd_dev"])
    # resume: nothing is measured again; the same genome names with another genome are refused
    monkeypatch.setattr(MS, "unit", None)
    MS.main()
    np.save(start, 3 * G.spec_for(b0).init(2))
    with pytest.raises(AssertionError, match="another genome"):
        MS.main()


@pytest.mark.skipif(not GS.WORDS, reason="no GSC data")
@pytest.mark.parametrize("vals", [dict(lifelong=1), dict(tk=0, model="plain")])
def test_other_decoded_games(monkeypatch, vals):
    small(monkeypatch)
    monkeypatch.setattr(MS, "EPS", 2)
    b = dataclasses.replace(S.CFG, task="xtask", xtasks=XS, xt_rank=1, look=1, offer_range=1, T_d=800, loco_len=40, sq_fit=600, sq_val=300)
    gs = GG.GeneSpace(b)
    g = gs.lift(3 * G.spec_for(b).init(1), GG.encode({**GG.base_values(b), **vals}))
    p = MS.play(g, b, gs)
    for t in ("cheetah_fb", "gsc_g1"):
        u = MS.unit(p, t, 0, 600)
        assert np.isfinite([u["grown"], u["CONTROL_sparse"]]).all() and ("CONTROL_yoked" in u) == ("tk" not in vals)
        assert u["lifelong"] == ("lifelong" in vals and t == "cheetah_fb")
        if u["lifelong"]:
            assert u["learn_fwd_dev_with_scoring"] > u["learn_fwd_dev"]


def test_sparse_control_keeps_the_input_layout():
    b = dataclasses.replace(S.CFG, look=1, offer_range=1, T_d=800, task="gsc")
    sp = G.spec_for(b)
    net = MS.grow(3 * sp.init(1), sp, b, "gsc_g1", 5)[0]
    A = np.flatnonzero(net.alive)
    k, fan = (net.wu != 0).sum(1), (net.src < net.cap).sum(1)
    r = MS.R.randomise(net, MS.R.CFGS[0], 1, own_mask=True)
    assert np.array_equal((r.wu != 0).sum(1), k) and np.array_equal((r.src < r.cap).sum(1), fan) and k.any()
    assert all(set(np.flatnonzero(r.wu[i])) <= set(r._in_mask(i)) for i in A)
