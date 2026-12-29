"""Forward / backward locomotion (tasks2/loco.py) and its mix with sequence tasks in one ES score."""
import dataclasses
import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
import tryandkeep_speech as S  # noqa: E402
from evo_devo_net.devnet import closed as C  # noqa: E402
from evo_devo_net.devnet import game as G  # noqa: E402
from evo_devo_net.devnet import gamegene as GG  # noqa: E402
from evo_devo_net.devnet import xtask as XE  # noqa: E402
from evo_devo_net.tasks2 import closedloop as CLP  # noqa: E402
from evo_devo_net.tasks2 import gsc as GS  # noqa: E402
from evo_devo_net.tasks2 import loco as LO  # noqa: E402
from evo_devo_net.tasks2 import xtask as XT  # noqa: E402

ALL = list(LO.TASKS)


def env(t, seed=3, n=40):
    return CLP.make(t, seed, LO.draw_body(t, seed), n)


def run(e, policy, n):
    rets = []
    for _ in range(n):
        u, R, done, k = e.reset(), 0.0, False, 0
        while not done:
            u, r, done = e.step(policy(u, k))
            R, k = R + r, k + 1
        rets.append(R)
    return rets


def base(**kw):
    return dataclasses.replace(S.CFG, look=1, offer_range=1, T_d=800, loco_len=40, **kw)


@pytest.mark.parametrize("t", ALL)
def test_shapes_pairs_and_clip(t):
    e = env(t)
    seen = []
    for k in range(8):
        u = e.reset()
        assert u.shape == (LO.TASKS[t]["din"],) and u[-1] in (1.0, -1.0) and np.abs(u[:-1]).max() <= 5
        seen.append((u[-1], u[:-1]))
    for a, b in zip(seen[::2], seen[1::2]):
        assert a[0] == -b[0] and np.array_equal(a[1], b[1])                        # same start state, opposite direction
    assert not np.array_equal(seen[0][1], seen[2][1])
    e.env.reset(seed=0)
    assert np.abs(e._obs(np.full(40, 99.0))[:-1]).max() == 5


def test_pair_order_is_not_fixed():
    e = env("cheetah_fb", 5)
    first = [e.reset()[-1] for k in range(24)][::2]
    assert set(first) == {1.0, -1.0}


@pytest.mark.parametrize("t", ALL)
def test_still_and_blind_score_exactly_zero(t):
    nu = LO.TASKS[t]["n_out"]
    r = run(env(t), lambda u, k: np.zeros(nu), 4)
    assert np.mean(r) == 0.0 and r[0] == -r[1]
    r = run(env(t), lambda u, k: np.sin(0.7 * k + np.arange(nu)), 4)               # moves, does not look
    assert np.mean(r) == 0.0 and abs(r[0]) > 1e-3


def test_reward_is_speed_times_direction_and_length_is_the_flag():
    e = env("cheetah_fb", 3, 25)
    e.reset()
    x0, R, n, done = e.env.unwrapped.data.qpos[0], 0.0, 0, False
    while not done:
        _, r, done = e.step(np.sin(n + np.arange(6)))
        R, n = R + r, n + 1
    assert n == 25 and R * e.env.unwrapped.dt == pytest.approx((e.env.unwrapped.data.qpos[0] - x0) * e.dir)


def test_bodies():
    import mujoco
    b0 = env("cheetah_fb").env.unwrapped.model
    for t in ("cheetah_fb_body", "cheetah_fb_newbody"):
        got = np.array([LO.draw_body(t, s) for s in range(200)])
        assert LO.draw_body(t, 7) == LO.draw_body(t, 7) and len(np.unique(got)) == 400
        inside = np.zeros(got.shape, bool)
        for lo, hi in LO.RANGES[t]:
            inside |= (got >= lo) & (got <= hi)
        assert inside.all()
    for mass, leg in ((1.0, 1.0), (0.6, 1.4), (1.25, 0.75)):
        m = mujoco.MjModel.from_xml_string(LO.cheetah_xml(mass, leg))
        assert m.body_mass.sum() == pytest.approx(b0.body_mass.sum() * mass)
        i = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "bshin")
        assert m.body_pos[i] == pytest.approx(b0.body_pos[i] * leg) and LO._lowest(m) == pytest.approx(LO._lowest(b0))
    with pytest.raises(AssertionError):
        LO.LocoEnv("cheetah_fb_body", 1)


def test_one_body_per_evaluation_for_every_genome(monkeypatch):
    seen, real = [], CLP.make
    monkeypatch.setattr(CLP, "make", lambda t, s, body=None, ep_len=300: (seen.append((s, body, ep_len)), real(t, s, body, ep_len))[1])
    c = XE.member_cfg(base(), "cheetah_fb_body")
    for p, sd in ((0, 11), (1, 11), (0, 12)):
        C.episode_closed(3 * G.spec_for(c).init(p), G.spec_for(c), c, sd)
    b = [x[1] for x in seen]
    assert len(b) == 6 and len(set(b[:4])) == 1 and b[4] == b[5] != b[0] and {x[2] for x in seen} == {40}


@pytest.mark.parametrize("t", ["cheetah_fb", "cheetah_fb_pos", "walker_fb", "ant_fb"])
def test_net_episode_blind_net_zero_and_costs(t):
    c = XE.member_cfg(base(), t)
    sp = G.spec_for(c)
    r = C.episode_closed(3 * sp.init(2), sp, c, 5)
    assert np.isfinite(r["score"]) and 0 < r["learn"] and r["n_motor"] >= LO.TASKS[t]["n_out"] and r["dev_eps"] >= 2
    net = G.Net(c, 5)
    net.wu[:] = 0.0                                                               # no input reaches any HN
    net.b[:] = 0.3
    net.frozen_flag = True
    rets = C.live(net, env(t), 0, 4, LO.TASKS[t]["n_out"])[0]
    assert np.mean(rets) == 0.0 and any(rets)
    with pytest.raises(AssertionError, match="even"):
        C.episode_closed(sp.init(2), sp, dataclasses.replace(c, n_val=3), 5)


def test_unset_refs_and_held_out_tasks_are_refused(monkeypatch, tmp_path):
    import train_devnet as D
    with pytest.raises(AssertionError, match="set REFS first"):
        XT.members("shd,walker_fb")
    monkeypatch.setattr(XT, "REFS", {k: v or (0.0, 100.0) for k, v in XT.REFS.items()})
    assert XT.check_es("shd,gsc_g1,cheetah_fb,cheetah_fb_pos,cheetah_fb_body,walker_fb")
    for t in ("shd,ant_fb", "hopper_fb", "cheetah_fb_newbody,shd", "gsc_g5,shd", "gsc,gsc_g1"):
        with pytest.raises(AssertionError):
            XT.check_es(t)
    for a in (["--task", "xtask", "--xtasks", "shd,ant_fb"], ["--task", "ant_fb"]):
        monkeypatch.setattr(sys, "argv", ["x", *a, "--log", str(tmp_path / "a.log")])
        with pytest.raises(AssertionError, match="held out"):
            D.main()


@pytest.mark.skipif(not GS.WORDS, reason="no GSC data")
def test_one_es_run_mixes_sequence_and_locomotion_with_the_game_gene(monkeypatch, tmp_path):
    import train_devnet as D
    refs = {k: v or (0.0, 100.0) for k, v in XT.REFS.items()}
    monkeypatch.setattr(XT, "REFS", refs)
    monkeypatch.setattr(XT, "REFS_TEST", {**refs, **{k: v or (0.0, 100.0) for k, v in XT.REFS_TEST.items()}})
    from evo_devo_net.tasks2 import seqcls as SQ
    monkeypatch.setattr(SQ, "REFS", {**SQ.REFS, "gsc_g1": refs["gsc_g1"]})
    monkeypatch.setattr(SQ, "REFS_TEST", {**SQ.REFS_TEST, "gsc_g1": (0.0, 1.0)})
    monkeypatch.setattr(C, "N_TEST", 2)
    monkeypatch.setattr(SQ.module("gsc_g1"), "N_TEST", 100)
    b = base(task="xtask", xtasks="gsc_g1,cheetah_fb", sq_fit=600, sq_val=300)
    gs = GG.GeneSpace(b)
    g = gs.lift(3 * G.spec_for(b).init(1))
    live = gs.active(g)
    k = gs.Pt + np.cumsum([0] + [x.n for x in gs.reg])
    names = {x.name for i, x in enumerate(gs.reg) if live[k[i]:k[i + 1]].any()}
    assert "lifelong" in names and not {"in_C", "motor_temp"} & names
    np.save(tmp_path / "i_theta.npy", g)
    fl = {k: v for k, v in b.dict().items() if v != getattr(G.Cfg(), k)}
    fl.update(iters=1, pairs=1, ga_mu=1, eval_seeds=1, workers=1, seed=0, game_gene=1, gg_sigma=0.01, init_theta=str(tmp_path / "i_theta.npy"),
              log=str(tmp_path / "a.log"))
    monkeypatch.setattr(sys, "argv", ["x"] + [z for k, v in fl.items() for z in ("--" + k.replace("_", "-"), str(v))])
    D.main()
    t = open(tmp_path / "a.log").read()
    assert "members gsc_g1,cheetah_fb" in t and "genomes, parents" in t and "cost per genome, all tasks and seeds" in t and "TEST top parent" in t
    conf = json.loads(t.splitlines()[0][7:])
    assert conf["xtask"]["REFS"]["cheetah_fb"] == [0.0, 100.0]
    th, c, sp = gs.resolve(g, b)
    r = XE.episode_xtask(th, sp, c, 9)
    one = {m: XE.member_episode(th, sp, c, m, 9)[2] for m in ("gsc_g1", "cheetah_fb")}
    for key in ("learn", "fwd_dev", "calls", "offer_acc"):
        assert r[key] == pytest.approx(sum(o[key] for o in one.values()))
    assert r["learn_by_task"] == {m: (o["learn"], o["fwd_dev"]) for m, o in one.items()}
    assert r["score"] == pytest.approx(np.mean([r["s_gsc_g1"], r["s_cheetah_fb"]])) and r["s_cheetah_fb"] == r["raw_cheetah_fb"] / 100


@pytest.mark.parametrize("t", ["cheetah_fb", "cheetah_fb_pos", "cheetah_fb_body", "walker_fb"])
def test_fast_env_is_exactly_the_gymnasium_env(t, monkeypatch):
    a = env(t, 4, 60)
    monkeypatch.setattr(LO, "FAST", False)
    b = env(t, 4, 60)
    assert a.fast and not b.fast
    rng, ends = np.random.default_rng(0), []
    for ep in range(6):
        u, v, done, n = a.reset(), b.reset(), False, 0
        assert np.array_equal(u, v)
        while not done:
            y = rng.normal(size=6) * (2.0 if ep % 2 else 0.3)
            (u, r, done), (v, q, e) = a.step(y), b.step(y)
            assert np.array_equal(u, v) and r == q and done == e and u.dtype == v.dtype
            n += 1
        ends.append(n)
    assert t != "walker_fb" or min(ends) < 60                                      # falls are covered


@pytest.mark.parametrize("vals", [{}, dict(look=0, range=0), dict(tk=0), dict(tk=0, gate_syn=1), dict(tk=0, nm_k=2), dict(tk=0, model="mi"),
                                  dict(tk=0, model="twocomp"), dict(tk=0, gate=1, signal="field"), dict(lifelong=1)])
def test_kept_arrays_change_no_number(vals, monkeypatch):
    b = base(task="xtask", xtasks="shd,cheetah_fb,walker_fb", xt_rank=1, sq_fit=600, sq_val=300)
    gs = GG.GeneSpace(b)
    p = gs.resolve(gs.lift(3 * G.spec_for(b).init(1), GG.encode({**GG.base_values(b), **vals})), b)
    out, used = [], []
    real = G.Net._step_kept
    monkeypatch.setattr(G.Net, "_step_kept", lambda self, u: (used.append(1), real(self, u))[1])
    for on in (True, False):
        monkeypatch.setattr(G, "STEP_KEEP", on)
        monkeypatch.setattr(LO, "FAST", on)
        out.append([XE.episode_xtask(p[0], p[2], p[1], s) for s in (1, 2)])
        if on:
            n = len(used)
    assert len(used) == n and (n > 0) == (not {"gate_syn", "nm_k"} & set(vals) and vals.get("model", "") not in ("mi", "twocomp"))
    np.testing.assert_equal(out[0], out[1])                                        # every score, count and statistic
