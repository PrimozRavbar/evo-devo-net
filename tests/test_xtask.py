"""--task xtask (devnet/xtask.py, tasks2/xtask.py) and the new closed-loop tasks (breakout, freeway, crafter):
q0 identity per new task, frozen scoring writes nothing, op counts summed over members, fitness = mean of
normalised member scores with the fixed refs, member subset identical for a given episode seed."""
import os
import sys

import numpy as np
import pytest

from evo_devo_net.devnet import closed as C
from evo_devo_net.devnet import game as G
from evo_devo_net.devnet import gamegene as GG
from evo_devo_net.devnet import xtask as XG
from evo_devo_net.tasks2 import closedloop as CLP
from evo_devo_net.tasks2 import xtask as XT

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KEYS = ("alive", "pos", "a", "b", "wu", "src", "w", "gt", "gtu", "tct", "rr")
NEW = ("breakout", "freeway", "crafter")
IN_C = {**XT.IN_C, "crafter": 3}


def base(**kw):
    d = dict(H=12, W=12, T_d=150, K=25, WIN=10, syn_head=1, in_cols=3, in_vec=1, in_layout="group", in_C=5,
             gate=1, gate_syn=1, in_gate=1, hidden=8, n_val=1, sq_fit=600, sq_val=300)
    d.update(kw)
    return G.Cfg(**d)


def closed_base(t, **kw):
    return base(task=t, in_C=IN_C[t], n_seed_out=7, **kw)


def theta(c, seed=0, scale=3.0):
    return scale * G.spec_for(c).init(seed)


def test_env_shapes_and_determinism():
    for t in NEW:
        T = CLP.TASKS[t]
        e1, e2 = CLP.make(t, 5), CLP.make(t, 5)
        u1, u2 = e1.reset(), e2.reset()
        assert u1.shape == (T["din"],) and np.array_equal(u1, u2)
        y = np.eye(T["n_out"])[1]
        for _ in range(20):
            a, b = e1.step(y), e2.step(y)
            assert np.array_equal(a[0], b[0]) and a[1] == b[1]
        assert T["din"] % IN_C[t] == 0


def test_crafter_long_random_play_deterministic():
    """Equal seed + equal actions -> equal episodes, long enough for creatures to spawn and despawn."""
    e1, e2 = CLP.make("crafter", 3), CLP.make("crafter", 3)
    keep = [object() for _ in range(1000)]               # shift addresses between the two envs
    assert np.array_equal(e1.reset(), e2.reset())
    rng = np.random.default_rng(0)
    for i in range(1500):
        y = np.eye(17)[rng.integers(17)]
        a = e1.step(y)
        keep.append([i] * 7)
        b = e2.step(y)
        assert np.array_equal(a[0], b[0]) and a[1:] == b[1:], i
        if a[2]:
            assert np.array_equal(e1.reset(), e2.reset())


@pytest.mark.parametrize("t", NEW)
def test_gene_q0_identity_new_closed(t):
    sys.path.insert(0, ROOT)
    import train_devnet as T
    b = base(task=t, in_C=1, n_seed_out=7)   # in_C: a gene choice (1, 5, 13)
    th = theta(b, 5)
    T._init([b], None, 0)
    r0 = T._work((th, 4242, False, 0))
    T._init([b], None, 1)
    assert GG.decode(T._C["gg"].q0, b) == b
    r1 = T._work((T._C["gg"].lift(th), 4242, False, 0))
    T._init([b], None, 0)
    assert r0.keys() == r1.keys()
    for k in r0:
        assert r0[k] == r1[k] or (isinstance(r0[k], float) and np.isnan(r0[k]) and np.isnan(r1[k])), k


def test_gene_q0_identity_xtask_and_members_match_single_task():
    """xtask q0 decodes to the base; a member of xtask scores exactly as the same game played as that
    single task with the member's I/O rules."""
    b = base(task="xtask", xtasks="fourrooms,breakout")
    gs = GG.GeneSpace(b)
    assert GG.decode(gs.q0, b) == b
    g = gs.lift(theta(b, 3))
    th, c, sp = gs.resolve(g, b)
    r = XG.episode_xtask(th, sp, c, 77)
    for t in ("fourrooms", "breakout"):
        mc = XG.member_cfg(c, t)
        o = C.episode_closed(th, sp, mc, 77)
        assert r[f"raw_{t}"] == o["ret_val"] and r[f"s_{t}"] == XT.norm(t, o["ret_val"])
    assert r["score"] == np.mean([r["s_fourrooms"], r["s_breakout"]])


def test_xtask_frozen_scoring_and_counts_summed():
    b = base(task="xtask", xtasks="breakout,freeway")
    th, sp = theta(b, 1), G.spec_for(b)
    snaps = []
    orig = C.live

    def live(net, env, n_steps, n_eps, n_out, theta=None, spec=None, t0=0):
        if theta is None and n_eps is not None and net.frozen_flag:
            before = {k: getattr(net, k).copy() for k in KEYS if hasattr(net, k)}
            res = orig(net, env, n_steps, n_eps, n_out, theta, spec, t0)
            snaps.append(all(np.array_equal(before[k], getattr(net, k)) for k in before))
            return res
        return orig(net, env, n_steps, n_eps, n_out, theta, spec, t0)
    C.live = live
    try:
        r = XG.episode_xtask(th, sp, b, 11)
        os_ = [C.episode_closed(th, sp, XG.member_cfg(b, t), 11) for t in ("breakout", "freeway")]
    finally:
        C.live = orig
    assert snaps and all(snaps)
    for k in ("fwd", "fwd_dev", "obs", "pol", "learn", "calls"):
        assert r[k] == sum(o[k] for o in os_), k
    assert r["readout"] == sum(o["readout"] for o in os_) + 3 * 2 + 1
    assert r["learn"] == r["obs"] + r["pol"] and r["calls"] > 0
    r2 = XG.episode_xtask(th, sp, b, 11)
    assert r2["score"] == r["score"] and r2["learn"] == r["learn"]


def test_xtask_seqcls_member_matches_seqcls():
    b = base(task="xtask", xtasks="gsc", T_d=100)
    th, sp = theta(b, 2), G.spec_for(b)
    r = XG.episode_xtask(th, sp, b, 5)
    o = G.episode_seqcls(th, sp, XG.member_cfg(b, "gsc"), 5)
    assert r["raw_gsc"] == o["acc_val_gsc"] and r["s_gsc"] == XT.norm("gsc", o["acc_val_gsc"])
    assert r["learn"] == o["learn"] and r["fwd"] == o["fwd"]


def test_subset_same_for_seed_and_refs_fixed():
    xs = "shd,gsc,waterworld,fourrooms,breakout,freeway"
    assert XT.subset(xs, 3, 123) == XT.subset(xs, 3, 123) and len(XT.subset(xs, 3, 123)) == 3
    assert XT.subset(xs, 0, 1) == XT.members(xs)
    assert len({tuple(XT.subset(xs, 3, s)) for s in range(50)}) > 5
    assert all(XT.REFS[t][1] > XT.REFS[t][0] for t in XT.members(xs))
    assert all(v is None or v[1] > v[0] for v in XT.REFS.values())                 # None: not measured yet, refused by members()
    from evo_devo_net.tasks2 import seqcls as SQ
    assert all(XT.REFS[t] == SQ.REFS.get(t) and XT.REFS_TEST[t] == SQ.REFS_TEST.get(t) for t in XT.SEQCLS)
