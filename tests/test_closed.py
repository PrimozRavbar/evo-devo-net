"""Closed-loop exploration tasks (devnet/closed.py, tasks2/closedloop.py): runs, frozen scoring writes
nothing, lifelong keeps calling, motor layout, game-gene q0 identity, evolved neuron (nm) path."""
import os
import sys

import numpy as np

from evo_devo_net.devnet import closed as C
from evo_devo_net.devnet import game as G
from evo_devo_net.devnet import gamegene as GG

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KEYS = ("alive", "pos", "a", "b", "wu", "src", "w", "gt", "gtu", "tct", "rr")


def base(**kw):
    d = dict(H=12, W=12, T_d=300, K=25, WIN=10, syn_head=1, task="fourrooms", in_cols=3, in_vec=1,
             in_layout="group", in_C=5, gate=1, gate_syn=1, in_gate=1, hidden=8, n_seed_out=7, n_val=2)
    d.update(kw)
    return G.Cfg(**d)


def theta(c, seed=0, scale=3.0):
    return scale * G.spec_for(c).init(seed)


def test_motor_layout_and_readout():
    c = base()
    n = G.Net(c, 1)
    m, g = C.motor_groups(n, 7)
    assert len(m) == 7 and sorted(g.tolist()) == list(range(7))
    assert (n.pos[m, 1] == c.W - 1).all() and not n.inp(m).any()
    y, fl = C.readout(n, 7)
    assert y.shape == (7,) and fl == 7 + 14


def test_frozen_scoring_writes_nothing_and_counts():
    c = base()
    th = theta(c)
    sp = G.spec_for(c)
    snaps = {}
    orig = C.live

    def live(net, env, n_steps, n_eps, n_out, theta=None, spec=None, t0=0):
        if theta is None and n_eps is not None and not net.frozen_flag is False:
            snaps["before"] = {k: getattr(net, k).copy() for k in KEYS if hasattr(net, k)}
            r = orig(net, env, n_steps, n_eps, n_out, theta, spec, t0)
            snaps["after"] = {k: getattr(net, k).copy() for k in KEYS if hasattr(net, k)}
            return r
        return orig(net, env, n_steps, n_eps, n_out, theta, spec, t0)
    C.live = live
    try:
        r = C.episode_closed(th, sp, c, 11)
    finally:
        C.live = orig
    assert all(np.array_equal(snaps["before"][k], snaps["after"][k]) for k in snaps["before"])
    assert np.isfinite(r["score"]) and r["calls"] > 0 and r["fwd_dev"] > 0 and r["fwd"] > r["fwd_dev"]
    assert r["learn"] == r["obs"] + r["pol"] and r["readout"] > 0
    r2 = C.episode_closed(th, sp, c, 11)
    assert r2["score"] == r["score"] and r2["learn"] == r["learn"]          # deterministic


def test_lifelong_keeps_calling():
    c0, c1 = base(), base(lifelong=1)
    th = theta(c0)
    r0 = C.episode_closed(th, G.spec_for(c0), c0, 3)
    r1 = C.episode_closed(th, G.spec_for(c1), c1, 3)
    assert r0["fwd_dev"] == r1["fwd_dev"]                 # same development
    assert r1["calls"] > r0["calls"] and r1["learn"] > r0["learn"]


def test_gene_q0_identity_fourrooms():
    sys.path.insert(0, ROOT)
    import train_devnet as T
    b = base()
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


def test_evolved_neuron_closed_loop():
    b = base()
    gs = GG.GeneSpace(b)
    v = GG.base_values(b)
    v.update(nm_k=2, lifelong=1)
    q = GG.encode(v)
    g = gs.lift(theta(b, 2))
    g[gs.Pt:] = q
    th, c, sp = gs.resolve(g, b)
    assert c.nm_k == 2 and c.twocomp == 1 and c.lifelong == 1
    r = C.episode_closed(th, sp, c, 9)
    assert np.isfinite(r["score"]) and r["calls"] > 0


def test_waterworld_closed_runs():
    c = base(task="waterworld", n_seed_out=2, T_d=200, n_val=1, in_C=2)
    r = C.episode_closed(theta(c), G.spec_for(c), c, 1)
    assert np.isfinite(r["score"]) and r["score_steps"] == 500
