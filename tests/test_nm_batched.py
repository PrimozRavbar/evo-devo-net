"""Batched scoring of the evolved-neuron net (game._nm_query_batched) = per-sample frozen forward."""
import numpy as np
import pytest

from evo_devo_net.devnet import game as G


@pytest.mark.parametrize("k,gs,ig,act", [(1, 0, 0, "tanh"), (1, 1, 1, "tanh"), (2, 1, 0, "sigmoid"), (4, 0, 0, "sigmoid"),
                                         (4, 1, 1, "relu")])
def test_batched_equals_per_sample(k, gs, ig, act):
    rng = np.random.default_rng(k + 10 * gs)
    par = G.nm_init() + 0.15 * rng.normal(size=G.NM_P)
    c = G.Cfg(H=8, W=8, T_d=200, K=25, WIN=10, syn_head=1, in_cols=8, in_vec=1, in_layout="group", in_C=5, gate=1,
              gate_syn=gs, in_gate=ig, hidden=8, task="shd", twocomp=1, nm_k=k, nm_act=act, nm_par=tuple(par))
    sp = G.spec_for(c)
    net = G.Net(c, 3)
    net.develop(3.0 * sp.init(1), sp, (rng.random((200, 700)) < 0.05).astype(float))
    A = np.flatnonzero(net.alive)                           # make every synapse kind present
    for i in A:
        m = min(6, c.FI)
        net.src[i, :m] = rng.choice(A, m, replace=len(A) < m)
        net.w[i, :m] = rng.normal(size=m)
        net.tct[i, :m] = rng.integers(0, 2, m)
        if gs:
            net.gt[i, :m] = rng.integers(0, 2, m)
        if ig:
            net.gtu[i] = rng.integers(0, 2, net.din)
    net.frozen_flag = True
    U = (rng.random((7, 40, 700)) < 0.05).astype(float)
    (q0, f0), (q1, f1) = G.shd_query(net, batched=False), G.shd_query(net, chunk=3)
    F0, F1 = q0(U), q1(U)
    assert f0 == f1 and np.abs(F0).max() > 1e-3
    np.testing.assert_allclose(F1, F0, rtol=1e-9, atol=1e-10)
