"""devppo_check harness: exported torch net matches the numpy frozen forward; RAND control keeps counts."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
pytest.importorskip("torch")
pytest.importorskip("mujoco")
import devppo_check as D  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


@pytest.mark.skipif(not os.path.exists(os.path.join(ROOT, D.GENOME_THETA)), reason="genome file")
def test_export_and_random_control():
    cwd = os.getcwd()
    os.chdir(ROOT)
    try:
        net, info, _, _ = D.develop("Hopper-v5", 16, 0)
    finally:
        os.chdir(cwd)
    assert info["N"] > 16
    ex = D.export(net)
    assert D.check_export(net, ex) < 1e-5
    _, fs = net.frozen_batch()
    assert D.fwd_flops(ex) == fs
    rx = D.random_like(ex, 0)
    for k in ("fill", "G", "GI"):
        assert rx[k].sum() == ex[k].sum()
    assert (rx["wu"] != 0).sum() == (ex["wu"] != 0).sum()
    assert np.all(rx["S"][rx["fill"]] != np.repeat(np.arange(len(rx["a"])), rx["W"].shape[1])
                  .reshape(rx["W"].shape)[rx["fill"]])


def test_retino_layout():
    """--in-layout retino: each input HN has exactly the C channels of its pixel (I/O rule), random
    init IN0/sqrt(C); non-input HNs none; coverage counted."""
    from evo_devo_net.devnet import game as G
    cfg = G.Cfg(H=16, W=16, in_cols=16, in_vec=1, syn_head=1, in_layout="retino", in_C=6, task="iclreg")
    orig = G.input_dim_for
    G.input_dim_for = lambda c: 600
    try:
        net = G.Net(cfg, 0)
    finally:
        G.input_dim_for = orig
    for i in np.flatnonzero(net.alive):
        y, xx = net.pos[i]
        nz = np.flatnonzero(net.wu[i])
        if xx < cfg.in_cols:
            assert set(nz) <= set(net.retino_idx(y, xx)) and len(nz) >= 5
            assert np.all(np.abs(net.wu[i, nz]) <= cfg.IN0 / np.sqrt(6))
        else:
            assert len(nz) == 0
    assert net.retino_coverage() >= 1


def test_group_layout_and_charlm():
    """--in-layout group: input HN reads C consecutive channels of group (y*in_cols+xx) % (din/C);
    charlm: fixed vocab permutation, episode runs with the layout and logs coverage / in_active."""
    from evo_devo_net.devnet import game as G
    from evo_devo_net.tasks2 import charlm as CL
    perm = CL.data()[4]
    assert sorted(perm.tolist()) == list(range(65))
    assert np.array_equal(perm, np.random.default_rng(CL.VOCAB_PERM_SEED).permutation(65))
    cfg = G.Cfg(H=8, W=8, in_cols=8, K=50, T_d=300, WIN=10, in_vec=1, syn_head=1, gate=1, gate_syn=1,
                in_gate=1, hidden=8, in_layout="group", in_C=5, task="charlm")
    net = G.Net(cfg, 0)
    for i in np.flatnonzero(net.alive):
        y, xx = net.pos[i]
        nz = np.flatnonzero(net.wu[i])
        if xx < cfg.in_cols:
            g = (y * cfg.in_cols + xx) % 13
            assert set(nz) <= set(range(5 * g, 5 * g + 5)) and len(nz) >= 4
    spec = G.spec_for(cfg)
    th = np.random.default_rng(0).standard_normal(spec.P) * 0.1
    r = G.episode_charlm(th, spec, cfg, 1)
    assert 0 <= r["acc_val"] <= 1 and r["coverage"] >= 1 and 0 <= r["in_active"] <= 1
    assert r["readout"] > 0 and r["learn"] > 0
