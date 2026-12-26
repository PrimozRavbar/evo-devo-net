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
