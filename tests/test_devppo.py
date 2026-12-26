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
