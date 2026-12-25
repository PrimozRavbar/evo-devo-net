"""--scale-fit (fitness over several grid sizes) and --init-theta (warm start) in train_devnet.py."""
import os
import subprocess
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import train_devnet as T  # noqa: E402
from evo_devo_net.devnet import game as G  # noqa: E402

BASE = ["--task", "iclreg", "--icl-d", "2", "--icl-k", "6", "--H", "8", "--W", "8", "--in-cols", "8",
        "--K", "25", "--T-d", "150", "--WIN", "10", "--hidden", "8", "--syn-head", "1", "--gate", "1",
        "--in-vec", "1", "--fit-alpha", "1e-2", "--pairs", "1", "--ga-mu", "2", "--eval-seeds", "1",
        "--workers", "1"]


def test_size_cfgs_scaling():
    cfg = G.Cfg(H=16, W=16, in_cols=16, T_d=2000)
    a, b = T.size_cfgs(cfg, "16,32")
    assert a == cfg
    assert (b.H, b.W, b.in_cols, b.T_d, b.K, b.WIN) == (32, 32, 32, 8000, cfg.K, cfg.WIN)
    assert T.size_cfgs(cfg, "") == [cfg]


def test_init_theta_p_mismatch(tmp_path):
    p = str(tmp_path / "x_theta.npy")
    np.save(p, np.zeros(7))
    with pytest.raises(ValueError):
        T.load_init_theta(p, 8)
    z = str(tmp_path / "x_ckpt.npz")
    np.savez(z, parents=np.arange(16.0).reshape(2, 8), it=0)
    assert np.array_equal(T.load_init_theta(z, 8), np.arange(8.0))


def _train(log, extra):
    subprocess.run([sys.executable, os.path.join(ROOT, "train_devnet.py")] + BASE + extra + ["--log", log],
                   check=True, cwd=ROOT, capture_output=True)
    return open(log).read().splitlines()


def test_scale_fit_and_init_theta_smoke(tmp_path):
    l1 = str(tmp_path / "a.log")
    lines = _train(l1, ["--iters", "1", "--rs-init", "2", "--seed", "0"])
    th = np.load(l1.replace(".log", "_theta.npy"))
    l2 = str(tmp_path / "b.log")
    lines = _train(l2, ["--iters", "2", "--rs-init", "2", "--seed", "1", "--scale-fit", "8,12",
                        "--init-theta", l1.replace(".log", "_theta.npy")])
    assert any(s.startswith("init-theta:") for s in lines)
    assert not any(s.startswith("rs_init") for s in lines)
    its = [s for s in lines if s.startswith("it ")]
    assert len(its) == 2 and all("scale-fit top size 8 val" in s and " size 12 val" in s for s in its)
    test = [s for s in lines if s.startswith("TEST")][0]
    assert "scale-fit TEST size 8: nmse_test" in test and "size 12: nmse_test" in test
    # size-8 TEST equals a single-size run of the same theta on the base grid
    th2 = np.load(l2.replace(".log", "_theta.npy"))
    cfg = T.size_cfgs(G.Cfg(**{**G.Cfg().dict(), "task": "iclreg", "icl_d": 2, "icl_k": 6, "H": 8, "W": 8,
                                "in_cols": 8, "K": 25, "T_d": 150, "WIN": 10, "hidden": 8, "syn_head": 1,
                                "gate": 1, "in_vec": 1, "fit_alpha": 1e-2}), "8,12")
    for c in cfg:
        r = G.episode_icl(th2, G.spec_for(c), c, 0, test=True)
        assert f"size {c.H}: nmse_test {r['nmse_test']:.4f} N {r['N']}" in test
    assert th.shape == th2.shape
