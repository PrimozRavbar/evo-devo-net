"""--task smnist | psmnist | sfmnist | multi (tasks2/smnist.py): data, permutation, [final, mean]
frozen query, episode and train_devnet wiring (tiny sizes)."""
import os
import subprocess
import sys

import numpy as np
import pytest

from evo_devo_net.devnet import game as G
from evo_devo_net.tasks2 import smnist as SM

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
pytestmark = pytest.mark.skipif(not all(os.path.exists(os.path.join(d, "t10k-labels-idx1-ubyte.gz"))
                                        for d in SM.DIRS.values()), reason="MNIST / Fashion data missing")


def small(task="smnist"):
    return G.Cfg(H=8, W=8, in_cols=2, T_d=400, K=50, WIN=10, syn_head=1, gate=1, gate_syn=1,
                 in_vec=1, task=task, tasks="smnist,sfmnist")


def test_data_and_perm():
    Xa, ya, Xt, yt = SM.data("smnist")
    Xp = SM.data("psmnist")[0]
    Xf = SM.data("sfmnist")[0]
    assert Xa.shape == (60000, 784) and Xt.shape == (10000, 784) and set(np.unique(ya)) == set(range(10))
    assert np.array_equal(Xp, Xa[:, SM.perm()]) and not np.array_equal(Xp, Xa)
    assert not np.array_equal(Xf[:100], Xa[:100])
    u = SM.dev_stream("smnist", 1000, 3)
    assert u.shape == (1000,) and 0 <= u.min() and u.max() <= 1 and np.array_equal(u, SM.dev_stream("smnist", 1000, 3))
    assert G.input_dim_for(small()) == 1


def test_evaluate_pixel_features(monkeypatch):
    monkeypatch.setattr(SM, "N_FIT", 600)
    monkeypatch.setattr(SM, "N_VAL", 300)
    r = SM.evaluate_smnist(lambda U: U[:, ::8, 0], "smnist", seed=1, test=False)
    assert r["acc_val"] > 0.6 and r["T"] == 900 * 784 and r["readout_flops"] > 0


def test_frozen_query_mean_and_episode(monkeypatch):
    monkeypatch.setattr(SM, "N_FIT", 60)
    monkeypatch.setattr(SM, "N_VAL", 30)
    monkeypatch.setattr(SM, "N_FIT_TEST", 60)
    monkeypatch.setattr(SM, "N_VAL_TEST", 30)
    cfg = small()
    spec = G.spec_for(cfg)
    th = 3 * spec.init(1)
    net = G.Net(cfg, 3)
    net.develop(th, spec, SM.dev_stream("smnist", cfg.T_d, 5))
    U = SM.seqs(SM.data("smnist")[0][:3, :50])
    q, fs = net.frozen_query(chunk=2)
    qm, fs2 = net.frozen_query(chunk=2, mean=True)
    F, X = qm(U), q(U)
    n = X.shape[1]
    assert fs == fs2 and F.shape == (3, 2 * n) and np.allclose(F[:, :n], X)
    r = G.episode_smnist(th, spec, cfg, 3)
    assert r["score"] == r["acc_val"] and r["readout"] > 0 and r["fwd"] > r["fwd_dev"] > 0 and r["learn"] > 0
    m = G.episode_smnist(th, spec, small("multi"), 3)
    assert np.isclose(m["score"], (m["acc_val_smnist"] + m["acc_val_sfmnist"]) / 2)
    assert m["acc_val_smnist"] == r["acc_val"] and m["fwd_dev"] > r["fwd_dev"]


def test_train_devnet_smnist_smoke(tmp_path):
    log = str(tmp_path / "sm.log")
    env = dict(os.environ, PYTHONPATH=ROOT)
    code = ("import sys, runpy; from evo_devo_net.tasks2 import smnist as SM; "
            "SM.N_FIT, SM.N_VAL, SM.N_FIT_TEST, SM.N_VAL_TEST, SM.N_TEST = 40, 20, 40, 20, 50; "
            f"sys.argv = sys.argv[1:]; runpy.run_path(sys.argv[0], run_name='__main__')")
    subprocess.run([sys.executable, "-c", code, os.path.join(ROOT, "train_devnet.py"), "--task", "multi",
                    "--tasks", "smnist,psmnist", "--H", "8", "--W", "8", "--in-cols", "2", "--K", "50",
                    "--T-d", "300", "--WIN", "10", "--syn-head", "1", "--gate", "1", "--gate-syn", "1",
                    "--in-vec", "1", "--iters", "1", "--rs-init", "2", "--pairs", "1", "--eval-seeds", "1",
                    "--workers", "1", "--log", log], check=True, env=env, cwd=ROOT, timeout=900)
    txt = open(log).read()
    assert "TEST top parent" in txt and "smnist acc_test" in txt and "psmnist acc_test" in txt
