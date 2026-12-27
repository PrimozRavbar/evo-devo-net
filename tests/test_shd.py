"""--task shd (tasks2/shd.py): binning, speaker-held-out split, readout, episode, game-gene path
(q0 identity, evolved neuron via per-sample Net.frozen()), train_devnet smoke (tiny sizes)."""
import os
import subprocess
import sys

import numpy as np
import pytest

from evo_devo_net.devnet import game as G
from evo_devo_net.devnet import gamegene as GG
from evo_devo_net.tasks2 import shd as SH

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLGRP_TH = os.path.join(ROOT, "runs/devnet/CLGRP_charlm_screen_s0_theta.npy")
pytestmark = pytest.mark.skipif(not os.path.exists(os.path.join(SH.DIR, "shd_test.h5.gz")), reason="SHD data missing")
BASE = dict(H=8, W=8, R=4, FI=16, K=50, T_d=300, WIN=10, in_cols=8, IN0=0.5, W_WIRE=1.0, DW=0.5, WMAX=2.0,
            hidden=8, syn_head=1, syn_hidden=4, gate=1, gate_syn=1, in_vec=1, in_gate=1, in_layout="group",
            in_C=5, task="shd")


@pytest.fixture
def small(monkeypatch):
    monkeypatch.setattr(SH, "N_FIT", 80)
    monkeypatch.setattr(SH, "N_VAL", 40)


def test_bin_and_data():
    X = SH.bin_spikes([0.0, 0.0105, 0.0109, 1.3], [3, 7, 7, 699])
    assert X.shape == (SH.T_BINS, 700) and X[0, 3] == 1 and X[1, 7] == 2 and X[-1, 699] == 1 and X.sum() == 4
    Xtr, ytr, spk, Xte, yte = SH.data()
    assert Xtr.shape == (8156, 100, 700) and Xte.shape == (2264, 100, 700) and set(ytr) == set(range(20))
    fp, vp = SH.pools()
    assert len(fp) + len(vp) == 8156 and not set(spk[fp]) & set(SH.VAL_SPEAKERS) and set(spk[vp]) == set(SH.VAL_SPEAKERS)
    u = SH.dev_stream(250, 3)
    assert u.shape == (250, 700) and np.array_equal(u, SH.dev_stream(250, 3))
    assert G.input_dim_for(G.Cfg(task="shd")) == 700


def test_evaluate_raw_features(small):
    r = SH.evaluate_shd(lambda U: U.reshape(len(U), 10, 10, 700).sum(2).reshape(len(U), -1)[:, ::7], test=False)
    assert r["acc_val"] > 0.15 and r["T"] == 120 * SH.T_BINS and r["readout_flops"] > 0


def test_episode_and_query(small):
    cfg = G.Cfg(**BASE)
    spec = G.spec_for(cfg)
    th = 3 * spec.init(1)
    r = G.episode_shd(th, spec, cfg, 3)
    assert 0 <= r["score"] == r["acc_val"] <= 1 and r["readout"] > 0 and r["fwd"] > r["fwd_dev"] > 0 and r["learn"] > 0
    net = G.Net(cfg, 3)
    net.develop(th, spec, SH.dev_stream(cfg.T_d, 5))
    q, fs = G.shd_query(net)
    U = SH.seqs(SH.data()[0][:3])
    F = q(U)
    assert F.shape == (3, 2 * net.N) and fs > 0


def _with(gs, b, g, **vals):
    v = GG.base_values(b)
    v.update(vals)
    g = g.copy()
    g[gs.Pt:] = GG.encode(v)
    return g


def test_gamegene_q0_identity(small):
    """Zero/identity: the q0 genome (lifted CLGRP theta) plays exactly the base game on shd."""
    sys.path.insert(0, ROOT)
    import train_devnet as T
    b = G.Cfg(**BASE)
    th = np.load(CLGRP_TH)
    T._init([b], None, 0)
    r0 = T._work((th, 777, False, 0))
    T._init([b], None, 1)
    r1 = T._work((T._C["gg"].lift(th), 777, False, 0))
    T._init([b], None, 0)
    assert r0.keys() == r1.keys()
    for k in r0:
        assert r0[k] == r1[k] or (isinstance(r0[k], float) and np.isnan(r0[k]) and np.isnan(r1[k])), k


@pytest.mark.parametrize("k", [1, 2])
def test_gamegene_evolved_neuron(small, k):
    """nm_k > 0 is decoded on shd (NM_TASKS) and scored through per-sample Net.frozen(): query features
    = [last, mean] of all k channels, equal to running frozen() by hand; nm_k = 1 with nm_init() equals
    the twocomp-headed plain neuron (float round-off); readout counts the k-channel mean."""
    b = G.Cfg(**BASE)
    gs = GG.GeneSpace(b)
    g = gs.lift(np.load(CLGRP_TH))
    th, c, sp = gs.resolve(_with(gs, b, g, nm_k=k), b)
    assert c.nm_k == k and c.twocomp == 1
    net = G.Net(c, 4)
    net.develop(th, sp, SH.dev_stream(c.T_d, 6))
    q, fs = G.shd_query(net)
    sf, fs2 = net.frozen()
    U = SH.seqs(SH.data()[0][:2])
    F = q(U)
    X = sf(U[1])
    assert fs == fs2 and F.shape == (2, 2 * net.N * k) and np.allclose(F[1], np.concatenate([X[-1], X.mean(0)]))
    r = G.episode_shd(th, sp, c, 9)
    assert r["readout"] > r["N"] * k * (SH.N_FIT + SH.N_VAL) * SH.T_BINS
    if k == 1:
        th2, c2, sp2 = gs.resolve(_with(gs, b, g, model="twocomp"), b)
        r2 = G.episode_shd(th2, sp2, c2, 9)
        assert r2["N"] == r["N"] and r2["E"] == r["E"] and abs(r2["score"] - r["score"]) < 1e-6


def test_train_devnet_shd_gamegene_smoke(tmp_path):
    log = str(tmp_path / "shd.log")
    env = dict(os.environ, PYTHONPATH=ROOT)
    code = ("import sys, runpy; from evo_devo_net.tasks2 import shd as SH; import numpy as np; "
            "SH.N_FIT, SH.N_VAL, SH.N_TEST = 60, 30, 50; P = SH.pools; "
            "SH.pools = lambda: (P()[0][:60], P()[1][:30]); "
            f"sys.argv = sys.argv[1:]; runpy.run_path(sys.argv[0], run_name='__main__')")
    args = []
    for k, v in BASE.items():
        args += ["--" + k.replace("_", "-"), str(v)]
    subprocess.run([sys.executable, "-c", code, os.path.join(ROOT, "train_devnet.py")] + args +
                   ["--game-gene", "1", "--init-theta", CLGRP_TH, "--rs-init", "0", "--iters", "1",
                    "--pairs", "1", "--eval-seeds", "1", "--workers", "1", "--log", log],
                   check=True, env=env, cwd=ROOT, timeout=900)
    txt = open(log).read()
    assert "TEST top parent" in txt and "acc_test" in txt and "step0" in txt


def test_seqcls_multi(small, monkeypatch):
    """--task seqcls --tasks shd,gsc: separate developments, fitness = mean normalised val accuracy."""
    from evo_devo_net.tasks2 import gsc as GS
    from evo_devo_net.tasks2 import seqcls as SQ
    monkeypatch.setattr(GS, "N_FIT", 70)
    monkeypatch.setattr(GS, "N_VAL", 35)
    monkeypatch.setitem(SQ.REFS, "gsc", (0.1, 0.9))
    cfg = G.Cfg(**{**BASE, "task": "seqcls", "tasks": "shd,gsc"})
    assert G.input_dim_for(cfg) == 20
    spec = G.spec_for(cfg)
    th = 3 * spec.init(2)
    r = G.episode_seqcls(th, spec, cfg, 4)
    assert np.isclose(r["score"], (SQ.norm("shd", r["acc_val_shd"]) + SQ.norm("gsc", r["acc_val_gsc"])) / 2)
    rs = G.episode_shd(th, spec, G.Cfg(**BASE), 4)
    assert rs["acc_val"] == r["acc_val_shd"] and r["fwd_dev"] > rs["fwd_dev"]
    gs = GG.GeneSpace(cfg)
    g = gs.lift(np.load(CLGRP_TH))
    th2, c2, sp2 = gs.resolve(_with(gs, cfg, g, nm_k=2), cfg)
    r2 = G.episode_seqcls(th2, sp2, c2, 4)
    assert c2.nm_k == 2 and np.isfinite(r2["score"]) and r2["N_gsc"] > 0


def test_train_devnet_seqcls_smoke(tmp_path):
    log = str(tmp_path / "sq.log")
    env = dict(os.environ, PYTHONPATH=ROOT)
    code = ("import sys, os, runpy; os.environ['SEQCLS_ANY_PROTOCOL'] = '1'; from evo_devo_net.tasks2 import shd as SH, gsc as GS; "
            "SH.N_TEST = GS.N_TEST = 40; GS.N_FIT_TEST = 50; P, Q = SH.pools, GS.pools; "
            "SH.pools = lambda: (P()[0][:60], P()[1][:30]); GS.pools = lambda: (Q()[0][:60], Q()[1][:30]); "
            f"sys.argv = sys.argv[1:]; runpy.run_path(sys.argv[0], run_name='__main__')")
    args = []
    for k, v in {**BASE, "task": "seqcls"}.items():
        args += ["--" + k.replace("_", "-"), str(v)]
    subprocess.run([sys.executable, "-c", code, os.path.join(ROOT, "train_devnet.py")] + args +
                   ["--tasks", "shd,gsc", "--sq-fit", "40", "--sq-val", "20", "--game-gene", "1", "--init-theta",
                    CLGRP_TH, "--rs-init", "0", "--iters", "1", "--pairs", "1", "--eval-seeds", "1", "--workers", "1",
                    "--log", log], check=True, env=env, cwd=ROOT, timeout=900)
    txt = open(log).read()
    assert "HEADLINE dev net + linear ridge only" in txt and "gsc: acc_test" in txt and '"seqcls_refs"' in txt
    assert "norm" in [ln for ln in txt.splitlines() if ln.startswith("it 0")][0]
