"""--mi (MI-DEND): per-synapse branch tags A/B, per-HN g, pre = a + b + g a b (+ gates) + bias."""
import copy
import os
import sys

import numpy as np
import pytest

from evo_devo_net.devnet import game as G
from evo_devo_net.devnet.policy import MI_TAG_B0, SET_BIAS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KEYS = ("alive", "pos", "occ", "a", "b", "wu", "src", "w", "fo", "birth", "gt", "gtu", "x")


def cfg_(mi=1, **kw):
    base = dict(H=16, W=16, T_d=300, K=25, WIN=10, syn_head=1, task="iclreg", icl_d=2, icl_k=6,
                in_cols=2, in_vec=1, gate=1, gate_syn=1, in_gate=1, mi=mi)
    base.update(kw)
    return G.Cfg(**base)


def _stream(T):
    from evo_devo_net.tasks2 import icl as I
    return I.dev_stream(T, 5, 2, 6)


def _mi_theta(spec, th0, tag=None, flip=None, zg=None):
    th = spec.map_theta(th0)
    k = spec.P_base
    h = spec.hidden
    if tag is not None:
        th[k + 2 * h] = tag                            # WIRE tag-B logit bias
    if zg is not None:
        th[k + 2 * h + 1] = zg                         # z_g bias -> g = 2 tanh(zg)
    if flip is not None:
        th[-1] = flip                                  # syn-head flip logit bias
    return th


def test_P_map_and_refuse():
    s0, s1 = G.spec_for(cfg_(0)), G.spec_for(cfg_(1))
    assert s1.P_base == s0.P and s1.P == s0.P + 2 * s0.hidden + 2 + 2 * 4 + 1 == s0.P + s1.n_mi
    th0 = s0.init(3) * 3
    th = s1.map_theta(th0)
    assert np.array_equal(th[:s0.P], th0)              # every old param keeps its index
    assert np.array_equal(th[s0.P:], s1.mi_init())
    assert s1.mi_init()[2 * s0.hidden] == MI_TAG_B0 and s1.mi_init()[-1] == MI_TAG_B0
    assert np.abs(np.delete(s1.mi_init(), [2 * s0.hidden, len(s1.mi_init()) - 1])).max() == 0
    with pytest.raises(ValueError):
        s1.map_theta(th0[:-1])
    with pytest.raises(ValueError):
        s0.map_theta(th)
    assert np.array_equal(s1.init(5)[:s0.P], s0.init(5))


def test_load_init_theta_mapping(tmp_path):
    sys.path.insert(0, ROOT)
    import train_devnet as T
    s0, s1 = G.spec_for(cfg_(0)), G.spec_for(cfg_(1))
    th0 = s0.init(2)
    p = str(tmp_path / "x_theta.npy")
    np.save(p, th0)
    assert np.array_equal(T.load_init_theta(p, s1.P, s1), s1.map_theta(th0))
    assert np.array_equal(T.load_init_theta(p, s0.P), th0)
    np.save(p, th0[:-2])
    with pytest.raises(ValueError):
        T.load_init_theta(p, s1.P, s1)
    with pytest.raises(ValueError):
        T.load_init_theta(p, s0.P, s0)


@pytest.mark.parametrize("extra", [dict(), dict(gate_syn=0, in_gate=0), dict(sel_stab=1)])
def test_zero_effect_start_identical(extra):
    """Warm start (mapped theta) with --mi: same net, same development, same score as without."""
    c0, c1 = cfg_(0, **extra), cfg_(1, **extra)
    s0, s1 = G.spec_for(c0), G.spec_for(c1)
    th0 = 3 * s0.init(1)
    n0, n1 = G.Net(c0, 7), G.Net(c1, 7)
    n0.develop(th0, s0, _stream(300))
    n1.develop(s1.map_theta(th0), s1, _stream(300))
    for k in KEYS:
        if hasattr(n0, k):
            assert np.array_equal(getattr(n0, k), getattr(n1, k)), k
    assert (n1.gm == 0).all() and n1.cnt["mi_gset"] > 0 or n1.cnt["ops"][SET_BIAS] == 0
    r0 = G.episode_icl(th0, s0, c0, 4)
    r1 = G.episode_icl(s1.map_theta(th0), s1, c1, 4)
    assert r0["score"] == r1["score"] and r0["N"] == r1["N"] and r0["E"] == r1["E"]
    assert r1["fwd_dev"] > r0["fwd_dev"] and r1["learn"] > r0["learn"]


def _net(seed=3, T=300, **kw):
    c = cfg_(1, **kw)
    s = G.spec_for(c)
    th = _mi_theta(s, 3 * G.spec_for(cfg_(0, **kw)).init(1), tag=0.0, flip=0.0, zg=0.5)
    n = G.Net(c, seed)
    n.develop(th, s, _stream(T))
    return c, s, th, n


def test_tags_g_only_in_policy_calls_and_reset():
    c = cfg_(1)
    s = G.spec_for(c)
    th = _mi_theta(s, 3 * G.spec_for(cfg_(0)).init(1), tag=0.0, flip=0.0, zg=0.5)
    n = G.Net(c, 3)
    keys = ("tg", "tgu", "gm")
    prev = [{k: getattr(n, k).copy() for k in keys}]

    def hook(net, t, ncall):
        cur = {k: getattr(net, k).copy() for k in keys}
        if ncall == 0:
            assert all(np.array_equal(prev[0][k], cur[k]) for k in keys)
        assert (net.tg[net.src == net.cap] == 0).all()   # empty / cut slot: A
        assert (net.tgu[net.wu == 0] == 0).all()         # absent input synapse: A
        assert (net.gm[~net.alive] == 0).all()
        prev[0] = cur

    n.develop(th, s, _stream(c.T_d), hook=hook)
    assert n.cnt["mi_wired_B"] > 0 and n.cnt["mi_flips"] > 0 and n.cnt["mi_gset"] > 0
    assert (n.tg == 1).any() and (n.tgu == 1).any()
    gs = n.gm[n.alive][n.gm[n.alive] != 0]
    assert len(gs) and np.abs(gs).max() <= 2.0


def test_newborn_and_die_reset():
    c, s, th, n = _net()
    i = int(np.flatnonzero(n.alive & (n.src < n.cap).any(1))[0])
    n.gm[i] = 1.5
    n.tg[i] = 1
    n.apply_op(i, 7, 0, 0.0, 0.0, t=999)                # DIE
    assert n.gm[i] == 0 and (n.tg[i] == 0).all() and (n.tgu[i] == 0).all()
    assert (n.tg[n.src == i] == 0).all()


def test_step_matches_manual_and_counts():
    c, s, th, n = _net()
    A = np.flatnonzero(n.alive)
    rng = np.random.default_rng(1)
    n.gm[A] = rng.uniform(-2, 2, len(A))
    n.x[A] = rng.normal(size=len(A)) * 0.5
    u = rng.normal(size=4)
    x0, f0 = n.x.copy(), n.cnt["fwd"]
    fill = n.src[A] < n.cap
    wx = n.w[A] * x0[n.src[A]]
    g = (n.gt[A] == 1) & fill
    gi = (n.gtu[A] == 1) & (n.wu[A] != 0)
    wuu = n.wu[A] * u
    tb = (n.tg[A] == 1) & fill & ~g
    tbi = (n.tgu[A] == 1) & (n.wu[A] != 0) & ~gi
    b = np.where(tb, wx, 0).sum(1) + np.where(tbi, wuu, 0).sum(1)
    tot = np.where(g, 0, wx).sum(1) + np.where(gi, 0, wuu).sum(1)
    a = tot - b
    assert (b != 0).any() and (a != 0).any()
    pre = ((a + b + n.gm[A] * a * b) * np.prod(np.where(g, 1 / (1 + np.exp(-wx)), 1), 1)
           * np.prod(np.where(gi, 1 / (1 + np.exp(-wuu)), 1), 1) + n.b[A])
    n.step(u)
    assert np.allclose(n.x[A], (1 - n.a[A]) * x0[A] + n.a[A] * np.tanh(pre))
    nin = int((n.wu[A] != 0).sum())
    assert n.cnt["fwd"] - f0 == (2 * n.edges() + 8 * len(A) + 5 * int(g.sum()) + 2 * nin
                                 + 5 * int(gi.sum()) + 3 * len(A))


@pytest.mark.parametrize("extra", [dict(), dict(gate_syn=0, in_gate=0)])
def test_frozen_paths_match_step_loop_and_flops(extra):
    from evo_devo_net.tasks2 import icl as I
    c, s, th, n = _net(**extra)
    A = np.flatnonzero(n.alive)
    n.gm[A] = np.random.default_rng(2).uniform(-2, 2, len(A))
    n.frozen_flag = True
    U, _ = I.episodes(5, 9, 2, 6)
    q, fs = n.frozen_query(chunk=2)
    f, fs2 = n.frozen()
    mb, fs3 = n.frozen_batch()
    fill = n.src[A] < n.cap
    Eg = int(((n.gt[A] == 1) & fill).sum()) if c.gate_syn else 0
    gi = int(((n.gtu[A] == 1) & (n.wu[A] != 0)).sum()) if c.in_gate else 0
    assert fs == fs2 == fs3 == (2 * n.edges() + 8 * len(A) + 5 * Eg + 2 * int((n.wu[A] != 0).sum())
                                + 5 * gi + 3 * len(A))
    X = q(U)
    assert np.allclose(X, np.stack([f(u)[-1] for u in U]))
    st = mb(len(U))
    for t in range(U.shape[1]):
        Xb = st(U[:, t])
    assert np.allclose(X, Xb)
    n2 = copy.deepcopy(n)
    n2.x[:] = 0.0
    for t in range(U.shape[1]):
        n2.step(U[0, t])
    assert np.allclose(X[0], n2.x[A])
    n3 = copy.deepcopy(n)                               # tags matter once g != 0
    n3.tg[:] = 0
    n3.tgu[:] = 0
    assert not np.allclose(n3.frozen_query()[0](U), X)


def test_costs_counted():
    s0, s1 = G.spec_for(cfg_(0)), G.spec_for(cfg_(1))
    h, sh = s0.hidden, 4
    assert s1.flops == s0.flops + 2 * (2 * h + 1) + 4 + 6
    assert s1.syn_flops == s0.syn_flops + 2 * sh + 2 * sh + 1 + 12 + 4 + 1
    assert s1.syn_hn_flops == s0.syn_hn_flops and s1.gate_flops == s0.gate_flops
    c, s, th, n = _net()
    A = np.flatnonzero(n.alive)
    i = int(A[(n.src[A] < n.cap).any(1) & n.inp(A)][0])
    n.observe(np.array([i]))
    f, sfl1 = n._syn[0][3], n._syn[1]
    sl = n._syn[0][1]
    rec = sl < c.FI
    assert np.array_equal(f[rec, -1], n.tg[i, sl[rec]])
    assert np.array_equal(f[~rec, -1], n.tgu[i, sl[~rec] - c.FI])
    n0 = copy.deepcopy(n)
    n0.mi = False
    n0.observe(np.array([i]))
    assert sfl1 - n0._syn[1] == len(sl) and f.shape[1] == n0._syn[0][3].shape[1] + 1
    p0 = n.cnt["pol"]                                   # WIRE tag draws: 13 flops per new synapse
    j = int(A[(n.src[A] == n.cap).any(1)][0])
    nfree = int((n.src[j] == n.cap).sum())
    n.frozen_flag = False
    ok = n.apply_op(j, 2, 0, 0.3, 1.0, t=5000, tagp=0.5)
    made = nfree - int((n.src[j] == n.cap).sum())
    assert not ok or n.cnt["pol"] - p0 == 13 * made


def test_export_matches(tmp_path):
    pytest.importorskip("torch")
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    import devppo_check as D
    c, s, th, n = _net()
    A = np.flatnonzero(n.alive)
    n.gm[A] = np.random.default_rng(4).uniform(-2, 2, len(A))
    n.frozen_flag = True
    ex = D.export(n)
    assert "g" in ex and ex["TB"].any()
    assert D.check_export(n, ex) < 1e-10
    assert D.fwd_flops(ex) == n.frozen_batch()[1]
    rl = D.random_like(ex, 0)
    assert rl["TB"].sum() == ex["TB"].sum() and not (rl["TB"] & rl["G"]).any()
    tw = D.mi_twin(rl, 0, 0.5, 1.0)
    assert (tw["g"] == 1).all() and not (tw["TB"] & ~tw["fill"]).any()


def test_train_smoke_mi_warm_start(tmp_path):
    import subprocess
    c0 = cfg_(0)
    th0 = 3 * G.spec_for(c0).init(1)
    p = str(tmp_path / "w_theta.npy")
    np.save(p, th0)
    log = str(tmp_path / "mi.log")
    subprocess.run([sys.executable, os.path.join(ROOT, "train_devnet.py"), "--task", "iclreg",
                    "--icl-d", "2", "--icl-k", "6", "--H", "16", "--W", "16", "--in-cols", "2",
                    "--K", "25", "--T-d", "300", "--WIN", "10", "--syn-head", "1", "--gate", "1",
                    "--gate-syn", "1", "--in-vec", "1", "--in-gate", "1", "--mi", "1",
                    "--fit-alpha", "1e-2", "--iters", "1", "--pairs", "1", "--eval-seeds", "1",
                    "--workers", "1", "--init-theta", p, "--log", log],
                   check=True, cwd=ROOT, capture_output=True)
    L = open(log).read().splitlines()
    assert '"mi_init"' in L[0] and '+mi"' in L[0] and "--mi theta map" in L[1]
    assert " | mi E_B " in [s for s in L if s.startswith("it 0")][0]
