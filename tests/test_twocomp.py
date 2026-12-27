"""--twocomp (TWO-COMP): per-HN slow trace c += r (x - c), per-synapse x/c tag, r from the policy."""
import copy
import os
import sys

import numpy as np
import pytest

from evo_devo_net.devnet import game as G
from evo_devo_net.devnet.policy import DIE, SET_BIAS, TC_R0, TC_TAG_B0, WIRE, tc_prob, tc_rate

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KEYS = ("alive", "pos", "occ", "a", "b", "wu", "src", "w", "fo", "birth", "gt", "gtu", "x")


def cfg_(tc=1, **kw):
    base = dict(H=16, W=16, T_d=300, K=25, WIN=10, syn_head=1, task="iclreg", icl_d=2, icl_k=6,
                in_cols=2, in_vec=1, gate=1, gate_syn=1, in_gate=1, twocomp=tc)
    base.update(kw)
    return G.Cfg(**base)


def _stream(T):
    from evo_devo_net.tasks2 import icl as I
    return I.dev_stream(T, 5, 2, 6)


def _tc_theta(spec, th0, tag=None, flip=None, zr=None):
    th = spec.map_theta(th0)
    k, h = spec.P_base, spec.hidden
    if tag is not None:
        th[k + 2 * h] = tag                            # WIRE c-tag logit bias
    if zr is not None:
        th[k + 2 * h + 1] = zr                         # z_r bias
    if flip is not None:
        th[-1] = flip                                  # syn-head flip logit bias
    return th


def test_maps_and_P():
    assert tc_prob(np.array([-1.0, 0.0, TC_TAG_B0]))[0] == 0 and tc_prob(np.array([TC_TAG_B0]))[0] == 0
    assert np.isclose(tc_rate(0.0), 0.05) and np.isclose(tc_rate(50.0), 0.5) and np.isclose(tc_rate(-50.0), 0.005)
    s0, s1 = G.spec_for(cfg_(0)), G.spec_for(cfg_(1))
    assert s1.P_base == s0.P and s1.P == s0.P + 2 * s0.hidden + 2 + 2 * 4 + 1
    th0 = s0.init(3) * 3
    th = s1.map_theta(th0)
    assert np.array_equal(th[:s0.P], th0) and np.array_equal(th[s0.P:], s1.tc_init())
    with pytest.raises(ValueError):
        s1.map_theta(th0[:-1])
    for bad in (dict(mi=1), dict(offer=8), dict(gate_syn=0, in_gate=0, stf=1)):
        with pytest.raises(AssertionError):
            G.Net(cfg_(1, **bad), 0)
    with pytest.raises(AssertionError):
        G.Net(cfg_(1, in_vec=0, gate_syn=0, in_gate=0, delay=2, task="narma", gate=0), 0)
    with pytest.raises(AssertionError):
        G.Net(cfg_(1, in_vec=0, gate_syn=0, in_gate=0, obs_ema=1, task="narma", gate=0), 0)


@pytest.mark.parametrize("extra", [dict(), dict(gate_syn=0, in_gate=0), dict(sel_stab=1)])
def test_zero_start_identical(extra):
    """Warm start (mapped theta): no c-tag ever drawn, same development and score as --twocomp 0."""
    c0, c1 = cfg_(0, **extra), cfg_(1, **extra)
    s0, s1 = G.spec_for(c0), G.spec_for(c1)
    th0 = 3 * s0.init(1)
    n0, n1 = G.Net(c0, 7), G.Net(c1, 7)
    n0.develop(th0, s0, _stream(300))
    n1.develop(s1.map_theta(th0), s1, _stream(300))
    for k in KEYS:
        if hasattr(n0, k):
            assert np.array_equal(getattr(n0, k), getattr(n1, k)), k
    assert n1.cnt["tc_wired_c"] == 0 and n1.cnt["tc_flips"] == 0 and (n1.tct == 0).all()
    assert n1.cnt["ops"][WIRE] > 0
    r0 = G.episode_icl(th0, s0, c0, 4)
    r1 = G.episode_icl(s1.map_theta(th0), s1, c1, 4)
    assert r0["score"] == r1["score"] and r0["N"] == r1["N"] and r0["E"] == r1["E"]
    assert r1["fwd_dev"] > r0["fwd_dev"] and r1["learn"] > r0["learn"] and r1["tc_E_c"] == 0


def _net(seed=3, T=300, **kw):
    c = cfg_(1, **kw)
    s = G.spec_for(c)
    th = _tc_theta(s, 3 * G.spec_for(cfg_(0, **kw)).init(1), tag=0.6, flip=0.4, zr=0.7)
    n = G.Net(c, seed)
    n.develop(th, s, _stream(T))
    return c, s, th, n


def test_tags_r_only_in_policy_calls_and_reset():
    c = cfg_(1)
    s = G.spec_for(c)
    th = _tc_theta(s, 3 * G.spec_for(cfg_(0)).init(1), tag=0.6, flip=0.4, zr=0.7)
    n = G.Net(c, 3)
    keys = ("tct", "rr")
    prev = [{k: getattr(n, k).copy() for k in keys}]

    def hook(net, t, ncall):
        cur = {k: getattr(net, k).copy() for k in keys}
        if ncall == 0:
            assert all(np.array_equal(prev[0][k], cur[k]) for k in keys)
        assert (net.tct[net.src == net.cap] == 0).all()  # empty / cut slot: x
        assert (net.rr[~net.alive] == TC_R0).all() and (net.cv[:-1][~net.alive] == 0).all()
        assert net.cv[net.cap] == 0
        r = net.rr[net.alive]
        assert r.min() >= 0.005 and r.max() <= 0.5
        prev[0] = cur

    n.develop(th, s, _stream(c.T_d), hook=hook)
    assert n.cnt["tc_wired_c"] > 0 and n.cnt["tc_flips"] > 0 and n.cnt["tc_rset"] > 0
    assert (n.tct == 1).any() and (n.rr[n.alive] != TC_R0).any()


def test_newborn_and_die_reset():
    c, s, th, n = _net()
    i = int(np.flatnonzero(n.alive & (n.src < n.cap).any(1))[0])
    n.tct[i] = 1
    n.rr[i] = 0.3
    n.cv[i] = 0.7
    j = n.src[i][n.src[i] < n.cap][0]
    n.tct[n.src == i] = 1
    n.apply_op(i, DIE, 0, 0.0, 0.0, t=999)
    assert n.rr[i] == TC_R0 and n.cv[i] == 0 and (n.tct[i] == 0).all() and (n.tct[n.src == i] == 0).all()
    assert (n.tct[n.src == n.cap] == 0).all() and j >= 0
    k = n._new(*np.argwhere(n.occ < 0)[0], t=1000)    # newborn: c 0, r 0.05, tags x
    assert n.cv[k] == 0 and n.rr[k] == TC_R0 and (n.tct[k] == 0).all()


def test_set_bias_sets_r():
    c, s, th, n = _net()
    i = int(np.flatnonzero(n.alive)[0])
    n.apply_op(i, SET_BIAS, 0, 0.1, 0.0, t=999, rv=0.2)
    assert n.rr[i] == 0.2


def test_step_matches_manual_and_counts():
    c, s, th, n = _net()
    A = np.flatnonzero(n.alive)
    rng = np.random.default_rng(1)
    n.x[A] = rng.normal(size=len(A)) * 0.5
    n.cv[A] = rng.normal(size=len(A)) * 0.5
    u = rng.normal(size=4)
    x0, c0, f0 = n.x.copy(), n.cv.copy(), n.cnt["fwd"]
    fill = n.src[A] < n.cap
    tcm = (n.tct[A] == 1) & fill
    assert tcm.any()
    pv = np.where(tcm, c0[n.src[A]], x0[n.src[A]])
    wx = n.w[A] * pv
    g = (n.gt[A] == 1) & fill
    gi = (n.gtu[A] == 1) & (n.wu[A] != 0)
    wuu = n.wu[A] * u
    tot = np.where(g, 0, wx).sum(1) + np.where(gi, 0, wuu).sum(1)
    pre = (tot * np.prod(np.where(g, 1 / (1 + np.exp(-wx)), 1), 1)
           * np.prod(np.where(gi, 1 / (1 + np.exp(-wuu)), 1), 1) + n.b[A])
    n.step(u)
    xn = (1 - n.a[A]) * x0[A] + n.a[A] * np.tanh(pre)
    assert np.allclose(n.x[A], xn)
    assert np.allclose(n.cv[A], c0[A] + n.rr[A] * (xn - c0[A]))
    nin = int((n.wu[A] != 0).sum())
    assert n.cnt["fwd"] - f0 == (2 * n.edges() + 8 * len(A) + 5 * int(g.sum()) + 2 * nin
                                 + 5 * int(gi.sum()) + 3 * len(A) + int(tcm.sum()))


@pytest.mark.parametrize("extra", [dict(), dict(gate_syn=0, in_gate=0)])
def test_frozen_paths_match_step_loop_and_flops(extra):
    from evo_devo_net.tasks2 import icl as I
    c, s, th, n = _net(**extra)
    A = np.flatnonzero(n.alive)
    n.frozen_flag = True
    U, _ = I.episodes(5, 9, 2, 6)
    q, fs = n.frozen_query(chunk=2)
    f, fs2 = n.frozen()
    mb, fs3 = n.frozen_batch()
    mk, fs4 = n.frozen_stepper()
    fill = n.src[A] < n.cap
    Eg = int(((n.gt[A] == 1) & fill).sum()) if c.gate_syn else 0
    gi = int(((n.gtu[A] == 1) & (n.wu[A] != 0)).sum()) if c.in_gate else 0
    Ec = int(((n.tct[A] == 1) & fill).sum())
    assert Ec > 0
    assert fs == fs2 == fs3 == fs4 == (2 * n.edges() + 8 * len(A) + 5 * Eg
                                       + 2 * int((n.wu[A] != 0).sum()) + 5 * gi + 3 * len(A) + Ec)
    X = q(U)
    assert np.allclose(X, np.stack([f(u)[-1] for u in U]))
    st = mb(len(U))
    for t in range(U.shape[1]):
        Xb = st(U[:, t])
    assert np.allclose(X, Xb)
    n2 = copy.deepcopy(n)                               # dev step() from x = c = 0
    n2.x[:] = 0.0
    n2.cv[:] = 0.0
    for t in range(U.shape[1]):
        n2.step(U[0, t])
    assert np.allclose(X[0], n2.x[A])
    n3 = copy.deepcopy(n)                               # tags matter
    n3.tct[:] = 0
    assert not np.allclose(n3.frozen_query()[0](U), X)


def test_costs_counted():
    s0, s1 = G.spec_for(cfg_(0)), G.spec_for(cfg_(1))
    h, sh = s0.hidden, 4
    assert s1.flops == s0.flops + 2 * (2 * h + 1) + 6 + 16
    assert s1.syn_flops == s0.syn_flops + 2 * sh + 2 * sh + 1 + 12 + 6 + 1
    c, s, th, n = _net()
    A = np.flatnonzero(n.alive)
    i = int(A[(n.src[A] < n.cap).any(1) & n.inp(A)][0]) if ((n.src[A] < n.cap).any(1) & n.inp(A)).any() \
        else int(A[(n.src[A] < n.cap).any(1)][0])
    n.observe(np.array([i]))
    f, sfl1 = n._syn[0][3], n._syn[1]
    sl = n._syn[0][1]
    rec = sl < c.FI
    assert np.array_equal(f[rec, -1], n.tct[i, sl[rec]]) and (f[~rec, -1] == 0).all()
    n0 = copy.deepcopy(n)
    n0.tc = False
    n0.observe(np.array([i]))
    assert sfl1 - n0._syn[1] == int(rec.sum()) and f.shape[1] == n0._syn[0][3].shape[1] + 1
    p0 = n.cnt["pol"]                                   # WIRE tag draws: 13 flops per new synapse
    j = int(A[(n.src[A] == n.cap).any(1)][0])
    nfree = int((n.src[j] == n.cap).sum())
    ok = n.apply_op(j, WIRE, 0, 0.3, 1.0, t=5000, tagp=0.5)
    made = nfree - int((n.src[j] == n.cap).sum())
    assert not ok or n.cnt["pol"] - p0 == 13 * made


def test_export_matches():
    pytest.importorskip("torch")
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    import devppo_check as D
    for extra in (dict(), dict(gate_syn=0, in_gate=0)):
        c, s, th, n = _net(**extra)
        n.frozen_flag = True
        ex = D.export(n)
        assert "r" in ex and ex["TC"].any()
        assert D.check_export(n, ex) < 1e-10
        assert D.fwd_flops(ex) == n.frozen_batch()[1]
        rl = D.random_like(ex, 0)
        assert rl["TC"].sum() == ex["TC"].sum() and not (rl["TC"] & ~rl["fill"]).any()
        tw = D.tc_twin(ex, 0, 0.5)
        assert not (tw["TC"] & (tw["G"] | ~tw["fill"])).any()
        assert tw["r"].min() >= 0.005 and tw["r"].max() <= 0.5


def test_train_smoke_tc_warm_start(tmp_path):
    import subprocess
    c0 = cfg_(0)
    th0 = 3 * G.spec_for(c0).init(1)
    p = str(tmp_path / "w_theta.npy")
    np.save(p, th0)
    log = str(tmp_path / "tc.log")
    subprocess.run([sys.executable, os.path.join(ROOT, "train_devnet.py"), "--task", "iclreg",
                    "--icl-d", "2", "--icl-k", "6", "--H", "16", "--W", "16", "--in-cols", "2",
                    "--K", "25", "--T-d", "300", "--WIN", "10", "--syn-head", "1", "--gate", "1",
                    "--gate-syn", "1", "--in-vec", "1", "--in-gate", "1", "--twocomp", "1",
                    "--fit-alpha", "1e-2", "--iters", "1", "--pairs", "1", "--eval-seeds", "1",
                    "--workers", "1", "--init-theta", p, "--log", log],
                   check=True, cwd=ROOT, capture_output=True)
    L = open(log).read().splitlines()
    assert '"twocomp_init"' in L[0] and '+twocomp"' in L[0] and "--twocomp theta map" in L[1]
    assert " | tc E_c " in [s for s in L if s.startswith("it 0")][0]
