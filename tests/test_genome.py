"""Genome game: the net changes only through policy ops, frozen in scoring, CRN, ES uses only
returns, caps, child has no axons, exact resume."""
import subprocess
import sys

import numpy as np

from evo_devo_net.genome import es as es_mod
from evo_devo_net.genome.episode import GameConfig, run_episode
from evo_devo_net.genome.net import (BUNDLE, CUT, DIE, DIVIDE, EDIT_W, HIDDEN, N_OPS, NOOP, QUIESCE, SET_BIAS,
                                     WIRE, Net, apply_ops)
from evo_devo_net.genome.policy import PolicySpec, hash_uniform

SMALL = dict(H=8, W=24, T_g=60, T_s=40, K=5)


def _apply(net, ids, op, slot=0, dy=0, dx=0, amt=0.5, t=0):
    n = len(ids)
    done = np.zeros(N_OPS, np.int64)
    f = lambda v, dt: np.full(n, v, dt)
    apply_ops(np.array(ids, np.int64), f(op, np.int64), f(slot, np.int64), f(dy, np.int64), f(dx, np.int64),
              f(amt, float), net.x, net.ema_m, net.ema_v, net.bias, net.born, net.role, net.in_src, net.in_w,
              net.in_cnt, net.out_dst, net.out_cnt, net.H, net.W, net.R, net.FI, net.FO, t, 0, done, net.quiet)
    return done


def _biased_theta(cfg, seed=0):
    spec = cfg.spec()
    th = spec.init(seed)
    b2 = spec.unpack(th)[3]
    b2[[WIRE, DIVIDE]] = 2.0
    return th


def test_net_changes_only_through_policy_ops():
    """With every op forced to NOOP (op logits), the net stays exactly the seed."""
    cfg = GameConfig(**SMALL)
    spec = cfg.spec()
    th = spec.init(0)
    b2 = spec.unpack(th)[3]
    b2[:N_OPS] = -1e6
    b2[NOOP] = 1e6
    tr = {}
    r = run_episode(th, cfg, 3, trace=tr)
    seed = Net(cfg.H, cfg.W, cfg.R, cfg.FI, cfg.FO, cfg.n_hidden0)
    for a, b in zip(seed.snapshot(), tr["net"].snapshot()):
        assert np.array_equal(a, b)
    assert r["done"].sum() == 0 and r["ops"][NOOP] == r["n_dec"] > 0


def test_frozen_in_scoring_and_invariants():
    cfg = GameConfig(**SMALL)
    tr = {}
    r = run_episode(_biased_theta(cfg), cfg, 5, trace=tr)                  # asserts snapshot equality inside
    tr["net"].check()
    assert r["N"] > 16 + 23 and r["axons"] > 0
    assert all(t < cfg.T_g for t, *_ in tr["dec"])                         # no decisions after growth


def test_crn_pair_shares_randomness():
    u1 = hash_uniform(123, 7, np.arange(50), 20)
    u2 = hash_uniform(123, 7, np.arange(50), 20)
    u3 = hash_uniform(124, 7, np.arange(50), 20)
    assert np.array_equal(u1, u2) and not np.allclose(u1, u3)
    assert (u1 > 0).all() and (u1 < 1).all() and abs(u1.mean() - 0.5) < 0.05
    # + and - with sigma = 0 give identical episodes (all randomness is from the episode seed)
    cfg = GameConfig(**SMALL)
    th = _biased_theta(cfg)
    a, b = run_episode(th, cfg, 11), run_episode(th.copy(), cfg, 11)
    assert a["score"] == b["score"] and np.array_equal(a["ops"], b["ops"])
    c = run_episode(th, cfg, 12)
    assert c["score"] != a["score"]


def test_es_update_uses_only_returns():
    P, n = 10, 4
    eps = np.random.default_rng(0).standard_normal((n, P))
    sp, sm = np.array([1.0, 2, 3, 4]), np.array([0.0, 5, 1, 1])
    g = es_mod.es_grad(eps, sp, sm, 0.02)
    g2 = es_mod.es_grad(eps, sp * 10 + 3, sm * 10 + 3, 0.02)             # rank-invariant
    assert np.allclose(g, g2)
    assert np.allclose(es_mod.es_grad(eps, sp, sp, 0.02), 0)
    r = es_mod.centred_ranks(np.array([3.0, 1, 2]))
    assert np.allclose(r, [0.5, -0.5, 0])


def test_caps_enforced_and_child_has_no_axons():
    net = Net(8, 16, 2, 2, 2, 16)
    hid = np.flatnonzero(net.role == HIDDEN)
    i = hid[5]
    others = [j for j in hid if j != i]
    for j in others:                                                       # fan-in cap 2 at i
        y, x = divmod(j, 16)
        yi, xi = divmod(i, 16)
        if max(abs(y - yi), abs(x - xi)) <= 2:
            _apply(net, [j], WIRE, dy=yi - y, dx=xi - x)
    assert net.in_cnt[i] == 2
    net.check()
    # fan-out cap 2
    y, x = divmod(i, 16)
    for d in [(0, 1), (1, 0), (1, 1), (-1, 0)]:
        _apply(net, [i], WIRE, dy=d[0], dx=d[1])
    assert net.out_cnt[i] <= 2
    net.check()
    # divide: child has no axons, fixed initial values
    net.bias[i] = 0.7
    before = set(np.flatnonzero(net.role >= 0))
    done = _apply(net, [i], DIVIDE, dy=-2, dx=-2, t=9)
    child = list(set(np.flatnonzero(net.role >= 0)) - before)
    assert done[DIVIDE] == 1 and len(child) == 1
    c = child[0]
    assert net.in_cnt[c] == 0 and net.out_cnt[c] == 0 and net.bias[c] == 0 and net.born[c] == 9
    # sensors/motors cannot divide or die; sensors' bias is not set
    s, m = net.sensors[3], net.motors[2]
    d = _apply(net, [s, m], DIVIDE, dy=1) + _apply(net, [s, m], DIE)
    assert d.sum() == 0 and net.role[s] == 0 and net.role[m] == 1
    # die removes the HN and all its axons
    _apply(net, [i], DIE)
    assert net.role[i] < 0 and net.in_cnt[i] == 0 and net.out_cnt[i] == 0
    net.check()
    # cut and edit
    j = others[0]
    _apply(net, [j], SET_BIAS, amt=0.3)
    assert np.isclose(net.bias[j], 0.3)


def test_edit_and_cut():
    net = Net(8, 16, 2, 4, 4, 16)
    i = np.flatnonzero(net.role == HIDDEN)[0]
    _apply(net, [i], WIRE, dy=0, dx=1, amt=0.5)
    j = net.out_dst[i, 0]
    k = list(net.in_src[j, : net.in_cnt[j]]).index(i)
    assert np.isclose(net.in_w[j, k], 0.5)
    for _ in range(10):
        _apply(net, [i], EDIT_W, slot=0, amt=1.0)
    assert np.isclose(net.in_w[j, k], 3.0)                                 # fixed bound
    n0 = net.out_cnt[i]
    _apply(net, [i], CUT, slot=0)
    assert net.out_cnt[i] == n0 - 1 and i not in net.in_src[j, : net.in_cnt[j]]
    net.check()


def test_wire_bundle_sector_and_caps():
    net = Net(12, 24, 2, 32, 32, 16)
    net.role[(net.role < 0)] = HIDDEN                                      # fill the grid (test setup only)
    i = 6 * 24 + 12
    d = _apply(net, [i], WIRE, dy=1, dx=0, amt=0.4)
    assert d[WIRE] == 1 and net.out_cnt[i] == BUNDLE                       # 10 cells in the sector, capped at 8
    for j in net.out_dst[i, : net.out_cnt[i]]:
        assert j // 24 > 6                                                 # all in the chosen sector (dy > 0)
    net.check()
    net2 = Net(12, 24, 2, 32, 3, 16)                                       # fan-out cap 3 < bundle
    net2.role[(net2.role < 0)] = HIDDEN
    _apply(net2, [i], WIRE, dy=-1, dx=1)
    assert net2.out_cnt[i] == 3
    net3 = Net(12, 24, 2, 1, 32, 16)                                       # fan-in cap 1 at every target
    net3.role[(net3.role < 0)] = HIDDEN
    _apply(net3, [i], WIRE, dy=1, dx=1)
    _apply(net3, [i + 1], WIRE, dy=1, dx=0)
    assert (net3.in_cnt <= 1).all()
    net3.check()


def test_quiesce_stops_policy_calls():
    cfg = GameConfig(**SMALL)
    spec = cfg.spec()
    th = spec.init(0)
    b2 = spec.unpack(th)[3]
    b2[:N_OPS] = -1e6
    b2[QUIESCE] = 1e6
    tr = {}
    r = run_episode(th, cfg, 3, trace=tr)
    seen = np.concatenate([d for _, d, _, _ in tr["dec"]])
    assert r["n_dec"] == 16 + 23 == len(set(seen.tolist())) == seen.size   # each HN decides exactly once
    assert tr["net"].quiet[tr["net"].role >= 0].all()


def test_score_terms():
    cfg = GameConfig(**SMALL, c_axon=0.5, c_dec=0.25)
    r = run_episode(_biased_theta(cfg), cfg, 5)
    assert np.isclose(r["score"], r["ret"] - 0.5 * r["axons"] - 0.25 * r["n_dec"])


def test_exact_resume(tmp_path):
    common = [sys.executable, "train_genome.py", "--H", "8", "--W", "24", "--T-g", "30", "--T-s", "20",
              "--K", "5", "--pairs", "2", "--workers", "1"]
    a = tmp_path / "a.npz"
    b = tmp_path / "b.npz"
    subprocess.run(common + ["--iters", "3", "--ckpt", str(a), "--save-every", "1"], check=True, capture_output=True)
    subprocess.run(common + ["--iters", "2", "--ckpt", str(b), "--save-every", "1"], check=True, capture_output=True)
    subprocess.run(common + ["--iters", "3", "--ckpt", str(b), "--save-every", "1", "--resume"], check=True,
                   capture_output=True)
    za, zb = np.load(a), np.load(b)
    assert np.array_equal(za["theta"], zb["theta"]) and int(za["it"]) == int(zb["it"]) == 2
