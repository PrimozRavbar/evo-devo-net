"""Genome game: the net changes only through policy ops, frozen in scoring, CRN, ES uses only
returns, caps, child has no axons, exact resume."""
import subprocess
import sys

import numpy as np
import pytest

from evo_devo_net.genome import es as es_mod
from evo_devo_net.genome.episode import GameConfig, episode_uniforms, run_episode
from evo_devo_net.genome.net import (N_OPS_ALL, BUNDLE, CUT, DIE, DIVIDE, EDIT_W, HIDDEN, N_OPS, NOOP, QUIESCE, SET_BIAS,
                                     MOTOR, SENSOR, WIRE, Net, apply_ops)
from evo_devo_net.genome.policy import PolicySpec, hash_uniform

SMALL = dict(H=8, W=24, T_g=60, T_s=40, K=5)


def _apply(net, ids, op, slot=0, dy=0, dx=0, amt=0.5, t=0, multi=0, morph=0, m_out=(0, 0, 0, 0), key=(0,) * 6, bundle=BUNDLE, wm=3.0, recv=0):
    n = len(ids)
    done = np.zeros(N_OPS_ALL, np.int64)
    f = lambda v, dt: np.full(n, v, dt)
    apply_ops(np.array(ids, np.int64), f(op, np.int64), f(slot, np.int64), f(dy, np.int64), f(dx, np.int64),
              f(amt, float), net.x, net.ema_m, net.ema_v, net.bias, net.born, net.role, net.in_src, net.in_w,
              net.in_cnt, net.out_dst, net.out_cnt, net.H, net.W, net.R, net.FI, net.FO, t, 0, done, net.quiet,
              net.birth_role, multi, net.FI_m, morph, net.m, net.chem, np.tile(np.asarray(m_out, float), (n, 1)),
              np.tile(np.asarray(key, float), (n, 1)), np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(1, np.int64), f(bundle, np.int64), wm, recv)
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


def test_seed_layout_keeps_io_at_small_H():
    for H in (4, 8, 16):
        for pools in (0, 1):
            net = GameConfig(H=H, W=1024, pools=pools).net()
            assert (net.role[net.sensors] == SENSOR).all() and (net.role[net.motors] == MOTOR).all()
            assert (net.role == SENSOR).sum() == 17 and (net.role == MOTOR).sum() == 6
            assert (net.role == HIDDEN).sum() == 16


def test_elite_revert_exact():
    P = 6
    opt = es_mod.Adam(P, 0.1)
    th = np.arange(P, dtype=float)
    th = opt.step(th, np.ones(P))                                         # some Adam state
    m0, v0, t0, th0 = opt.m.copy(), opt.v.copy(), opt.t, th.copy()
    th2, c, rev = es_mod.elite_step(th, opt, np.ones(P), lambda a, b: (5.0, 3.0), True)
    assert rev and c == 5.0 and np.array_equal(th2, th0)
    assert np.array_equal(opt.m, m0) and np.array_equal(opt.v, v0) and opt.t == t0
    th3, c, rev = es_mod.elite_step(th, opt, np.ones(P), lambda a, b: (5.0, 4.5), True)   # within tol 1: accept
    assert not rev and c == 4.5 and not np.array_equal(th3, th0) and opt.t == t0 + 1
    th4, c, rev = es_mod.elite_step(th0, es_mod.Adam(P, 0.1), np.ones(P), lambda a, b: (5.0, 0.0), False)
    assert not rev and c == 0.0


def test_det2_same_uniforms_across_episodes_and_pairs():
    dec = np.arange(40)
    c2 = GameConfig(det=2, run_seed=7)
    a, b = episode_uniforms(c2, 111, 5, dec, 20), episode_uniforms(c2, 222, 5, dec, 20)
    assert np.array_equal(a, b) and (a[:, -2:] == 0.25).all()
    assert not np.array_equal(a, episode_uniforms(GameConfig(det=2, run_seed=8), 111, 5, dec, 20))
    assert not np.array_equal(a, episode_uniforms(c2, 111, 6, dec, 20))
    c0 = GameConfig(det=0)
    assert not np.array_equal(episode_uniforms(c0, 111, 5, dec, 20), episode_uniforms(c0, 222, 5, dec, 20))
    cfg = GameConfig(**SMALL, det=2, run_seed=3)
    th = _biased_theta(cfg)
    r1, r2 = run_episode(th, cfg, 11), run_episode(th.copy(), cfg, 11)
    assert r1["score"] == r2["score"]


def test_pools_roles_and_means():
    cfg = GameConfig(H=4, W=512, pools=1, R=2)
    net = cfg.net()
    W = net.W
    # seed: one sensor per sensor block, one motor per motor block
    assert sorted(net.s_blk[net.sensors]) == list(range(17))
    assert sorted(net.m_blk[net.motors - 3 * W]) == list(range(6))
    # children take their role from the row
    h = [i for i in np.flatnonzero(net.role == HIDDEN) if i // W == 1][0]
    _apply(net, [h], DIVIDE, dy=-1, dx=0)
    assert net.role[h - W] == SENSOR and net.in_cnt[h - W] == 0
    h2 = [i for i in np.flatnonzero(net.role == HIDDEN) if i // W == 2][0]
    _apply(net, [h2], DIVIDE, dy=1, dx=0)
    assert net.role[h2 + W] == MOTOR
    # WIRE into a sensor stays a no-op
    _apply(net, [h], WIRE, dy=-1, dx=0)
    assert net.in_cnt[h - W] == 0
    # motor j = mean of live motor-row HNs in block j
    net.x[:] = 0
    m = net.motors[2]
    extra = m + 1 if net.role[m + 1] < 0 else m - 1
    net.role[extra] = MOTOR                                                # test setup only
    net.x[m], net.x[extra] = 0.2, 0.6
    u, fl = net.motor_out()
    row = np.arange(3 * W, 4 * W)
    inb = row[(net.role[row] == MOTOR) & (net.m_blk == 2)]
    assert len(inb) >= 2 and np.isclose(u[2], net.x[inb].mean()) and np.isclose(net.x[inb].sum(), 0.8) and fl > 0
    # sensor map: x_c = tanh(g_c (o_i - th_c))
    o = np.linspace(-1, 1, 17)
    net.step(o)
    c = net.sensors[5]
    assert np.isclose(net.x[c], np.tanh(net.s_g[c] * (o[5] - net.s_th[c])))
    net.check()


def test_multi_divide_count_and_no_copy():
    net = Net(8, 32, 2, 32, 32, 16)
    i = np.flatnonzero(net.role == HIDDEN)[0]
    _apply(net, [i], WIRE, dy=0, dx=1)
    net.bias[i] = 0.9
    n0 = net.n_alive()
    free = sum(1 for a in range(-2, 3) for b in range(-2, 3) if (a, b) != (0, 0) and net.role[i + a * 32 + b] < 0)
    d = _apply(net, [i], DIVIDE, amt=-0.5, multi=1)                        # ceil(12 * 0.5) = 6
    assert d[DIVIDE] == 1 and net.n_alive() - n0 == min(6, free)
    new = [c for c in np.flatnonzero(net.role >= 0) if net.born[c] == 0 and c not in net.sensors]
    kids = np.flatnonzero((net.role == HIDDEN) & (net.in_cnt == 0) & (net.out_cnt == 0) & (net.bias == 0))
    assert len(kids) >= 6
    n1 = net.n_alive()
    _apply(net, [i], DIVIDE, amt=0.999, multi=1)                           # cap 24, limited by free cells
    assert net.n_alive() - n1 == free - 6
    net.check()


def test_top_mu_weights_and_selection():
    w = es_mod.top_mu_weights(4)
    raw = np.log(4.5) - np.log([1, 2, 3, 4])
    assert np.allclose(w, raw / raw.sum()) and np.isclose(w.sum(), 1) and (np.diff(w) < 0).all()
    n, P, sig = 4, 8, 0.1
    eps = np.random.default_rng(1).standard_normal((n, P))
    sp, sm = np.array([5.0, 0, 1, 2]), np.array([0.0, 9, 3, -1])       # ranking: -1(9), +0(5), -2(3), +3(2)
    g = es_mod.top_mu_grad(eps, sp, sm, sig, 4)
    exp = (w[0] * -eps[1] + w[1] * eps[0] + w[2] * -eps[2] + w[3] * eps[3]) / sig
    assert np.allclose(g, exp)
    sp2 = sp.copy(); sp2[1] = -100                                          # change a score outside the top 4
    assert np.allclose(es_mod.top_mu_grad(eps, sp2, sm, sig, 4), g)


def test_rs_init_picks_best_min_and_counts_episodes(tmp_path):
    assert es_mod.rs_pick(np.array([[10.0, -50], [3, 4], [100, -1]])) == 1
    log = tmp_path / "l.log"
    subprocess.run([sys.executable, "train_genome.py", "--H", "8", "--W", "24", "--T-g", "30", "--T-s", "20",
                    "--K", "5", "--pairs", "2", "--workers", "1", "--iters", "1", "--rs-init", "3",
                    "--log", str(log)], check=True, capture_output=True)
    lines = log.read_text().splitlines()
    assert lines[1].startswith("rs_init best") and "6 episodes" in lines[1]
    assert " steps 600 " in lines[2]                                        # 6 rs + 4 perturbed + 2 centre, 50 steps each


def _wired_net(**kw):
    cfg = GameConfig(H=8, W=64, **kw)
    net = cfg.net()
    rng = np.random.default_rng(0)
    hid = np.flatnonzero(net.role == HIDDEN)
    for i in hid:                                                         # some WIREs toward the motors (policy-op path)
        _apply(net, [i], WIRE, dy=1, dx=0, amt=rng.uniform(-1, 1))
    m = net.motors[0]
    for i in hid[:3]:                                                     # direct axons into motor 0 (test setup)
        if net.in_cnt[m] < net.FI_m and i not in net.in_src[m, : net.in_cnt[m]]:
            net.in_src[m, net.in_cnt[m]] = i; net.in_w[m, net.in_cnt[m]] = 0.5 + 0.1 * net.in_cnt[m]
            net.in_cnt[m] += 1; net.out_dst[i, net.out_cnt[i]] = m; net.out_cnt[i] += 1
    net.x[:] = rng.uniform(-1, 1, net.C) * (net.role >= 0)
    net.bias[net.role >= 0] = rng.uniform(-0.5, 0.5, (net.role >= 0).sum())
    return net


def _manual(net, norm, mm):
    xn = np.zeros(net.C)
    for i in range(net.C):
        r, k = net.role[i], net.in_cnt[i]
        if r == SENSOR:
            xn[i] = net.x[i]
        elif r >= 0:
            s = float(np.dot(net.in_w[i, :k], net.x[net.in_src[i, :k]]))
            if r == MOTOR and mm:
                xn[i] = np.clip(s / max(k, 1), -1, 1)
            else:
                xn[i] = np.tanh((s / np.sqrt(max(k, 1)) if (norm and r == HIDDEN) else s) + net.bias[i])
    return xn


def test_norm_and_motor_mean_math():
    from evo_devo_net.genome.net import forward
    for norm, mm in [(0, 0), (1, 0), (0, 1), (1, 1)]:
        net = _wired_net(norm=norm, motor_mean=mm)
        assert net.n_axons() > 5 and net.in_cnt[net.motors[0]] >= 2
        exp = _manual(net, norm, mm)
        xn = np.zeros(net.C)
        forward(net.x, xn, net.role, net.bias, net.in_src, net.in_w, net.in_cnt, norm, mm)
        assert np.allclose(xn, exp)


def test_motor_mean_uses_weights():
    from evo_devo_net.genome.net import forward
    net = _wired_net(motor_mean=1)
    m = net.motors[0]
    xn = np.zeros(net.C)
    forward(net.x, xn, net.role, net.bias, net.in_src, net.in_w, net.in_cnt, 0, 1)
    k = net.in_cnt[m]
    assert np.isclose(xn[m], np.clip(np.mean(net.in_w[m, :k] * net.x[net.in_src[m, :k]]), -1, 1))
    net.in_w[m, :k] *= -1                                                 # weights decide the torque
    xn2 = np.zeros(net.C)
    forward(net.x, xn2, net.role, net.bias, net.in_src, net.in_w, net.in_cnt, 0, 1)
    assert np.isclose(xn2[m], -xn[m])


def test_motor_fanin_cap():
    for mm, cap in [(1, 3), (0, 3)]:
        cfg = GameConfig(H=6, W=64, FI=2, FI_motor=cap, motor_mean=mm)
        net = cfg.net()
        m = net.motors[2]
        net.role[(net.role < 0)] = HIDDEN                                  # fill the grid (test setup)
        my, mx = divmod(m, net.W)
        for a in range(-2, 1):
            for b in range(-2, 3):
                if (a, b) != (0, 0):
                    i = (my + a) * net.W + mx + b
                    _apply(net, [i], WIRE, dy=-a if a else 1, dx=-b if b else 0)
        assert net.in_cnt[m] == (cap if mm else 2)
        net.check()


def test_defaults_unchanged():
    cfg = GameConfig(**SMALL)
    net = cfg.net()
    assert net.norm == 0 and net.motor_mean == 0 and net.FI_m == cfg.FI and net.in_src.shape[1] == cfg.FI


def test_morph_child_m_from_output_not_copy():
    from evo_devo_net.genome.net import SET_STATE
    net = Net(8, 32, 2, 32, 32, 16)
    i = np.flatnonzero(net.role == HIDDEN)[0]
    net.m[i] = 0.9
    before = set(np.flatnonzero(net.role >= 0))
    out = (0.1, -0.2, 0.3, -0.4)
    _apply(net, [i], DIVIDE, dy=-1, dx=-1, morph=1, m_out=out)
    c = list(set(np.flatnonzero(net.role >= 0)) - before)[0]
    assert np.allclose(net.m[c], out) and np.allclose(net.m[i], 0.9)
    assert net.in_cnt[c] == 0 and net.out_cnt[c] == 0
    _apply(net, [i], SET_STATE, morph=1, m_out=(0.5, 0.5, -0.5, 0))
    assert np.allclose(net.m[i], (0.5, 0.5, -0.5, 0))
    net.check()


def test_morph_sparse_field_only_secrete_writes():
    from evo_devo_net.genome.net import SECRETE, SET_STATE
    net = Net(8, 32, 2, 32, 32, 16)
    i = np.flatnonzero(net.role == HIDDEN)[0]
    for op in (WIRE, EDIT_W, SET_BIAS, DIVIDE, SET_STATE, NOOP, QUIESCE):
        _apply(net, [i], op, dy=1, morph=1, m_out=(1, 1, 1, 1), key=(1,) * 6)
    assert (net.chem == 0).all()
    _apply(net, [i], SECRETE, slot=1, amt=0.8, morph=1)
    assert (net.chem[0] == 0).all()
    y0, x0 = divmod(i, 32)
    for c in range(net.C):
        y, x = divmod(c, 32)
        d = np.hypot(y - y0, x - x0)
        exp = 0.8 * np.exp(-d / 2) if d <= 3 else 0.0
        assert np.isclose(net.chem[1, c], exp)
    assert (net.chem[1] != 0).sum() <= 29                                 # sparse: only the stamp


def test_morph_key_ranked_wire():
    net = Net(12, 24, 2, 32, 32, 16)
    net.role[(net.role < 0)] = HIDDEN                                      # fill the grid (test setup)
    i = 6 * 24 + 12
    rng = np.random.default_rng(3)
    net.m[:] = rng.uniform(-1, 1, net.m.shape)
    net.chem[:] = rng.uniform(-1, 1, net.chem.shape)
    key = rng.standard_normal(6)
    _apply(net, [i], WIRE, morph=1, key=key, amt=0.3)
    nb = [(6 + a) * 24 + 12 + b for a in range(-2, 3) for b in range(-2, 3) if (a, b) != (0, 0)]
    tag = np.concatenate([net.m[nb], net.chem[:, nb].T], 1)
    top = set(np.array(nb)[np.argsort(-(tag @ key), kind="stable")[:BUNDLE]])
    assert set(net.out_dst[i, : net.out_cnt[i]]) == top and net.out_cnt[i] == BUNDLE
    net.check()


def test_morph_noop_episode_leaves_seed():
    cfg = GameConfig(**SMALL, morph=1, hidden=11)
    spec = cfg.spec()
    assert spec.P <= 800
    th = spec.init(0)
    b2 = spec.unpack(th)[3]
    b2[: spec.n_ops] = -1e6
    b2[NOOP] = 1e6
    tr = {}
    run_episode(th, cfg, 3, trace=tr)
    for a, b in zip(cfg.net().snapshot(), tr["net"].snapshot()):
        assert np.array_equal(a, b)
    r = run_episode(spec.init(1) * 3, GameConfig(**SMALL, morph=1, hidden=11, det=2, run_seed=0), 4, trace=tr)
    tr["net"].check()


def test_motor_units_layout_torque_and_birth_role():
    from evo_devo_net.genome.net import MU_SCALE
    cfg = GameConfig(H=4, W=4096, motor_units=1, mu_span=1800)
    net = cfg.net()
    W, base = net.W, 3 * net.W
    assert sorted(net.m_blk[net.motors - base]) == list(range(6))           # seed motors at block centres
    assert (net.role == SENSOR).sum() == 17 and (net.role == MOTOR).sum() == 6
    # child in the motor row becomes a motor unit (role from slot); in row 0 it stays hidden (sensors unchanged)
    h2 = [i for i in np.flatnonzero(net.role == HIDDEN) if i // W == 2][0]
    _apply(net, [h2], DIVIDE, dy=1, dx=0)
    c = h2 + W
    assert net.role[c] == MOTOR and net.in_cnt[c] == 0 and net.bias[c] == 0
    h1 = W + 100
    net.role[h1] = HIDDEN                                                  # test setup: a hidden HN away from the sensors
    _apply(net, [h1], DIVIDE, dy=-1, dx=0)
    assert net.role[h1 - W] == HIDDEN
    # torque_j = clip(sum of unit outputs in block j / MU_SCALE, -1, 1)
    net.x[:] = 0
    blk = net.m_blk[c - base]
    units = base + np.flatnonzero((net.role[base:] == MOTOR) & (net.m_blk == blk))
    assert len(units) == 2
    net.x[units] = [0.5, -0.25]
    u, fl = net.motor_out()
    assert np.isclose(u[blk], 0.25 / MU_SCALE) and fl > 0
    net.role[base + np.flatnonzero(net.m_blk == blk)] = MOTOR              # test setup: fill block (300 units)
    net.x[base + np.flatnonzero(net.m_blk == blk)] = 1.0
    u, _ = net.motor_out()
    assert np.isclose(u[blk], 1.0)                                         # 300 units / 256 -> clipped at +1
    net.x[base + np.flatnonzero(net.m_blk == blk)] = -1.0
    net.role[base:base + W] = np.where(net.role[base:base + W] < 0, MOTOR, net.role[base:base + W])
    net.x[base:] = -1.0
    u, _ = net.motor_out()
    assert (u >= -1).all() and np.isclose(u[blk], -1.0)                    # clipped at -1
    # units outside the span do nothing
    net.x[base:] = 0
    out = base + np.flatnonzero(net.m_blk < 0)[0]
    net.x[out] = 1.0
    assert np.allclose(net.motor_out()[0], 0)


def test_motor_units_off_identical():
    cfg = GameConfig(**SMALL, det=2, run_seed=0)
    cfg1 = GameConfig(**SMALL, det=2, run_seed=0, motor_units=0, mu_span=1234)
    th = 3 * cfg.spec().init(2)
    assert run_episode(th, cfg, 4)["score"] == run_episode(th, cfg1, 4)["score"]


def test_unit_noise_shared_and_not_on_sensors():
    cfg = GameConfig(**SMALL, det=2, run_seed=0, unit_noise=0.3)
    th = _biased_theta(cfg)
    a, b = run_episode(th, cfg, 9), run_episode(th.copy(), cfg, 9)       # pair members share draws
    assert a["score"] == b["score"] and a["noise_fl"] > 0
    assert run_episode(th, cfg, 10)["score"] != a["score"]
    net = cfg.net()
    net.noise_seed = 5
    net.x[:] = 0
    x0 = net.x.copy()
    fl = net.add_noise(3)
    hm = net.role >= MOTOR
    assert fl > 0 and (net.x[hm] != 0).all() and (net.x[~hm] == x0[~hm]).all()
    assert abs(net.x[hm].std() - 0.3) < 0.15
    net2 = cfg.net(); net2.noise_seed = 5; net2.x[:] = 0; net2.add_noise(3)
    assert np.array_equal(net.x, net2.x)
    c0 = GameConfig(**SMALL, det=2, run_seed=0)
    r0 = run_episode(th, c0, 9)
    assert r0["noise_fl"] == 0


def test_rf_sensors_map_and_birth():
    from evo_devo_net.genome.net import RF_SIGMA
    cfg = GameConfig(H=4, W=2048, rf_sensors=1, rf_span=17 * 64)
    net = cfg.net()
    W = net.W
    assert sorted(net.s_blk[net.sensors]) == list(range(17)) and (net.role[:W] == SENSOR).sum() == 17
    o = np.linspace(-1, 1, 17)
    net.step(o)
    for c in net.sensors:
        i = net.s_blk[c]
        assert np.isclose(net.x[c], np.exp(-(o[i] - net.rf_c[c]) ** 2 / (2 * RF_SIGMA ** 2)))
    s0 = W // 2 - 17 * 64 // 2
    assert np.allclose(net.rf_c[s0:s0 + 64], np.linspace(-2, 2, 64))
    # child in row 0 inside the span: sensor of that block; outside: hidden
    h = [i for i in np.flatnonzero(net.role == HIDDEN) if i // W == 1][0]
    net.role[W + s0 + 3] = HIDDEN                                          # test setup: hidden HNs below row 0
    net.role[W + 5] = HIDDEN
    _apply(net, [W + s0 + 3], DIVIDE, dy=-1, dx=0)
    _apply(net, [W + 5], DIVIDE, dy=-1, dx=0)
    assert net.role[s0 + 3] == SENSOR and net.s_blk[s0 + 3] == 0 and net.role[5] == HIDDEN
    _apply(net, [W + s0 + 3], WIRE, dy=-1, dx=0)                           # no fan-in into sensors
    assert net.in_cnt[s0 + 3] == 0
    net.check()


def test_rf_noise_off_identical():
    th = 3 * GameConfig(**SMALL).spec().init(2)
    a = run_episode(th, GameConfig(**SMALL, det=2, run_seed=0), 4)["score"]
    b = run_episode(th, GameConfig(**SMALL, det=2, run_seed=0, rf_sensors=0, unit_noise=0.0, rf_span=99), 4)["score"]
    assert a == b


def test_sep_cma_mirrored_rank_based_and_converges():
    P = 10
    es = es_mod.SepCMA(np.ones(P), 0.3, 8, seed=0)
    c = es.ask(0)
    assert np.allclose(es.ys[:4], -es.ys[4:]) and len(c) == 8
    f = lambda x: -np.sum(x ** 2)
    es2 = es_mod.SepCMA(np.ones(P), 0.3, 8, seed=0)
    es2.ask(0)
    sc = np.array([f(x) for x in c])
    es.tell(sc)
    es2.tell(sc * 7 + 100)                                                 # ranks only
    assert np.allclose(es.m, es2.m) and np.isclose(es.sigma, es2.sigma) and np.allclose(es.C, es2.C)
    es = es_mod.SepCMA(np.ones(P), 0.3, 8, seed=0)
    for it in range(150):
        cands = es.ask(it)
        es.tell(np.array([f(x) for x in cands]))
    assert np.sum(es.m ** 2) < 1e-2 * P and es.flops() > 0


def test_elite_ga_rescore_antithetic_and_select():
    P = 6
    ga = es_mod.EliteGA(np.zeros(P), 0.1, 4, 8, seed=1)
    c = ga.ask(0)
    assert len(c) == 1 + 8 and np.allclose(c[1] + c[2], 2 * c[0])        # parent first, then +/- pairs
    sc = np.arange(9, dtype=float)
    ga.tell(sc)
    assert len(ga.parents) == 4 and np.allclose(ga.parents[0], c[8])
    c2 = ga.ask(1)
    assert len(c2) == 4 + 8 and all(np.array_equal(a, b) for a, b in zip(c2[:4], ga.parents))   # parents re-scored
    assert np.allclose(c2[4] + c2[5], 2 * ga.parents[0]) and np.allclose(c2[6] + c2[7], 2 * ga.parents[1])
    sc2 = np.zeros(12); sc2[2] = 5                                         # an old parent can survive on new scores
    ga.tell(sc2)
    assert np.array_equal(ga.parents[0], c2[2])


def test_eval_seeds_counted(tmp_path):
    for es, per_gen in [("cma", (4 + 1) * 2), ("elite_ga", (1 + 4) * 2), ("openai", (4 + 2) * 2)]:
        log = tmp_path / f"{es}.log"
        subprocess.run([sys.executable, "train_genome.py", "--H", "8", "--W", "24", "--T-g", "30", "--T-s", "20",
                        "--K", "5", "--pairs", "2", "--workers", "1", "--iters", "1", "--es", es, "--eval-seeds", "2",
                        "--det", "2", "--log", str(log)], check=True, capture_output=True)
        line = [l for l in log.read_text().splitlines() if l.startswith("it 0")][0]
        assert f" steps {per_gen * 50} " in line, (es, line[:60])


def test_pop_layout_birth_role_and_mean_readout():
    cfg = GameConfig(H=4, W=256, pop=1)
    net = cfg.net()
    W, base, cx = net.W, 3 * net.W, net.W // 2
    assert list(net.s_blk[net.sensors]) == list(range(17))                 # seed I/O cells as in the base game
    assert list(net.m_blk[net.motors - base]) == list(range(6))
    assert (net.role == SENSOR).sum() == 17 and (net.role == MOTOR).sum() == 6
    assert (net.birth_role[:W] == SENSOR).all() and (net.birth_role[base:] == MOTOR).all()
    assert (net.birth_role[W:base] == HIDDEN).all()
    # role only from the cell a child lands in by division
    h2 = 2 * W + cx - 3 + 6 * 10                                           # test setup: hidden HNs away from the seed
    h1 = W + cx + 40
    net.role[[h1, h2]] = HIDDEN
    _apply(net, [h2], DIVIDE, dy=1, dx=0)
    c = h2 + W
    assert net.role[c] == MOTOR and net.in_cnt[c] == 0 and net.m_blk[c - base] == 0
    _apply(net, [h1], DIVIDE, dy=-1, dx=0)
    assert net.role[h1 - W] == SENSOR
    # sensor HNs read their block's sensor (no noise at S = 0)
    obs = np.linspace(-1, 1, 17)
    net.step(obs, 0)
    assert np.isclose(net.x[h1 - W], np.tanh(obs[net.s_blk[h1 - W - 0]]))
    # torque_j = clip(mean of live motor HNs in block j)
    j = net.m_blk[c - base]
    mates = base + np.flatnonzero((net.role[base:] == MOTOR) & (net.m_blk == j))
    assert len(mates) == 2
    net.x[:] = 0
    net.x[mates] = [0.6, 0.2]
    u, fl = net.motor_out()
    assert np.isclose(u[j], 0.4) and fl > 0 and np.count_nonzero(u) == 1
    net.x[mates] = [2.0, 1.5]
    assert np.isclose(net.motor_out()[0][j], 1.0)                          # clipped
    net.role[mates] = -1
    assert net.motor_out()[0][j] == 0.0                                    # empty block: 0


def test_pop_noise_crn_sensors_and_counted_separately():
    cfg = GameConfig(**SMALL, det=2, run_seed=0, pop=1, pop_noise=0.5)
    th = _biased_theta(cfg)
    a, b = run_episode(th, cfg, 9), run_episode(th.copy(), cfg, 9)
    assert a["score"] == b["score"] and a["noise_fl"] > 0 and a["ro_fl"] > 0
    assert run_episode(th, cfg, 10)["score"] != a["score"]
    c0 = GameConfig(**SMALL, det=2, run_seed=0, pop=1, pop_noise=0.0)
    r0 = run_episode(th, c0, 9)
    assert r0["noise_fl"] == 0 and r0["ro_fl"] > 0
    net = cfg.net()
    net.noise_seed = 5
    net.step(np.zeros(17), 3)                                              # sensors: tanh(0) + own noise
    zs = net.x[net.sensors]
    assert (zs != 0).all() and len(set(zs)) == 17 and net.noise_acc > 0
    net.x[:] = 0
    fl = net.add_pop_noise(3)
    hm = net.role >= MOTOR
    assert fl > 0 and (net.x[hm] != 0).all() and (net.x[net.role == SENSOR] == 0).all()
    # CONTROL ideal averaging: mean of 16 draws -> std S / 4
    big = GameConfig(H=4, W=4096, pop=1, pop_noise=0.5).net()
    big.role[:big.W] = SENSOR
    big.noise_seed = 1
    big.step(np.zeros(17), 0)
    s1 = big.x[:big.W].std()
    big.io_rep_CONTROL = 16
    big.step(np.zeros(17), 0)
    s16 = big.x[:big.W].std()
    assert abs(s1 - 0.5) < 0.05 and abs(s16 - 0.125) < 0.02


def test_pop_off_identical():
    cfg = GameConfig(**SMALL, det=2, run_seed=0)
    cfg1 = GameConfig(**SMALL, det=2, run_seed=0, pop=0, pop_noise=0.0)
    th = 3 * cfg.spec().init(2)
    r, r1 = run_episode(th, cfg, 4), run_episode(th, cfg1, 4)
    assert r["score"] == r1["score"] and r1["ro_fl"] == 0 and r1["noise_fl"] == 0


def _sleep_cfg(**kw):
    return GameConfig(**{**SMALL, "T_g": 400, "det": 1, **kw})


def _insert_sleep_logit(cfg0, th0, b_sleep):
    """theta for cfg0 + sleep: same weights, one extra op logit (last op) with bias b_sleep."""
    s0, s1 = cfg0.spec(), GameConfig(**{**cfg0.dict(), "sleep": 1}).spec()
    W1, b1, W2, b2 = s0.unpack(th0)
    k = s0.n_ops
    W2n = np.insert(W2, k, 0.0, axis=1)
    b2n = np.insert(b2, k, b_sleep)
    th = np.concatenate([W1.ravel(), b1, W2n.ravel(), b2n])
    assert th.size == s1.P
    return th


def test_sleep_never_chosen_matches_base_schedule():
    """SLEEP logit -1e6 (det 1): same decisions (step, ids, ops) and same final net as without --sleep."""
    for morph in (0, 1):
        cfg0 = _sleep_cfg(morph=morph)
        th0 = _biased_theta(cfg0)
        cfg1 = GameConfig(**{**cfg0.dict(), "sleep": 1})
        th1 = _insert_sleep_logit(cfg0, th0, -1e6)
        t0, t1 = {}, {}
        r0, r1 = run_episode(th0, cfg0, 3, trace=t0), run_episode(th1, cfg1, 3, trace=t1)
        assert len(t0["dec"]) == len(t1["dec"]) > 0
        for a, b in zip(t0["dec"], t1["dec"]):
            assert a[0] == b[0] and np.array_equal(a[1], b[1]) and np.array_equal(a[2], b[2])
        for a, b in zip(t0["net"].snapshot(), t1["net"].snapshot()):
            assert np.array_equal(a, b)
        assert r0["ret"] == r1["ret"] and r0["n_dec"] == r1["n_dec"] and r1["n_wake"] == 0
        assert r1["learn_fl"] != r0["learn_fl"]                           # scheduler counted, no per-step clock


def test_sleep_cuts_decisions_and_never_writes_net():
    """SLEEP always chosen (amount 1 -> 64K): each seed HN decides once; net stays the seed."""
    cfg0 = _sleep_cfg(T_g=300)                                             # 64K = 320 > T_g
    th0 = cfg0.spec().init(0)
    th1 = _insert_sleep_logit(cfg0, th0, 1e6)
    cfg1 = GameConfig(**{**cfg0.dict(), "sleep": 1})
    s1 = cfg1.spec()
    th1 = th1.copy()
    s1.unpack(th1)[3][-1] = 1e6                                            # amount logit -> tanh = 1
    tr = {}
    r = run_episode(th1, cfg1, 3, trace=tr)
    seed = Net(cfg1.H, cfg1.W, cfg1.R, cfg1.FI, cfg1.FO, cfg1.n_hidden0)
    for a, b in zip(seed.snapshot(), tr["net"].snapshot()):
        assert np.array_equal(a, b)
    assert r["n_dec"] == r["N"] == seed.n_alive() and r["ops"][-1] == r["n_dec"]


def test_sleep_steps_range():
    from evo_devo_net.genome.episode import sleep_steps
    assert list(sleep_steps(40, np.array([-1.0, 0.0, 1.0]))) == [40, 320, 2560]


def test_wake_events_local_once_and_counted():
    from evo_devo_net.genome.net import wake_events, EV_CENTRE, EV_OWN_AXON
    net = Net(8, 24, 2, 32, 32, 16)
    C = net.C
    asleep = np.zeros(C, np.bool_)
    wake_t = np.full(C, 1000, np.int64)
    alive = np.flatnonzero(net.role >= 0)
    asleep[alive] = True
    c = int(np.flatnonzero(net.role == HIDDEN)[0])
    far = [j for j in alive if max(abs(j // 24 - c // 24), abs(j % 24 - c % 24)) > 2]
    own = far[0]
    ev_c = np.array([c, c, own], np.int64)                                 # same centre twice: one wake each
    ev_k = np.array([EV_CENTRE, EV_CENTRE, EV_OWN_AXON], np.int64)
    woke = np.empty(100, np.int64)
    nw, fl = wake_events(ev_c, ev_k, 3, 10, 8, 24, 2, net.role, net.quiet, asleep, wake_t, woke)
    w = set(woke[:nw].tolist())
    near = {j for j in alive if max(abs(j // 24 - c // 24), abs(j % 24 - c % 24)) <= 2}
    assert w == near | {own} and nw == len(w) and fl > 0
    assert (wake_t[list(w)] == 11).all() and not asleep[list(w)].any()
    assert all(wake_t[j] == 1000 for j in far[1:])


def test_sleep_early_wake_on_neighbour_division():
    """Episode with sleep + divide: wakes happen and are bounded by decisions; net invariants hold."""
    cfg0 = _sleep_cfg(det=2, run_seed=0)
    th0 = _biased_theta(cfg0, 1)
    th1 = _insert_sleep_logit(cfg0, th0, 2.0)
    cfg1 = GameConfig(**{**cfg0.dict(), "sleep": 1})
    tr = {}
    r = run_episode(th1, cfg1, 4, trace=tr)
    tr["net"].check()
    assert r["ops"][-1] > 0 and r["n_wake"] > 0 and r["n_wake"] <= r["n_dec"]
    for t, dec, *_ in tr["dec"]:
        assert len(np.unique(dec)) == len(dec)


def _b2_cfg(**kw):
    return GameConfig(**{**SMALL, "T_g": 160, "sched": "birth2", "t2": 50, "det": 2, "run_seed": 0, **kw})


def test_birth2_each_hn_decides_at_birth_and_t2_later_only():
    """birth2: a seed HN decides only at t=0 and t=t2; a child born at tb only at tb+1 and tb+1+t2; every
    scheduled decision of a live, non-quiet HN happens; decisions <= 2 per HN ever alive."""
    for kw in (dict(), dict(multi_divide=1), dict(morph=1, hidden=11, multi_divide=1, norm=1, bundle=24)):
        cfg = _b2_cfg(**kw)
        tr = {}
        r = run_episode(_biased_theta(cfg), cfg, 3, trace=tr)
        seed = set(np.flatnonzero(cfg.net().role >= 0).tolist())
        births = {}
        for t, nb in tr.get("born", []):
            for c in nb.tolist():
                births.setdefault(c, []).append(t)
        assert births, "no child born"
        dec_set = set()
        for t, dec, op, amt in tr["dec"]:
            for i in dec.tolist():
                assert (i, t) not in dec_set
                dec_set.add((i, t))
                bt = births.get(i, [])
                ok = (i in seed and t in (0, cfg.t2) and all(b >= t for b in bt)) or \
                     any(t - 1 == b and all(b2 <= b or b2 >= t for b2 in bt) for b in bt) or \
                     any(t - 1 - cfg.t2 == b and all(b2 <= b or b2 >= t for b2 in bt) for b in bt)
                assert ok, (i, t, bt)
        first_kids = sum(1 for c, bt in births.items() for b in bt if (c, b + 1) in dec_set)
        assert first_kids == sum(len(bt) for bt in births.values() if True) - sum(
            1 for c, bt in births.items() for b in bt if b + 1 >= cfg.T_g)   # every child decides on the step after birth
        assert r["n_dec"] == len(dec_set) <= 2 * r["n_ever"]


def test_birth2_children_decide_step_after_birth():
    cfg = _b2_cfg(multi_divide=1)
    tr = {}
    run_episode(_biased_theta(cfg), cfg, 3, trace=tr)
    net = tr["net"]
    seed = cfg.net().role >= 0
    first = {}
    for t, dec, op, amt in tr["dec"]:
        for i in dec.tolist():
            first.setdefault(i, t)
    kids = np.flatnonzero((net.role >= 0) & ~seed & (net.born < cfg.T_g - 1))
    assert kids.size > 0
    for c in kids:                                                         # alive at end: its last life began at born+1
        assert first.get(int(c)) is not None


def test_wire_count_head_sets_axon_count():
    """WIRE adds exactly min(wn, available) axons; wn = 0 adds none (no-op)."""
    net = Net(8, 24, 2, 32, 32)
    i = int(np.flatnonzero(net.role == HIDDEN)[0])
    d = _apply(net, [i], WIRE, dy=1, dx=0, bundle=0)
    assert d[WIRE] == 0 and net.out_cnt[i] == 0
    d = _apply(net, [i], WIRE, dy=1, dx=0, bundle=2)
    assert net.out_cnt[i] <= 2
    cfg = GameConfig(**{**SMALL, "bundle": 24})
    assert cfg.wc() == 1 and cfg.spec().n_count == 1 and cfg.spec().P == GameConfig(**SMALL).spec().P + cfg.hidden + 1
    assert GameConfig(**SMALL).wc() == 0


def test_birth2_bundle_never_writes_in_scoring_and_counts_scheduler():
    cfg = _b2_cfg(morph=1, hidden=11, multi_divide=1, norm=1, bundle=24)
    r = run_episode(3 * cfg.spec().init(1), cfg, 5)                        # asserts snapshot equality inside
    assert r["learn_fl"] >= r["n_dec"] * cfg.spec().flops
    assert 0 <= r["fanin"] <= cfg.FI


def test_quantal_w_max_scales_wire_edit_and_obs():
    """--w-max Wm: WIRE w = (Wm/3) * amount clipped to +-Wm, EDIT_W step 0.5 * Wm/3, obs w / Wm (fixed)."""
    wm = 0.08
    net = Net(12, 24, 2, 64, 8, 16)
    net.role[(net.role < 0)] = HIDDEN
    i = 6 * 24 + 12
    _apply(net, [i], WIRE, dy=1, dx=0, amt=0.9, wm=wm, bundle=24)
    j = net.out_dst[i, 0]
    k = int(np.flatnonzero(net.in_src[j, : net.in_cnt[j]] == i)[0])
    assert np.isclose(net.in_w[j, k], 0.9 * wm / 3.0) and np.abs(net.in_w).max() <= wm
    _apply(net, [i], EDIT_W, slot=0, amt=1.0, wm=wm)
    jj = net.out_dst[i, 0]
    kk = int(np.flatnonzero(net.in_src[jj, : net.in_cnt[jj]] == i)[0])
    assert np.isclose(net.in_w[jj, kk], min(0.9 * wm / 3.0 + 0.5 * wm / 3.0, wm))
    for _ in range(10):
        _apply(net, [i], EDIT_W, slot=0, amt=1.0, wm=wm)
    assert np.abs(net.in_w).max() <= wm + 1e-15
    cfg = GameConfig(**{**SMALL, "w_max": wm, "fan_out": 8, "FI": 64})
    assert cfg.fo() == 8 and cfg.net().FO == 8 and GameConfig(**SMALL).fo() == 32


def test_quantal_fan_out_cap_rejects_wire_no_cut():
    """At the fan-out cap a WIRE adds nothing and never removes or moves an existing axon."""
    net = Net(12, 24, 2, 64, 8, 16)
    net.role[(net.role < 0)] = HIDDEN
    i = 6 * 24 + 12
    _apply(net, [i], WIRE, dy=1, dx=0, bundle=24, wm=0.08)
    assert net.out_cnt[i] == 8
    before = [a.copy() for a in (net.in_src, net.in_w, net.in_cnt, net.out_dst, net.out_cnt)]
    d = _apply(net, [i], WIRE, dy=-1, dx=0, bundle=24, wm=0.08)
    assert d[WIRE] == 0
    for a, b in zip(before, (net.in_src, net.in_w, net.in_cnt, net.out_dst, net.out_cnt)):
        assert np.array_equal(a, b)
    net.check()


def test_quantal_episode_respects_caps():
    cfg = _b2_cfg(morph=1, hidden=11, multi_divide=1, norm=0, bundle=24, w_max=0.08, fan_out=8, FI=64)
    tr = {}
    r = run_episode(3 * cfg.spec().init(1), cfg, 5, trace=tr)
    net = tr["net"]
    assert (net.out_cnt <= 8).all() and np.abs(net.in_w).max() <= 0.08 and (net.in_cnt <= 64).all()
    assert 0 <= r["fanout"] <= 8


def test_binary_sensor_thresholds_fixed_hashed_and_sign():
    from evo_devo_net.genome.body import obs_scale, obs_sd
    from evo_devo_net.genome.net import BIN_TH_SEED
    cfg = GameConfig(H=4, W=512, pools=1, binary=1, R=2)
    net, net2 = cfg.net(), GameConfig(**{**cfg.dict(), "run_seed": 7}).net()
    assert np.array_equal(net.b_th, net2.b_th)                             # identical across nets / seeds
    cols = np.flatnonzero(net.s_blk >= 0)
    ch = net.s_blk[cols]
    u = hash_uniform(BIN_TH_SEED, 0, cols.astype(np.int64), 1)[:, 0]
    raw = net.b_th[cols] * obs_scale()[ch]                                 # back to raw units
    assert np.allclose(raw, (2 * u - 1) * 2 * obs_sd()[ch]) and (np.abs(raw) <= 2 * obs_sd()[ch] + 1e-12).all()
    o = np.linspace(-1, 1, 17)
    net.step(o)
    for c in net.sensors:
        assert net.x[c] == np.sign(o[net.s_blk[c]] - net.b_th[c])
    # a child sensor gets the threshold of its landing cell (nothing inherited)
    h = [i for i in np.flatnonzero(net.role == HIDDEN) if i // net.W == 1][0]
    _apply(net, [h], DIVIDE, dy=-1, dx=0)
    c = h - net.W
    net.step(o)
    assert net.role[c] == SENSOR and net.x[c] == (np.sign(o[net.s_blk[c]] - net.b_th[c]) if net.s_blk[c] >= 0 else 0.0)


def test_binary_hidden_sign_and_motor_mean():
    from evo_devo_net.genome.net import forward
    net = GameConfig(H=4, W=512, pools=1, binary=1, norm=1, R=2).net()
    h = np.flatnonzero(net.role == HIDDEN)[:3]
    s = net.sensors[:2]
    m = net.motors[0]
    for j in list(h) + [m]:
        for k, i in enumerate(s):
            net.in_src[j, k] = i
            net.in_cnt[j] = k + 1
    net.x[s] = [1.0, -1.0]
    net.in_w[h[0], :2] = [0.5, 0.2]; net.bias[h[0]] = -0.1                 # 0.3 - 0.1 > 0 -> +1
    net.in_w[h[1], :2] = [0.1, 0.5]; net.bias[h[1]] = 0.3                  # -0.4 + 0.3 < 0 -> -1
    net.in_w[h[2], :2] = [0.5, 0.5]; net.bias[h[2]] = 0.0                  # exactly 0 -> sign(0) = 0
    net.in_w[m, :2] = [3.0, 1.0]; net.bias[m] = 0.9                        # motor: clip(mean(3, -1)) = 1; bias unused
    xn = np.zeros_like(net.x)
    fl = forward(net.x, xn, net.role, net.bias, net.in_src, net.in_w, net.in_cnt, 1, 0, 1)
    assert list(xn[h]) == [1.0, -1.0, 0.0] and xn[m] == 1.0 and fl > 0
    net.in_w[m, :2] = [0.4, 0.2]
    forward(net.x, xn, net.role, net.bias, net.in_src, net.in_w, net.in_cnt, 1, 0, 1)
    assert np.isclose(xn[m], 0.1)
    free_h = np.flatnonzero(net.role == HIDDEN)[5]                         # no inputs, bias 0 -> 0
    assert xn[free_h] == 0.0


def test_binary_episode_frozen_caps_and_off_default():
    kw = dict(H=4, W=512, T_g=120, T_s=40, K=5, pools=1, det=2, run_seed=0, multi_divide=1, sched="birth2", t2=20, bundle=24)
    cfg = GameConfig(**kw, binary=1)
    tr = {}
    r = run_episode(3 * cfg.spec().init(1), cfg, 3, trace=tr)
    tr["net"].check()
    assert r["fwd_fl"] > 0 and r["learn_fl"] > 0 and np.isfinite(r["score"])
    x = tr["net"].x
    hid = tr["net"].role == HIDDEN
    assert np.isin(x[hid], [-1.0, 0.0, 1.0]).all()
    c0 = GameConfig(**kw)
    th = 3 * c0.spec().init(1)
    assert run_episode(th, c0, 3)["score"] == run_episode(th, GameConfig(**kw, binary=0), 3)["score"]


def test_periph_noise_sensor_motor_only_crn_and_clip():
    cfg = GameConfig(H=4, W=512, pools=1, norm=1, R=2, periph_noise=0.3)
    net, ref = cfg.net(), GameConfig(**{**cfg.dict(), "periph_noise": 0.0}).net()
    h = np.flatnonzero(net.role == HIDDEN)[0]
    m = net.motors[0]
    for n_ in (net, ref):                                                  # hidden and motor read one sensor
        for j in (h, m):
            n_.in_src[j, 0] = n_.sensors[0]; n_.in_cnt[j] = 1; n_.in_w[j, 0] = 1.0
        n_.noise_seed = 11
    o = np.linspace(-1, 1, 17)
    net.step(o, 5); ref.step(o, 5)
    s = net.sensors
    zs = net.gauss(5 + 2 * 10 ** 7, s)[0]
    assert np.allclose(net.x[s] - ref.x[s], 0.3 * zs) and np.abs(zs).max() > 0
    fl = net.add_periph_noise(5)
    mot = np.flatnonzero(net.role == MOTOR)
    x_before = net.x.copy()
    net.add_periph_noise(6)
    assert np.allclose(net.x[mot] - x_before[mot], 0.3 * net.gauss(6 + 10 ** 7, mot)[0])
    net2 = cfg.net(); net2.noise_seed = 11
    assert fl > 0 and np.array_equal(net.gauss(5 + 10 ** 7, mot)[0], net2.gauss(5 + 10 ** 7, mot)[0])   # CRN: seed-keyed
    hid = np.flatnonzero(net.role == HIDDEN)
    assert np.array_equal(net.x[hid], x_before[hid])
    # torque = clipped block mean
    net.x[mot] = 5.0
    u, _ = net.motor_out()
    assert (np.abs(u) <= 1.0).all() and u.max() == 1.0


def test_periph_noise_episode_off_default_and_noise_fl():
    kw = dict(H=4, W=512, T_g=120, T_s=40, K=5, pools=1, norm=1, det=2, run_seed=0, multi_divide=1, sched="birth2", t2=20, bundle=24)
    c0 = GameConfig(**kw)
    th = 3 * c0.spec().init(1)
    r0 = run_episode(th, c0, 3)
    assert r0["score"] == run_episode(th, GameConfig(**kw, periph_noise=0.0), 3)["score"] and r0["noise_fl"] == 0
    cn = GameConfig(**kw, periph_noise=0.3)
    tr = {}
    r1 = run_episode(th, cn, 3, trace=tr)
    tr["net"].check()
    assert r1["noise_fl"] > 0 and np.isfinite(r1["score"])
    assert run_episode(th, cn, 3)["score"] == r1["score"]                  # same episode seed: same draws
    assert run_episode(th, cn, 4)["score"] != r1["score"]


# ---- batch 7: scoring-phase failure gate, birth1, eval-clean
_B7 = dict(H=4, W=512, T_g=120, T_s=40, K=5, det=2, run_seed=0, multi_divide=1, norm=1, sched="birth2", t2=20, bundle=24,
           morph=1, hidden=11)


def _grown(seed=5, **kw):
    cfg = GameConfig(**{**_B7, **kw})
    tr = {}
    run_episode(_biased_theta(cfg, 1), cfg, seed, trace=tr)
    return cfg, tr["net"]


def test_fail_gate_masks_copy_only_keyed_and_counted():
    cfg, net = _grown()
    assert net.n_axons() > 20
    w0, c0 = net.in_w.copy(), net.in_cnt.copy()
    fl = net.fail_gate(7, 0.3, 0.0, cfg.T_g + 1)
    assert np.array_equal(net.in_w, w0) and np.array_equal(net.in_cnt, c0)   # stored W never written
    n, nf = net.fail_n
    assert n == net.n_axons() and 0 < nf < n and fl == n * 24 + n
    assert np.all((net.in_w_fwd == net.in_w) | (net.in_w_fwd == 0))
    m1 = net.in_w_fwd.copy()
    net.fail_gate(7, 0.3, 0.0, cfg.T_g + 1)
    assert np.array_equal(net.in_w_fwd, m1)                                # same ep seed -> same mask
    net.fail_gate(8, 0.3, 0.0, cfg.T_g + 1)
    assert not np.array_equal(net.in_w_fwd, m1)                           # new ep seed -> new mask
    # key is the axon identity, not its slot: swap two slots of one receiver, same axons silenced
    j = int(np.flatnonzero(net.in_cnt >= 2)[0])
    net.fail_gate(7, 0.3, 0.0, cfg.T_g + 1)
    a = {(int(net.in_src[j, k]), bool(net.in_w_fwd[j, k] == 0 and net.in_w[j, k] != 0)) for k in range(net.in_cnt[j])}
    net.in_src[j, [0, 1]] = net.in_src[j, [1, 0]]
    net.in_w[j, [0, 1]] = net.in_w[j, [1, 0]]
    net.fail_gate(7, 0.3, 0.0, cfg.T_g + 1)
    b = {(int(net.in_src[j, k]), bool(net.in_w_fwd[j, k] == 0 and net.in_w[j, k] != 0)) for k in range(net.in_cnt[j])}
    assert a == b
    # hn_fail 1: every axon from a hidden HN gated, others kept
    net.fail_gate(7, 0.0, 1.0, cfg.T_g + 1)
    for jj in np.flatnonzero(net.in_cnt):
        for k in range(net.in_cnt[jj]):
            hid = net.role[net.in_src[jj, k]] == HIDDEN
            assert net.in_w_fwd[jj, k] == (0.0 if hid else net.in_w[jj, k])
    q = []
    for s in range(20):
        net.fail_gate(s, 0.3, 0.0, cfg.T_g + 1)
        q.append(net.fail_n[1] / net.fail_n[0])
    assert 0.2 < np.mean(q) < 0.4


def test_fail_episode_frozen_shared_counted_and_off_identical():
    cfg0 = GameConfig(**_B7)
    th = _biased_theta(cfg0, 1)
    r0 = run_episode(th, cfg0, 5)
    assert r0["rule_fl"] == 0 and r0["n_ax_fail"] == 0
    cfg = GameConfig(**{**_B7, "syn_fail": 0.3})
    r1, r2 = run_episode(th, cfg, 5), run_episode(th, cfg, 5)              # snapshot assert inside (no writes in scoring)
    assert r1["ret"] == r2["ret"] and r1["n_ax_fail"] > 0                  # deterministic given (theta, ep seed)
    assert r1["rule_fl"] > 0 and r1["learn_fl"] == r0["learn_fl"] + r1["rule_fl"]
    assert r1["N"] == r0["N"] and r1["axons"] == r0["axons"] and r1["grow_ret"] == r0["grow_ret"]   # growth unaffected
    assert r1["ret"] != r0["ret"]
    rh = run_episode(th, GameConfig(**{**_B7, "hn_fail": 1.0}), 5)
    assert rh["rule_fl"] > 0 and rh["N"] == r0["N"]


def test_birth1_one_decision_per_hn_life_at_first_step():
    cfg = GameConfig(**{**_B7, "sched": "birth1"})
    tr = {}
    r = run_episode(_biased_theta(cfg, 1), cfg, 3, trace=tr)
    seed = set(np.flatnonzero(cfg.net().role >= 0).tolist())
    births = {}
    for t, nb in tr.get("born", []):
        for c in nb.tolist():
            births.setdefault(c, []).append(t)
    assert births, "no child born"
    for t, dec, op, amt in tr["dec"]:
        for i in dec.tolist():
            assert (i in seed and t == 0) or (t - 1) in births.get(i, []), (i, t)
    assert r["n_dec"] <= r["n_ever"]


def test_eval_clean_logged_and_counted(tmp_path):
    log = tmp_path / "c.log"
    subprocess.run([sys.executable, "train_genome.py", "--H", "8", "--W", "24", "--T-g", "30", "--T-s", "20",
                    "--K", "5", "--pairs", "2", "--workers", "1", "--iters", "1", "--es", "elite_ga", "--eval-seeds", "2",
                    "--det", "2", "--syn-fail", "0.3", "--eval-clean", "1", "--log", str(log)], check=True, capture_output=True)
    line = [l for l in log.read_text().splitlines() if l.startswith("it 0")][0]
    assert " clean_centre " in line and " rule_fl/step " in line
    assert f" steps {((1 + 4) * 2 + 2) * 50} " in line, line[:60]


# ---- batch 8: domain randomization, torso pushes, birth1e
def test_dr_per_body_copy_keyed_restored_and_counted():
    import evo_devo_net.genome.body as bm
    g0 = bm.nominal_params(bm.model())
    b = bm.Body()
    assert b.m0 is not bm.model()
    assert b.set_params(5, 0.0) == 0 and b.m is b.m0
    n = b.set_params(5, 0.3)
    assert n > 0 and b.m is b.mr
    p1 = bm.nominal_params(b.m)
    for f in ("body_mass", "geom_friction", "dof_damping", "actuator_gear"):
        nom = g0[f] if f != "actuator_gear" else g0[f][:, 0:1]
        val = p1[f] if f != "actuator_gear" else p1[f][:, 0:1]
        lo, hi = bm.DR_RANGE[f]
        nz = nom != 0
        r = val[nz] / nom[nz]
        assert np.all(r >= lo - 1e-12) and np.all(r <= hi + 1e-12), f
        assert np.any(np.abs(r - 1) > 1e-3), f
    b.set_params(5, 0.3)
    assert all(np.array_equal(p1[f], getattr(b.m, f)) for f in bm.DR_FIELDS)     # same ep seed: same body
    b.set_params(6, 0.3)
    assert not np.array_equal(p1["body_mass"], b.m.body_mass)
    b.set_params(6, 0.0)                                                   # clean: standard model, bit-identical
    for f in bm.DR_FIELDS:
        assert np.array_equal(getattr(b.m, f), g0[f]) and np.array_equal(getattr(bm.model(), f), g0[f])


def test_dr_push_episode_shared_counted_and_clean_identical():
    cfg0 = GameConfig(**_B7)
    th = _biased_theta(cfg0, 1)
    r0 = run_episode(th, cfg0, 5)
    for kw in ({"dr": 0.3}, {"push": 3}):
        c = GameConfig(**{**_B7, "T_s": 300, **kw})
        r1, r2 = run_episode(th, c, 5), run_episode(th, c, 5)
        assert r1["score"] == r2["score"] and r1["rule_fl"] > 0              # keyed on the episode seed
        c0 = GameConfig(**{**_B7, "T_s": 300})
        rc = run_episode(th, c0, 5)
        assert r1["ret"] != rc["ret"]
        if "push" in kw:                                                   # push: growth unchanged, ops exactly added
            assert r1["learn_fl"] == rc["learn_fl"] + r1["rule_fl"]
        else:                                                              # dr changes growth physics too
            assert r1["grow_ret"] != rc["grow_ret"]
        assert rc["rule_fl"] == 0
    rp = run_episode(th, GameConfig(**{**_B7, "T_s": 300, "push": 3}), 5)
    assert rp["n_push"] == 3 and rp["grow_ret"] == run_episode(th, GameConfig(**{**_B7, "T_s": 300}), 5)["grow_ret"]
    assert run_episode(th, cfg0, 5)["score"] == r0["score"]                 # back to clean after dr/push episodes
    from evo_devo_net.genome.episode import _body
    assert not _body().d.xfrc_applied.any()


def test_push_schedule_distinct_bounded():
    import evo_devo_net.genome.body as bm
    p = bm.push_schedule(11, 3, 1000)
    assert len(p) == 3 and all(np.array_equal(p[k], q) for k, q in bm.push_schedule(11, 3, 1000).items())
    for t, f in p.items():
        assert bm.PUSH_T0 <= t < 999 and 40 <= abs(f[0]) <= 120 and 10 <= abs(f[4]) <= 30
    assert bm.push_schedule(11, 0, 1000) == {}


def test_birth1e_at_most_one_decision_when_neighbour_present():
    from evo_devo_net.genome.net import birth1e_trigger
    cfg = GameConfig(**{**_B7, "sched": "birth1e"})
    tr = {}
    r = run_episode(_biased_theta(cfg, 1), cfg, 3, trace=tr)
    seen = {}
    for t, dec, op, amt in tr["dec"]:
        for i in dec.tolist():
            seen.setdefault(i, []).append(t)
    births = {}
    for t, nb in tr.get("born", []):
        for c in nb.tolist():
            births.setdefault(c, []).append(t)
    for i, ts in seen.items():                                             # one decision per life (a cell may host several lives)
        assert len(ts) <= 1 + len(births.get(i, [])), (i, ts)
    assert r["n_dec"] <= r["n_ever"]
    # unit: isolated HN waits, decides at t+1 after a newborn appears within R; never re-decides
    H, W, R = 3, 20, 2
    role = np.full(H * W, -1, np.int64)
    und = np.zeros(H * W, np.bool_)
    first = np.full(H * W, -1, np.int64)
    out = np.empty(100, np.int64)
    role[[0, 1, 15]] = 2
    n, fl = birth1e_trigger(np.array([0, 1, 15]), -1, H, W, R, role, und, first, out)
    assert sorted(out[:n].tolist()) == [0, 1] and und[15] and fl > 0
    role[W + 13] = 2                                                       # newborn within R of 15
    n, _ = birth1e_trigger(np.array([W + 13]), 7, H, W, R, role, und, first, out)
    assert sorted(out[:n].tolist()) == [15, W + 13] and first[15] == 8 and not und[15]
    role[W + 14] = 2
    n, _ = birth1e_trigger(np.array([W + 14]), 9, H, W, R, role, und, first, out)
    assert out[:n].tolist() == [W + 14]                                    # 15 and W+13 not re-scheduled


def test_cmd_schedule_and_sensor():
    """cmd: v* piecewise constant (250-step segments, in [-1.5, 3]), growth/scoring streams independent and
    pair-shared; cmd 1 adds an 18th sensor at row 0, column cx + 9; cmd 2 (CONTROL) keeps the 17-sensor seed."""
    from evo_devo_net.genome.body import cmd_reward, cmd_targets
    g, s = cmd_targets(5, 0, 500), cmd_targets(5, 1, 1000)
    assert len(np.unique(g)) == 2 and len(np.unique(s)) == 4
    assert np.all(s[:250] == s[0]) and s[250] != s[249]
    assert g.min() >= -1.5 and s.max() <= 3.0
    assert np.array_equal(s, cmd_targets(5, 1, 1000)) and not np.isin(s, g).any()
    assert cmd_reward(2.0, 2.0, np.zeros(6)) == 1.5
    assert abs(cmd_reward(1.0, 2.0, np.ones(6)) - (1.5 - 1.0 - 0.6)) < 1e-12
    n0, n1, n2 = (GameConfig(**SMALL, cmd=c).net() for c in (0, 1, 2))
    assert n1.sensors.size == 18 and n1.sensors[-1] == n1.W // 2 + 9 and np.array_equal(n1.sensors[:17], n0.sensors)
    assert np.array_equal(n2.sensors, n0.sensors) and np.array_equal(n2.role, n0.role)
    assert (n1.role == SENSOR).sum() == 18


def test_cmd_episode_runs_and_differs():
    """cmd episodes run (all three modes) and the cmd sensor carries v*/3 through tanh."""
    cfg = GameConfig(**SMALL)
    th = _biased_theta(cfg)
    r0 = run_episode(th, cfg, 3)
    r1 = run_episode(th, GameConfig(**SMALL, cmd=1), 3)
    r2 = run_episode(th, GameConfig(**SMALL, cmd=2), 3)
    assert np.isfinite(r1["score"]) and np.isfinite(r2["score"]) and r0["score"] != r2["score"]
    assert run_episode(th, GameConfig(**SMALL, cmd=1), 3)["score"] == r1["score"]


def test_cripple_schedule_gear_and_copy():
    """cripple: (j, g) per 250-step segment from independent pair-shared streams; gear written only on the per-Body
    copy, on top of dr; g = 0 removes that actuator's force; m0 and the global model stay nominal."""
    import mujoco
    import evo_devo_net.genome.body as bm
    j, g = bm.cripple_schedule(5, 1, 1000)
    assert len(j) == 4 and set(g.tolist()) <= {0.0, 0.3, 1.0} and j.min() >= 0 and j.max() < 6
    j2, g2 = bm.cripple_schedule(5, 1, 1000)
    assert np.array_equal(j, j2) and np.array_equal(g, g2)
    assert len(bm.cripple_schedule(5, 0, 500)[0]) == 2
    js = np.concatenate([bm.cripple_schedule(s, 1, 1000)[0] for s in range(300)])
    gs = np.concatenate([bm.cripple_schedule(s, 1, 1000)[1] for s in range(300)])
    assert np.all(np.bincount(js, minlength=6) > 150) and all(abs((gs == v).mean() - 1 / 3) < 0.05 for v in bm.CRIP_G)
    g0 = bm.nominal_params(bm.model())
    b = bm.Body()
    for D in (0.0, 0.3):
        b.set_params(7, D, copy_=True)
        assert b.m is b.mr and b.m is not b.m0
        ep = b.m.actuator_gear[:, 0].copy()
        b.set_cripple(2, 0.3)
        assert np.isclose(b.m.actuator_gear[2, 0], 0.3 * ep[2]) and np.array_equal(np.delete(b.m.actuator_gear[:, 0], 2), np.delete(ep, 2))
        b.set_cripple(4, 0.0)
        b.reset(np.random.default_rng(0))
        b.d.ctrl[:] = 1.0
        mujoco.mj_step(b.m, b.d, 1)
        dof = b.m.jnt_dofadr[b.m.actuator_trnid[:, 0]]
        assert b.d.qfrc_actuator[dof[4]] == 0.0 and abs(b.d.qfrc_actuator[dof[2]]) > 0
    for f in bm.DR_FIELDS:
        assert np.array_equal(getattr(b.m0, f), g0[f]) and np.array_equal(getattr(bm.model(), f), g0[f])
    b.set_params(7, 0.0)
    assert b.m is b.m0


def test_cripple_episode_shared_counted_and_clean_identical():
    cfg0 = GameConfig(**{**_B7, "T_s": 300})
    th = _biased_theta(cfg0, 1)
    rc = run_episode(th, cfg0, 5)
    c = GameConfig(**{**_B7, "T_s": 300, "cripple": 1})
    r1, r2 = run_episode(th, c, 5), run_episode(th, c, 5)
    assert r1["score"] == r2["score"] and r1["rule_fl"] > 0 and r1["ret"] != rc["ret"]
    rd = run_episode(th, GameConfig(**{**_B7, "T_s": 300, "cripple": 1, "dr": 0.3}), 5)
    assert rd["ret"] != r1["ret"]
    assert run_episode(th, cfg0, 5)["score"] == rc["score"]                  # back to the standard model afterwards


def test_minatar_layout_spacing_and_roles():
    from evo_devo_net.genome.minatar_game import layout
    H, W, s, m, h = layout(2, 6, 16)
    assert (H, W) == (40, 60) and s.size == 600 and m.size == 6 and h.size == 16
    assert len(set(s.tolist()) | set(m.tolist()) | set(h.tolist())) == 622
    occ = np.zeros((H, W), bool)
    occ.flat[s] = True
    for c in s:                                                            # every sensor: its 8 neighbours are free cells
        y, x = divmod(int(c), W)
        nb = occ[max(y - 1, 0):y + 2, max(x - 1, 0):x + 2]
        assert nb.sum() == 1
    assert len({int(c) // W for c in m}) == 1 and not occ[int(m[0]) // W].any()
    cfg = GameConfig(env="minatar", H=H, W=W)
    net = cfg.net()
    assert (net.role[s] == SENSOR).all() and (net.role[m] == MOTOR).all() and (net.role == HIDDEN).sum() == 16
    assert net.n_axons() == 0 and net.n_alive() == 622


def test_minatar_action_tiebreak_and_sensor_input():
    from evo_devo_net.genome.minatar_game import MinAtarGame, action_of
    assert action_of(np.zeros(6)) == 0 and action_of(np.array([0, .5, .5, 0, 0, 0])) == 1
    g = MinAtarGame("space_invaders")
    g.start(3, 0)
    x = g.sensors()
    assert x.size == 600 and set(np.unique(x)) <= {-1.0, 1.0}
    st = g.env.state()
    assert x[(4 * 10 + 7) * 6 + 2] == 2 * float(st[4, 7, 2]) - 1


def test_minatar_sensor_code_01():
    from evo_devo_net.genome.minatar_game import MinAtarGame
    g = MinAtarGame("space_invaders")
    g.start(3, 0)
    x, b = g.sensors("pm1"), g.sensors("01")
    assert set(np.unique(b)) <= {0.0, 1.0} and np.array_equal(x, 2 * b - 1)
    assert np.array_equal(g.sensors(), x)
    cfg = GameConfig(env="minatar", H=40, W=60, T_g=120, T_s=200, det=2, run_seed=0, morph=1, hidden=11, multi_divide=1,
                     norm=1, bundle=24, sched="birth2", t2=50, c_axon=1e-4, wire_recv=1, sensor_passive=1)
    th = 3 * cfg.spec().init(2)
    r0 = run_episode(th, cfg, 5)
    r1 = run_episode(th, GameConfig(**{**cfg.dict(), "sensor_code": "01"}), 5)
    assert r0["fwd_fl"] != r1["fwd_fl"] or r0["axons"] != r1["axons"] or r0["ret"] != r1["ret"]
    with pytest.raises(AssertionError):
        GameConfig(sensor_code="01").net()


def test_minatar_episode_frozen_seeded_and_counted():
    cfg = GameConfig(env="minatar", H=40, W=60, T_g=120, T_s=200, det=2, run_seed=0, morph=1, hidden=11,
                     multi_divide=1, norm=1, bundle=24, sched="birth2", t2=50, c_axon=1e-4)
    th = 3 * cfg.spec().init(1)
    r1, r2 = run_episode(th, cfg, 5), run_episode(th, cfg, 5)              # same episode seed -> identical (sticky keyed)
    for k in ("score", "ret", "N", "axons", "len_s", "fwd_fl", "learn_fl"):
        assert r1[k] == r2[k]
    assert 1 <= r1["len_s"] <= 200 and r1["steps"] == 120 + r1["len_s"]
    assert abs(r1["score"] - (r1["ret"] - 1e-4 * r1["axons"] - cfg.c_dec * r1["n_dec"])) < 1e-12
    assert r1["n_hidden"] == r1["N"] - 606


# ---------------------------------------------------------------- pixel batch 1 (G1 wire_recv / sensor_passive / act_softmax, G2, G3)
_PX = dict(env="minatar", H=40, W=60, T_g=150, T_s=200, det=2, run_seed=0, morph=1, hidden=11, multi_divide=1, norm=1,
           bundle=24, sched="birth2", t2=50, c_axon=1e-4)


def test_wire_recv_receiver_owned_sector_caps_and_cut():
    net = Net(12, 24, 2, 32, 32, 16)
    net.role[(net.role < 0)] = HIDDEN
    i = 6 * 24 + 12
    net.role[i - 24] = SENSOR                                              # a sensor above i: a valid source
    d = _apply(net, [i], WIRE, dy=-1, dx=0, amt=0.4, recv=1)
    assert d[WIRE] == 1 and net.in_cnt[i] == BUNDLE and net.out_cnt[i] == 0
    srcs = net.in_src[i, : net.in_cnt[i]]
    assert all(j // 24 < 6 for j in srcs) and (i - 24) in srcs             # sector dy < 0, sensors included
    net.check()
    net2 = Net(12, 24, 2, 3, 32, 16)                                       # receiver fan-in cap 3
    net2.role[(net2.role < 0)] = HIDDEN
    _apply(net2, [i], WIRE, dy=1, dx=0, recv=1)
    assert net2.in_cnt[i] == 3
    net3 = Net(12, 24, 2, 32, 1, 16)                                       # source fan-out cap 1
    net3.role[(net3.role < 0)] = HIDDEN
    _apply(net3, [i], WIRE, dy=1, dx=0, recv=1)
    _apply(net3, [i + 1], WIRE, dy=1, dx=0, recv=1)
    assert (net3.out_cnt <= 1).all() and net3.in_cnt[i + 1] < BUNDLE
    net3.check()
    k0 = net.in_cnt[i]                                                     # CUT: one of the receiver's own inputs
    j = net.in_src[i, 1]
    _apply(net, [i], CUT, slot=1, recv=1)
    assert net.in_cnt[i] == k0 - 1 and j not in net.in_src[i, : net.in_cnt[i]] and i not in net.out_dst[j, : net.out_cnt[j]]
    net.check()
    s = int(np.flatnonzero(net.role == SENSOR)[0])                         # a sensor decider cannot receive
    a0 = net.n_axons()
    _apply(net, [s], WIRE, dy=1, dx=0, recv=1)
    assert net.n_axons() == a0


def test_wire_recv_obs_slots_and_edit_on_inputs():
    from evo_devo_net.genome.net import build_obs
    net = Net(12, 24, 2, 32, 32, 16)
    net.role[(net.role < 0)] = HIDDEN
    i = 6 * 24 + 12
    _apply(net, [i], WIRE, dy=-1, dx=0, amt=0.4, recv=1)
    net.ema_m[:] = np.arange(net.C) * 1e-3
    obs = np.zeros((1, 22))
    build_obs(np.array([i], np.int64), obs, net.x, net.ema_m, net.ema_v, net.bias, net.born, net.role, net.in_src, net.in_w,
              net.in_cnt, net.out_dst, net.out_cnt, 12, 24, 2, 32, 32, 0, 60, 0, 0.0, 0, net.m, net.chem, 12, 1.0, 3.0, 1)
    for s in range(3):
        assert np.isclose(obs[0, 10 + 2 * s], net.in_w[i, s] / 3.0) and np.isclose(obs[0, 11 + 2 * s], net.ema_m[net.in_src[i, s]])
    j = net.in_src[i, 2]
    w0 = net.in_w[i, 2]
    _apply(net, [i], EDIT_W, slot=2, amt=0.5, recv=1)
    assert np.isclose(net.in_w[i, 2], w0 + 0.25) and net.in_src[i, 2] == j
    net.check()


def test_wire_recv_morph_key_ranked():
    net = Net(12, 24, 2, 32, 32, 16)
    net.role[(net.role < 0)] = HIDDEN
    i = 6 * 24 + 12
    tgt = 5 * 24 + 13
    net.m[tgt] = [1.0, 0, 0, 0]
    _apply(net, [i], WIRE, morph=1, key=(1, 0, 0, 0, 0, 0), bundle=1, recv=1)
    assert net.in_cnt[i] == 1 and net.in_src[i, 0] == tgt


def test_sensor_passive_no_sensor_decisions_and_frozen():
    cfg = GameConfig(**_PX, wire_recv=1, sensor_passive=1)
    th = 3 * cfg.spec().init(2)
    tr = {}
    r = run_episode(th, cfg, 5, trace=tr)
    net = tr["net"]
    assert all((net.role[d] != SENSOR).all() for _, d, _, _ in tr["dec"])
    assert (net.bias[net.sensors] == 0).all() and (net.role[net.sensors] == SENSOR).all()
    assert r["n_policy"] == int(((net.role == MOTOR) | (net.role == HIDDEN)).sum()) == r["N"] - 600
    assert r["n_wired_s"] == int((net.out_cnt[net.sensors] > 0).sum())
    net.check()
    r2 = run_episode(th, GameConfig(**_PX, wire_recv=1), 5)
    assert r2["n_dec"] > r["n_dec"]                                        # without passive sensors: 600 more policy calls


def test_act_softmax_pair_shared_entropy_and_counted():
    from evo_devo_net.genome.minatar_game import softmax_action
    a, h = softmax_action(np.array([0, 0, 5.0, 0, 0, 0]), 100.0, 0.5)
    assert a == 2 and h < 1e-6
    a, h = softmax_action(np.zeros(6), 3.0, 0.99)
    assert a == 5 and abs(h - np.log(6)) < 1e-9
    cfg = GameConfig(**_PX, wire_recv=1, sensor_passive=1, act_softmax=3.0)
    th = 3 * cfg.spec().init(2)
    r1, r2 = run_episode(th, cfg, 5), run_episode(th, cfg, 5)
    for k in ("score", "len_s", "fwd_fl", "learn_fl", "act_H", "act_Hemp"):
        assert r1[k] == r2[k]
    assert r1["act_H"] > 0 and r1["act_Hemp"] > 0
    r0 = run_episode(th, GameConfig(**_PX, wire_recv=1, sensor_passive=1), 5)
    assert r0["act_H"] == 0.0


def test_motor_tile_layout_birth_role_and_group_readout():
    from evo_devo_net.genome.minatar_game import layout, motor_group, motor_rows
    H, W, s, m, h = layout(2, 6, 16, motor_tile=8)
    mr = motor_rows(H, 8)
    assert mr.tolist() == [7, 15, 23, 31, 39]
    assert sorted(motor_group(W)[m % W].tolist()) == list(range(6)) and set((m // W).tolist()) == {23}
    assert not set((h // W).tolist()) & set(mr.tolist()) and not set((s // W).tolist()) & set(mr.tolist())
    cfg = GameConfig(**{**_PX, "motor_tile": 8})
    net = cfg.net()
    assert net.n_axons() == 0 and (net.role == MOTOR).sum() == 6
    assert (net.birth_role.reshape(H, W)[mr] == MOTOR).all() and (net.birth_role.reshape(H, W)[0] == HIDDEN).all()
    g = motor_group(W)
    c1 = 7 * W + 0                                                         # group 0 cell on another motor row (test setup)
    net.role[c1] = MOTOR
    m0 = [c for c in m if g[c % W] == 0][0]
    net.x[m0], net.x[c1] = 0.2, 0.6
    u, fl = net.motor_out()
    assert np.isclose(u[0], 0.4) and fl == 7 + 12
    net.role[[c for c in m if g[c % W] == 3][0]] = -1
    assert net.motor_out()[0][3] == 0.0                                    # empty group: 0
    th = 3 * cfg.spec().init(1)
    tr = {}
    run_episode(th, GameConfig(**{**_PX, "motor_tile": 8, "wire_recv": 1, "sensor_passive": 1}), 3, trace=tr)
    n2 = tr["net"]
    rows = np.flatnonzero(n2.role >= 0) // W
    assert (n2.role[np.flatnonzero(n2.role >= 0)][np.isin(rows, mr)] == MOTOR).all()
    n2.check()


def test_ticks_fwd_counted_steps_once():
    c1 = GameConfig(**_PX, wire_recv=1, sensor_passive=1)
    c3 = GameConfig(**{**_PX, "ticks": 3}, wire_recv=1, sensor_passive=1)
    th = 3 * c1.spec().init(2)
    tr = {}
    r1, r3 = run_episode(th, c1, 5), run_episode(th, c3, 5, trace=tr)
    assert r1["fwd1_fl"] == r1["fwd_fl"]
    assert r3["steps"] == 150 + r3["len_s"] and r3["fwd1_fl"] < r3["fwd_fl"] <= 3 * r3["fwd1_fl"]
    assert all(t < 150 for t, _, _, _ in tr["dec"]) and r3["n_dec"] > 0    # decisions keyed by env step


def test_pixel_flags_off_default():
    d = GameConfig()
    assert (d.wire_recv, d.sensor_passive, d.act_softmax, d.motor_tile, d.ticks) == (0, 0, 0.0, 0, 1)


def test_dopa_sched_extra_calls_capped_and_counted():
    from evo_devo_net.genome.episode import XCALL_GAP
    kw = dict(_PX, wire_recv=1, sensor_passive=1, act_softmax=3.0, motor_tile=8)
    c0, c1 = GameConfig(**kw), GameConfig(**kw, dopa_sched=1)
    th = 3 * c0.spec().init(2)
    for seed in range(8):
        t0, t1 = {}, {}
        r0, r1 = run_episode(th, c0, seed, trace=t0), run_episode(th, c1, seed, trace=t1)
        assert r0["n_xcall"] == r0["n_xev"] == 0 and r0["xops"].sum() == 0
        xd = t1.get("xdec", [])
        assert r1["n_xcall"] == sum(d.size for _, d, _ in xd) == r1["xops"].sum()
        if not xd:
            continue
        assert r1["n_xev"] >= len(xd) and r1["n_dec"] == sum(d.size for _, d, _, _ in t1["dec"])
        tx = xd[0][0]                                                      # identical until the first extra call
        pre0 = [(t, d.tolist()) for t, d, _, _ in t0["dec"] if t <= tx]
        pre1 = [(t, d.tolist()) for t, d, _, _ in t1["dec"] if t <= tx]
        assert pre1[: len(pre0)] == pre0 and len(pre1) == len(pre0) + 1
        reg = {}
        for t, d, _, _ in t1["dec"]:
            reg.setdefault(t, []).append(set(d.tolist()))
        born = {}
        for t, nb in t1.get("born", []):
            for c in nb.tolist():
                born.setdefault(c, []).append(t)
        last = {}
        for t, d, _ in xd:
            assert t < c1.T_g and d.size
            assert len(reg[t]) in (1, 2) and (len(reg[t]) == 1 or not (reg[t][0] & set(d.tolist())))
            for c in d.tolist():
                reborn = any(last.get(c, -1) < b <= t for b in born.get(c, []))
                assert c not in last or reborn or t - last[c] >= XCALL_GAP
                last[c] = t
        t1["net"].check()
        return
    raise AssertionError("no extra calls in 8 episodes")


def test_elig_obs_off_default_and_P():
    assert GameConfig().elig_obs == 0
    kw = dict(_PX, wire_recv=1, sensor_passive=1, act_softmax=3.0, motor_tile=8)
    s0, s1 = GameConfig(**kw).spec(), GameConfig(**kw, elig_obs=1).spec()
    assert s1.obs_dim == s0.obs_dim + 6 and s1.P == s0.P + 6 * 11


def test_elig_update_traces_reset_and_obs():
    from evo_devo_net.genome.net import ELIG_RATE, MOTOR, elig_obs, elig_update
    C = 6
    role = np.array([0, 0, 0, HIDDEN, HIDDEN, -1], np.int8)
    x = np.array([0.5, -1.0, 1.0, 0.8, 0.3, 0.0])
    quiet = np.zeros(C, np.bool_)
    in_src = np.full((C, 4), -1, np.int32)
    in_src[3, :3] = [0, 1, 2]
    in_cnt = np.array([0, 0, 0, 3, 0, 0], np.int32)
    born = np.zeros(C, np.int64)
    nd = np.array([-1, -1, -1, 10, 10, -1], np.int64)
    tr_src = np.full((C, 3), -1, np.int32)
    tr_born = np.full((C, 3), -1, np.int64)
    e1, e2 = np.zeros((C, 3)), np.zeros((C, 3))
    a, K = ELIG_RATE, 40
    for t in range(3):
        fl = elig_update(t, x, role, quiet, in_src, in_cnt, born, nd, K, 0, 100, 2.0, a, tr_src, tr_born, e1, e2)
        assert fl > 0
    ref = 1 - (1 - a) ** 3                                                 # base (10 // 40) * 3 = 0: slots 0, 1, 2
    assert np.allclose(e1[3], ref * x[[0, 1, 2]] * x[3]) and np.allclose(e2[3], 2.0 * e1[3])
    assert (tr_src[4] == -1).all() and (e1[4] == 0).all()                  # no inputs: nothing tracked
    obs = np.zeros((1, 10))
    elig_obs(np.array([3]), obs, 4, in_src, in_cnt, born, 0, tr_src, tr_born, e1, e2)
    assert np.allclose(obs[0, 4::2], e1[3]) and np.allclose(obs[0, 5::2], e2[3])
    elig_obs(np.array([3]), obs, 4, in_src, in_cnt, born, 1, tr_src, tr_born, e1, e2)   # other slots shown: not tracked -> 0
    assert (obs[0, 4:] == 0).all()
    born[1] = 7                                                            # source of slot 1 reborn: reset at next update
    elig_update(3, x, role, quiet, in_src, in_cnt, born, nd, K, 0, 100, 2.0, a, tr_src, tr_born, e1, e2)
    assert np.isclose(e1[3, 1], a * x[1] * x[3]) and np.isclose(e1[3, 0], (1 - (1 - a) ** 4) * x[0] * x[3])
    nd[3] = -1                                                             # no future decision: not updated
    old = e1.copy()
    elig_update(4, x, role, quiet, in_src, in_cnt, born, nd, K, 0, 100, 2.0, a, tr_src, tr_born, e1, e2)
    assert np.array_equal(old, e1)
    role[3] = MOTOR
    nd[3] = 10
    elig_update(5, x, role, quiet, in_src, in_cnt, born, nd, K, 0, 100, 2.0, a, tr_src, tr_born, e1, e2)
    assert not np.array_equal(old, e1)


def test_elig_obs_zero_weights_same_development_counted():
    """elig_obs 1 with zero policy weights on the 6 trace inputs develops exactly as elig_obs 0 (traces only observed);
    the trace ops add to learn_fl; growth length from T_g counted in steps."""
    kw = dict(_PX, wire_recv=1, sensor_passive=1, act_softmax=3.0, motor_tile=8)
    for sched in ("birth2", "k"):
        c0, c1 = GameConfig(**{**kw, "sched": sched}), GameConfig(**{**kw, "sched": sched}, elig_obs=1)
        s0, s1 = c0.spec(), c1.spec()
        for j in range(3):
            th0 = 3 * s0.init(j)
            W1, b1, W2, b2 = s0.unpack(th0)
            th1 = np.concatenate([np.vstack([W1, np.zeros((6, W1.shape[1]))]).ravel(), b1, W2.ravel(), b2])
            assert th1.size == s1.P
            r0, r1 = run_episode(th0, c0, 7 + j), run_episode(th1, c1, 7 + j)
            for k in ("ret", "N", "axons", "n_dec", "fwd_fl", "steps"):
                assert r0[k] == r1[k], k
            assert np.array_equal(r0["done"], r1["done"]) and r1["learn_fl"] > r0["learn_fl"]
            assert r1["steps"] == c1.T_g + r1["len_s"] and r1["grow_q"].sum() == r1["grow_ret"]
    with pytest.raises(AssertionError):
        run_episode(3 * s1.init(0), GameConfig(**{**kw, "wire_recv": 0}, elig_obs=1), 0)


# ---------------------------------------------------------------- G1 rf-wire, G3 hn-id + lat-sig
_RF = dict(env="minatar", H=40, W=60, T_g=150, T_s=150, det=2, run_seed=0, morph=1, hidden=11, multi_divide=1, norm=1,
           bundle=24, sched="birth2", t2=50, c_axon=1e-4, wire_recv=1, sensor_passive=1, motor_tile=8)


def _rf_net():
    return GameConfig(**_RF).net()


def _rf_call(net, i, slot, head, t=5, born0=None, rf_t=None, wm=3.0):
    from evo_devo_net.genome.net import N_OPS_RF, RF_RADII, RF_WIRE, rf_wire_apply
    done, stat = np.zeros(N_OPS_RF, np.int64), np.zeros(3, np.int64)
    rf_t = np.full(net.C, -1, np.int64) if rf_t is None else rf_t
    b0 = np.array([net.born[i] if born0 is None else born0], np.int64)
    fl = rf_wire_apply(np.array([i], np.int64), b0, np.array([RF_WIRE]), np.array([slot]), t, *head, np.array(RF_RADII, np.int64),
                       net.role, net.born, net.m, net.sens_ch, net.in_src, net.in_w, net.in_cnt, net.out_dst, net.out_cnt,
                       net.H, net.W, net.FI, net.FI_m, net.FO, wm, rf_t, done, stat)
    return fl, stat, done, rf_t


def _head(o0, o1, rng=None):
    from evo_devo_net.genome.net import RF_H, RF_IN
    if rng is None:
        return [np.zeros((RF_IN, RF_H)), np.zeros(RF_H), np.zeros((RF_H, 2)), np.array([o0, o1], float)]
    return [rng.standard_normal((RF_IN, RF_H)), rng.standard_normal(RF_H), rng.standard_normal((RF_H, 2)), np.array([o0, o1], float)]


def _disc(net, i, r):
    from evo_devo_net.genome.net import RF_RMAX
    y0, x0 = divmod(i, net.W)
    out = []
    for ey in range(-r, r + 1):
        for ex in range(-r, r + 1):
            yy, xx = y0 + ey, x0 + ex
            if ey * ey + ex * ex <= r * r and (ey, ex) != (0, 0) and 0 <= yy < net.H and 0 <= xx < net.W and net.role[yy * net.W + xx] >= 0:
                out.append((yy * net.W + xx, ey / RF_RMAX, ex / RF_RMAX))
    return out


def test_rf_spec_params_and_head_slice():
    from evo_devo_net.genome.net import RF_HEAD_P, RF_MACS
    c0, c1 = GameConfig(**_RF), GameConfig(**_RF, rf_wire=1)
    s0, s1 = c0.spec(), c1.spec()
    assert s1.n_ops == s0.n_ops + 1 and s1.P == s0.P + RF_HEAD_P + (c0.hidden + 1) and RF_HEAD_P == 66 and RF_MACS == 60
    th = s1.init(3)
    h = s1.head(th)
    assert sum(a.size for a in h) == RF_HEAD_P and np.array_equal(np.concatenate([a.ravel() for a in h]), th[-RF_HEAD_P:])
    with pytest.raises(AssertionError):
        GameConfig(**{**_RF, "sched": "k"}, rf_wire=1).spec() and run_episode(th, GameConfig(**{**_RF, "sched": "k"}, rf_wire=1), 1)


def test_rf_wire_gate_weight_radius_caps_once_and_cost():
    from evo_devo_net.genome.net import RF_CAND_FL, RF_NCLS, RF_RADII, RF_RMAX
    net = _rf_net()
    i = int(np.flatnonzero(net.role == HIDDEN)[3])
    # gate closed: nothing kept, but the HN's one rf-wire of this life is used; cost = scan + every head query
    fl, st, done, rf_t = _rf_call(net, i, 2, _head(0.5, -1.0))
    q = len([c for c in _disc(net, i, RF_RADII[2]) if c[0] != i])
    r = RF_RADII[2]
    assert net.in_cnt[i] == 0 and st[0] == 1 and st[1] == q > 0 and done.sum() == 1
    assert fl == 4 + 4 * (2 * r + 1) ** 2 + q * RF_CAND_FL + 8
    fl2, st2, _, _ = _rf_call(net, i, 2, _head(0.5, 1.0), rf_t=rf_t)       # one per life: second call is a no-op
    assert st2.sum() == 0 and net.in_cnt[i] == 0 and fl2 == 4
    # gate open: weight = w_max tanh(o0), all within radius, stops at fan-in cap; sources' fan-out cap respected
    net = _rf_net()
    fl, st, _, _ = _rf_call(net, i, 2, _head(0.5, 1.0))
    k = net.in_cnt[i]
    assert k == min(q, net.FI) and st[2] == k and np.allclose(net.in_w[i, :k], 3.0 * np.tanh(0.5))
    y0, x0 = divmod(i, net.W)
    for j in net.in_src[i, :k]:
        y, x = divmod(int(j), net.W)
        assert (y - y0) ** 2 + (x - x0) ** 2 <= r * r <= RF_RMAX ** 2
    net.check()
    net = _rf_net()
    net.FO = 0                                                             # every source at its fan-out cap: nothing queried
    _, st, _, _ = _rf_call(net, i, 2, _head(0.5, 1.0))
    assert st[1] == 0 and net.in_cnt[i] == 0
    # random head: kept set and weights match an independent evaluation; source activity is not an input
    rng = np.random.default_rng(0)
    hd = _head(0.1, 0.0, rng)
    res = []
    for xval in (0.0, 0.7):
        net = _rf_net()
        net.m[i] = [0.3, -0.2, 0.5, 0.1]
        net.x[:] = xval
        _rf_call(net, i, 1, hd)
        res.append((net.in_src[i, :net.in_cnt[i]].copy(), net.in_w[i, :net.in_cnt[i]].copy()))
    assert np.array_equal(res[0][0], res[1][0]) and np.array_equal(res[0][1], res[1][1])
    exp = {}
    for j, dy, dx in _disc(net, i, RF_RADII[1]):
        v = np.zeros(2 + RF_NCLS + 4)
        v[0], v[1] = dy, dx
        v[2 + (net.sens_ch[j] if net.role[j] == SENSOR else RF_NCLS - 1)] = 1
        v[2 + RF_NCLS:] = net.m[i]
        o = np.tanh(v @ hd[0] + hd[1]) @ hd[2] + hd[3]
        if o[1] > 0:
            exp[j] = (o[1], 3.0 * np.tanh(o[0]))
    top = sorted(exp, key=lambda j: -exp[j][0])[: net.FI]
    assert set(res[0][0].tolist()) == set(top) and len(top) > 0
    for j, w in zip(*res[0]):
        assert np.isclose(w, exp[int(j)][1])
    # a cell refilled in the same step (born != born before the step) is skipped
    net = _rf_net()
    _, st, _, _ = _rf_call(net, i, 2, _head(0.5, 1.0), born0=-7)
    assert st.sum() == 0 and net.in_cnt[i] == 0


def test_rf_episode_deterministic_frozen_counted():
    cfg = GameConfig(**_RF, rf_wire=1)
    spec = cfg.spec()
    th = 3 * spec.init(4)
    b2 = spec.unpack(th)[3]
    b2[spec.n_ops - 1] = 4.0                                               # favour the RF_WIRE logit
    r1, r2 = run_episode(th, cfg, 9), run_episode(th, cfg, 9)
    for k in ("score", "ret", "N", "axons", "learn_fl", "fwd_fl", "n_rf", "rf_q", "rf_ax", "n_wired_s"):
        assert r1[k] == r2[k]
    from evo_devo_net.genome.net import RF_CAND_FL, RF_WIRE
    assert r1["n_rf"] > 0 and r1["rf_q"] > 0 and r1["done"][RF_WIRE] == r1["n_rf"] and r1["ops"][RF_WIRE] >= r1["n_rf"]
    assert r1["learn_fl"] > r1["rf_q"] * RF_CAND_FL
    assert r1["n_rf"] <= r1["n_ever"]                                      # at most one per HN life
    r0 = run_episode(th[: GameConfig(**_RF).spec().P], GameConfig(**_RF), 9)
    assert r0["n_rf"] == 0


def test_hn_id_hashed_from_seed_and_birth_index_not_parent():
    from evo_devo_net.genome.net import HNID_T
    cfg = GameConfig(**_RF, hn_id=8)
    spec = cfg.spec()
    off = spec.obs_dim - 8
    th = _biased_theta(cfg, 2) * 3
    eps = np.random.default_rng(1).standard_normal(spec.P) * 0.05
    trs = []
    for s in (1, -1):                                                      # antithetic pair: same episode seed
        tr = {}
        run_episode(th + s * eps, cfg, 11, trace=tr)
        trs.append(tr)
        net, bidx = tr["net"], tr["bidx"]
        live = np.flatnonzero(net.role >= 0)
        assert len(set(bidx[live].tolist())) == live.size                   # unique birth indices
        assert (bidx[live[net.born[live] > 0]] >= 622).all()
        nb = np.concatenate([b for _, b in tr["born"]]) if tr["born"] else np.zeros(0, int)
        assert nb.size > 0
        for t, dec, obs in tr["obs"]:
            ok = (net.born[dec] < t) | (t == 0)                            # cell not refilled at or after t
            exp = 2 * hash_uniform(11, HNID_T, bidx[dec[ok]], 8) - 1
            assert np.allclose(obs[ok, off:off + 8], exp)
        ids = 2 * hash_uniform(11, HNID_T, bidx[live], 8) - 1
        assert len({tuple(np.round(v, 12)) for v in ids}) == live.size     # a child's id never equals its parent's
    o0 = [(t, d, o) for t, d, o in trs[0]["obs"] if t == 0][0]
    o1 = [(t, d, o) for t, d, o in trs[1]["obs"] if t == 0][0]
    assert np.array_equal(o0[1], o1[1]) and np.array_equal(o0[2][:, off:], o1[2][:, off:])
    r1, r2 = run_episode(th, cfg, 11), run_episode(th, cfg, 11)
    assert r1["learn_fl"] == r2["learn_fl"] and r1["score"] == r2["score"]


def test_lat_sig_window_radius_and_cost():
    from evo_devo_net.genome.net import LAT_T, lat_obs
    net = _rf_net()
    W = net.W
    i = 20 * W + 30
    net.role[:] = -1
    net.role[i] = HIDDEN
    last_op, last_t = np.zeros(net.C, np.int64), np.full(net.C, -1, np.int64)
    cells = {i - 1: (3, 95), i + 2 * W: (5, 100 - LAT_T), i + 1: (4, 100 - LAT_T - 1), i + 3: (2, 99), i - W: (6, 100), i + W: (1, 98)}
    for c, (o, tt) in cells.items():
        net.role[c] = HIDDEN
        last_op[c], last_t[c] = o, tt
    net.role[i + W] = -1                                                   # dead neighbour: not visible
    obs = np.zeros((1, 20))
    fl = lat_obs(np.array([i], np.int64), obs, 5, 11, 100, net.role, last_op, last_t, net.H, W, 2)
    v = obs[0, 5:16] * 24
    exp = np.zeros(11)
    exp[3] = exp[5] = 1                                                    # in window and radius; i+1 too old, i+3 outside R, i-W same step
    assert np.allclose(v, exp) and obs[0, :5].sum() == 0 and fl > 0


def test_lat_sig_episode_obs_and_determinism():
    cfg = GameConfig(**_RF, rf_wire=1, hn_id=8, lat_sig=1)
    spec = cfg.spec()
    assert spec.obs_dim == GameConfig(**_RF).spec().obs_dim + 8 + cfg.n_op_logits()
    th = 3 * spec.init(6)
    tr = {}
    r1 = run_episode(th, cfg, 13, trace=tr)
    r2 = run_episode(th, cfg, 13)
    assert r1["score"] == r2["score"] and r1["learn_fl"] == r2["learn_fl"]
    lat = np.concatenate([o[:, -cfg.n_op_logits():] for _, _, o in tr["obs"]])
    assert (lat >= 0).all() and (lat.sum(1) <= 1 + 1e-9).all() and lat.sum() > 0
