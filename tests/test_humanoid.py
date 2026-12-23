"""Humanoid adapter (genome/humanoid.py): shapes, I/O layout, determinism, frozen scoring."""
import numpy as np

from evo_devo_net.genome.episode import GameConfig, run_episode
from evo_devo_net.genome.humanoid import ACT_HI, N_ACT, N_OBS, HumanoidBody, obs_table
from evo_devo_net.genome.net import HIDDEN, MOTOR, SENSOR

CFG = dict(H=4, W=1024, R=2, hidden=11, det=2, run_seed=0, norm=1, morph=1, multi_divide=1, sched="birth2",
           bundle=24, env="humanoid", T_g=60, T_s=80)


def test_body_shapes_and_bounds():
    b = HumanoidBody()
    b.reset(np.random.default_rng([5, 0]))
    assert b.sensors().shape == (N_OBS,) and np.isfinite(b.sensors()).all()
    mu, s = obs_table()
    assert mu.shape == s.shape == (N_OBS,) and (s >= 0.1).all()
    assert N_ACT == b.env.action_space.shape[0] and np.allclose(b.env.action_space.high, ACT_HI)
    r = b.step(np.ones(N_ACT))                                             # x = 1 -> action at the upper bound
    assert np.allclose(b.d.ctrl, ACT_HI) and np.isfinite(r)


def test_io_layout():
    cfg = GameConfig(**CFG)
    net = cfg.net()
    assert net.sensors.size == N_OBS and net.motors.size == N_ACT
    assert (net.role[net.sensors] == SENSOR).all() and (net.role[net.motors] == MOTOR).all()
    assert (net.role == SENSOR).sum() == N_OBS and (net.role == MOTOR).sum() == N_ACT
    assert (net.role == HIDDEN).sum() == cfg.n_hidden0
    assert (net.sensors < cfg.W).all() and (net.motors // cfg.W == cfg.H - 1).all()
    assert net.in_cnt.sum() == 0                                           # nothing premade


def test_episode_deterministic_and_counts():
    cfg = GameConfig(**CFG)
    th = 3.0 * cfg.spec().init(0)
    a, b = run_episode(th, cfg, 7), run_episode(th, cfg, 7)
    for k in ("score", "ret", "N", "axons", "steps", "len_s", "n_reset", "n_dec", "fwd_fl", "learn_fl"):
        assert a[k] == b[k], k
    assert a["steps"] == cfg.T_g + a["len_s"] and 1 <= a["len_s"] <= cfg.T_s
    c = run_episode(th, cfg, 8)
    assert c["ret"] != a["ret"]                                            # new episode seed, new reset


def test_obs_lazy_tracks_only_pending_deciders():
    base = dict(CFG, T_g=150, sensor_passive=1, wire_recv=1)
    cfg0, cfg1 = GameConfig(**base), GameConfig(**dict(base, obs_lazy=1))
    th = 3.0 * cfg0.spec().init(1)
    t0, t1 = {}, {}
    a, b = run_episode(th, cfg0, 7, trace=t0), run_episode(th, cfg1, 7, trace=t1)
    assert b["obs_fl"] < a["obs_fl"] and b["learn_fl"] - b["obs_fl"] > 0
    n0, n1 = t0["net"], t1["net"]
    assert (n0.ema_m[n0.sensors] != 0).any() and (n1.ema_m[n1.sensors] == 0).all()   # sensors keep no stats
    # first decisions (t = 0: own stats from one update, no input slots yet) see identical observations
    assert np.array_equal(t0["dec"][0][1], t1["dec"][0][1]) and np.array_equal(t0["dec"][0][2], t1["dec"][0][2])
    c = run_episode(th, cfg1, 7)
    for k in ("score", "N", "axons", "learn_fl", "obs_fl", "fwd_fl"):
        assert b[k] == c[k], k


def test_obs_lazy_slot_shows_current_activity():
    from evo_devo_net.genome.net import build_obs
    from evo_devo_net.genome.episode import OBS_DIM, OBS_MORPH
    net = GameConfig(**dict(CFG, wire_recv=1)).net()
    h = int(np.flatnonzero(net.role == HIDDEN)[0])
    s = int(net.sensors[0])
    net.in_src[h, 0], net.in_w[h, 0], net.in_cnt[h] = s, 1.0, 1
    net.out_dst[s, 0], net.out_cnt[s] = h, 1
    net.x[s], net.ema_m[s] = 0.7, -0.3
    out = []
    for lazy in (0, 1):
        obs = np.zeros((1, OBS_DIM + OBS_MORPH))
        build_obs(np.array([h]), obs, net.x, net.ema_m, net.ema_v, net.bias, net.born, net.role, net.in_src, net.in_w,
                  net.in_cnt, net.out_dst, net.out_cnt, 4, 1024, 2, 32, 32, 5, 60, 0, 0.0, 1, net.m, net.chem, net.cx,
                  net.pos_scale, 3.0, 1, lazy)
        out.append(obs[0, 11])
    assert out == [-0.3, 0.7]


def test_net_forward_excludes_encoding_and_action_scaling():
    cfg = GameConfig(**dict(CFG, sensor_passive=1, wire_recv=1, obs_lazy=1))
    r = run_episode(3.0 * cfg.spec().init(0), cfg, 7)
    assert r["enc_fl"] == 2 * N_OBS * r["steps"]                           # tanh(obs) per sensor per step
    assert r["act_fl"] == N_ACT * r["steps"]                               # 0.4 x motor per step
    assert r["fwd_net_fl"] == r["fwd_fl"] - r["enc_fl"] - r["act_fl"] > 0
    import train_genome as tg
    tg._NETC[:] = [0] * 6
    msg = tg.net_cost([r], es_fl=10)
    lrn = r["learn_fl"] + 10
    assert f"ratio_net {lrn / r['fwd_net_fl']:.3f} ratio_net_cum {lrn / r['fwd_net_fl']:.3f}" in msg
    assert tg._NETC[0] == tg._NETC[2] + tg._NETC[3] + tg._NETC[4] + tg._NETC[5]


ARBOR = dict(CFG, sensor_passive=1, wire_recv=1, obs_lazy=1, sched="birth1", op_set="divwire", wire_R=4, FI=32)


def test_op_set_divwire_only_divide_or_wire():
    from evo_devo_net.genome.net import DIVIDE, WIRE
    cfg = GameConfig(**ARBOR)
    spec = cfg.spec()
    assert spec.P == GameConfig(**dict(ARBOR, op_set="all", wire_R=0)).spec().P   # P unchanged
    for j in range(4):
        tr = {}
        r = run_episode(3.0 * spec.init(j), cfg, 7, trace=tr)
        ops = np.concatenate([d[2] for d in tr["dec"]])
        assert ops.size and set(np.unique(ops)) <= {DIVIDE, WIRE}
        assert r["ops"].sum() == r["ops"][DIVIDE] + r["ops"][WIRE]


def _wire_one(wR, FI, n_src):
    """One hidden HN with n_src live hidden HNs placed at distance 3 in its row; receiver-owned WIRE, full bundle."""
    from evo_devo_net.genome.net import WIRE, apply_ops, HIDDEN as HID
    net = GameConfig(**dict(CFG, wire_recv=1, FI=FI)).net()
    H, W = 4, 1024
    i = 1 * W + 100
    net.role[i] = HID
    srcs = [y * W + 100 + dx for y in (1, 2) for dx in range(3, 3 + n_src // 2)]   # |dx| >= 3: outside R = 2
    net.role[np.array(srcs)] = HID
    done = np.zeros(10, np.int64)
    no = np.zeros(0, np.int64)
    fl = apply_ops(np.array([i]), np.array([WIRE]), np.zeros(1, np.int64), np.zeros(1, np.int64), np.ones(1, np.int64),
                   np.ones(1), net.x, net.ema_m, net.ema_v, net.bias, net.born, net.role, net.in_src, net.in_w, net.in_cnt,
                   net.out_dst, net.out_cnt, H, W, 2, FI, 32, 0, 0, done, net.quiet, net.birth_role, 0, net.FI_m, 1,
                   net.m, net.chem, np.zeros((1, 4)), np.zeros((1, 6)), no, no, np.zeros(1, np.int64),
                   np.array([64]), 3.0, 1, wR)
    return int(net.in_cnt[i]), fl, set(net.in_src[i, :net.in_cnt[i]].tolist()) <= set(srcs)


def test_wire_radius_and_fanin_cap():
    n0, f0, _ = _wire_one(0, 32, 4)                                        # R = 2: sources at dx >= 3 unreachable
    n4, f4, ok = _wire_one(4, 32, 4)                                       # wire_R 4: dx 3, 4 reachable
    assert n0 == 0 and n4 == 4 and ok
    assert f4 > f0                                                         # larger scan counted
    nc, _, _ = _wire_one(4, 3, 4)
    assert nc == 3                                                         # fan-in cap binds


# ---- G2 --io-fold 1 (compact I/O fold) and G3 --contact-dec 1 (contact-triggered decision)
FOLD = dict(CFG, H=13, W=256, io_fold=1, sensor_passive=1, wire_recv=1, obs_lazy=1)


def test_io_fold_layout_and_reach():
    from evo_devo_net.genome.humanoid import FOLD_COLS, fold_cells, fold_reach
    cfg = GameConfig(**FOLD)
    net = cfg.net()
    s, m, h = fold_cells(13, 256)
    assert np.array_equal(net.sensors, s) and np.array_equal(net.motors, m)
    assert (net.role == SENSOR).sum() == N_OBS and (net.role == MOTOR).sum() == N_ACT and (net.role == HIDDEN).sum() == 16
    assert set(np.flatnonzero(net.role == HIDDEN).tolist()) == set(h.tolist())
    assert net.in_cnt.sum() == 0 and net.out_cnt.sum() == 0                # seed HNs start with no axons
    k = np.arange(N_OBS)
    ys, xs = net.sensors // 256, net.sensors % 256
    assert (ys != 6).all() and ys.max() == 12 and np.array_equal(xs - xs.min(), k % FOLD_COLS)   # row-major obs order
    assert np.array_equal(np.where(ys > 6, ys - 1, ys), k // FOLD_COLS)
    assert (net.motors // 256 == 6).all() and (h // 256 == 6).all() and np.all(np.diff(net.motors) == 1)
    hx = np.sort(h % 256)
    assert hx[7] + 1 == net.motors[0] % 256 and hx[8] - 1 == net.motors[-1] % 256   # next to the motors, 8 each side
    assert np.array_equal(fold_reach(13, 256, 2), np.arange(116, 232))     # rows 4, 5, 7, 8 of the block
    assert np.array_equal(fold_reach(13, 256, 4), np.arange(58, 290))
    for w in (256, 2048):                                                  # function of the obs index only (W shifts, cx-relative)
        a, b, c = fold_cells(13, w)
        assert np.array_equal(a % w - w // 2, s % 256 - 128) and np.array_equal(a // w, s // 256)
    try:
        GameConfig(**dict(FOLD, H=12)).net()
        assert False
    except AssertionError as e:
        assert "H >= 13" in str(e)


def test_io_fold_wire_reaches_sensors_deterministic():
    from evo_devo_net.genome.net import WIRE
    cfg = GameConfig(**dict(FOLD, T_g=120))
    spec = cfg.spec()
    th = 3.0 * spec.init(2)
    a, b = run_episode(th, cfg, 7), run_episode(th, cfg, 7)
    for k in ("score", "ret", "N", "axons", "steps", "n_dec", "fwd_fl", "learn_fl", "pol_fl", "n_cdec"):
        assert a[k] == b[k], k
    assert a["n_cdec"] == 0


def _contact_net():
    """Fold net; returns net, the cfg and a hidden HN next to the motors."""
    cfg = GameConfig(**dict(FOLD, contact_dec=1))
    return cfg, cfg.net()


def test_contact_trigger_refractory_and_sensor_exclusion():
    from evo_devo_net.genome.net import CONTACT_NEVER, CONTACT_REF, contact_trigger
    cfg, net = _contact_net()
    W = cfg.W
    m0 = int(net.motors[8])                                                # middle motor: its window holds sensors and motors only
    first = np.zeros(net.C, np.int64)                                      # seed HNs: first decision at 0, second at t2
    ctrig = np.full(net.C, CONTACT_NEVER, np.int64)
    out = np.empty(64, np.int64)
    cell = np.array([m0])
    n, fl = contact_trigger(cell, 10, cfg.H, W, cfg.R, net.role, net.quiet, first, cfg.t2, 0, ctrig, CONTACT_REF, out)
    got = set(out[:n].tolist())
    want = {int(j) for j in np.concatenate([net.motors, np.flatnonzero(net.role == HIDDEN)])
            if j != m0 and abs(j // W - m0 // W) <= 2 and abs(j % W - m0 % W) <= 2}
    assert got == want and len(want) == 4                                  # 4 neighbour motors; no sensors (20 in the window)
    assert (net.role[out[:n]] != SENSOR).all() and fl > 0
    assert (ctrig[out[:n]] == 11).all()
    n2, _ = contact_trigger(cell, 10 + CONTACT_REF - 1, cfg.H, W, cfg.R, net.role, net.quiet, first, cfg.t2, 0, ctrig, CONTACT_REF, out)
    assert n2 == 0                                                         # refractory: 99 steps after the last triggered call
    n3, _ = contact_trigger(cell, 10 + CONTACT_REF, cfg.H, W, cfg.R, net.role, net.quiet, first, cfg.t2, 0, ctrig, CONTACT_REF, out)
    assert set(out[:n3].tolist()) == want                                  # 100 steps later: triggered again
    ctrig[:] = CONTACT_NEVER
    n4, _ = contact_trigger(cell, cfg.t2 - 1, cfg.H, W, cfg.R, net.role, net.quiet, first, cfg.t2, 0, ctrig, CONTACT_REF, out)
    assert n4 == 0                                                         # already decides at t + 1 (birth2 second call)
    q = np.array(sorted(want))[0]
    net.quiet[q] = True
    n5, _ = contact_trigger(cell, 10, cfg.H, W, cfg.R, net.role, net.quiet, first, cfg.t2, 0, ctrig, CONTACT_REF, out)
    assert q not in set(out[:n5].tolist()) and n5 == 3                     # quiescent HNs are not triggered


def test_contact_dec_episode_deterministic_and_counted():
    cfg0 = GameConfig(**dict(FOLD, T_g=150))
    cfg1 = GameConfig(**dict(FOLD, T_g=150, contact_dec=1))
    spec = cfg1.spec()
    assert spec.P == cfg0.spec().P                                         # no new parameters
    hit = 0
    for j in range(6):
        th = 3.0 * spec.init(j)
        tr = {}
        a, b = run_episode(th, cfg1, 7, trace=tr), run_episode(th, cfg1, 7)
        for k in ("score", "ret", "N", "axons", "n_dec", "n_cdec", "fwd_fl", "learn_fl", "pol_fl"):
            assert a[k] == b[k], k
        z = run_episode(th, cfg0, 7)
        assert z["n_cdec"] == 0
        if a["n_cdec"]:
            hit += 1
            net = tr["net"]
            trig = np.concatenate([c for _, c in tr["ctrig"]])
            assert (net.role[trig] != SENSOR).all()
            # every triggered cell decides at t + 1 (the trigger runs after the step's last ops)
            dec_at = {}
            for t, d, _, _ in tr["dec"]:
                dec_at[t] = set(d.tolist())
            for t, c in tr["ctrig"]:
                for x in c.tolist():
                    assert t + 1 >= cfg1.T_g or x in dec_at.get(t + 1, set())
            # pol_fl counts every call (scheduled + triggered)
            assert a["pol_fl"] == a["n_dec"] * (spec.flops + (4 if spec.n_count else 0))
            assert a["n_dec"] > a["n_cdec"]
            # refractory per HN: triggered calls of one cell are >= CONTACT_REF apart
            from evo_devo_net.genome.net import CONTACT_REF
            last = {}
            for t, c in tr["ctrig"]:
                for x in c.tolist():
                    assert x not in last or t - last[x] >= CONTACT_REF or net.born[x] > last[x]
                    last[x] = t
    assert hit > 0, "no genome triggered a contact decision"
