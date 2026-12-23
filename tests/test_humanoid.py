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
