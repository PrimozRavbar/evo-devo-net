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
