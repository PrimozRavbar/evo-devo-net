"""Cued-Switching Cheetah: switching schedule, per-task reward, variant B cue masking, hypernet world wiring."""
import numpy as np
import torch

from evo_devo_net.scale.csc import CSCEnv, CueSchedule, csc_reward


def test_schedule_intervals_and_switches():
    s = CueSchedule(4000, np.random.default_rng(0), "A", mean=1000, min_steps=300)
    iv = s.left.copy()
    assert iv.min() >= 300 and abs(iv.mean() - 1000) < 40
    task0 = s.task.copy()
    for _ in range(299):                                                    # nothing is due before min steps
        s.tick()
        assert not s.boundary().any()
    assert (s.task == task0).all()
    for _ in range(5000):
        s.tick()
        due = s.boundary()
        assert (s.since[due] == 0).all()
    assert s.switches > 4000 * 3


def test_switch_only_at_boundaries_and_to_a_different_task():
    s = CueSchedule(64, np.random.default_rng(1), "A", mean=400, min_steps=300)
    for _ in range(3000):                                                   # ticks without a boundary: no switch
        s.tick()
    before = s.task.copy()
    due = s.left <= 0
    assert due.all()
    s.boundary()
    assert (s.task != before).all() and (s.left >= 300).all()


def test_reward_per_task():
    u = np.full((4, 6), 0.5)
    vx = np.array([2.0, 2.0, 2.0, -1.5])
    r = csc_reward(np.array([0, 1, 2, 3]), vx, u)
    ctrl = 0.1 * 6 * 0.25
    np.testing.assert_allclose(r, [2.0 - ctrl, -2.0 - ctrl, -0.5 - ctrl, 0.0 - ctrl])


def test_cue_variant_A_always_on():
    s = CueSchedule(8, np.random.default_rng(2), "A")
    for _ in range(100):
        c = s.cue()
        assert (c.sum(1) == 1).all() and (c.argmax(1) == s.task).all()
        s.tick()
        s.boundary()


def test_cue_variant_B_masked_after_cue_steps():
    s = CueSchedule(8, np.random.default_rng(3), "B", mean=1000, min_steps=300, cue_steps=20)
    for k in range(25):
        c = s.cue()
        if k < 20:
            assert (c.sum(1) == 1).all() and (c.argmax(1) == s.task).all()
        else:
            assert (c == 0).all()
        s.tick()
    s.left[:] = 0
    s.boundary()                                                            # a switch: the cue comes back
    assert (s.cue().argmax(1) == s.task).all() and (s.cue().sum(1) == 1).all()
    for _ in range(20):
        s.tick()
    assert (s.cue() == 0).all()
    s.new_body(np.array([True] + [False] * 7))                              # a new body: cue on again, for that env only
    c = s.cue()
    assert c[0].sum() == 1 and (c[1:] == 0).all()


def test_standalone_env_reward_matches_task():
    env = CSCEnv(2, seed=0, variant="B", ep_steps=50)
    o = env.reset()
    assert o.shape == (2, 21) and (o[:, 17:].sum(1) == 1).all()
    for _ in range(60):
        task = env.sched.task.copy()
        x0 = np.array([d.qpos[0] for d in env.d])
        o, r, done, t = env.step(np.zeros((2, 6)))
        assert (t == task).all()
        if not done.any():
            vx = (np.array([d.qpos[0] for d in env.d]) - x0) / env.dt
            np.testing.assert_allclose(r, csc_reward(task, vx, np.zeros((2, 6))))


def test_hypernet_world_csc():
    from evo_devo_net.scale.cheetah import CheetahEnv
    from evo_devo_net.scale.config import ScaleEnvConfig
    cfg = ScaleEnvConfig(n_agents=48, n_sensors=21, world="cheetah", grad_features=False, learn_steps=0, eval_every=1,
                         growth_steps=3, seg_steps=10, task="csc", csc_variant="B", csc_mean=40, csc_min=15, csc_cue_steps=5)
    env = CheetahEnv(cfg, 2, torch.device("cpu"), seed=0)
    assert env.S == 21 and torch.allclose(env.port[17:21, 2], torch.tensor(0.5))
    env.reset()                                                             # (runs a first segment: B's cue is off by now)
    assert (env._obs()[:, 17:] == 0).all()
    env.cue.new_body()
    s = env._obs()
    assert torch.allclose(s[:, 17:].sum(1), torch.tensor(np.tanh(1.0), dtype=torch.float32))
    sw = []
    for k in range(30):                                                     # switches land only on multiples of seg_steps
        before = env.cue.task.copy()
        env._act(torch.zeros(2, 6))
        if (env.cue.task != before).any():
            sw.append(env.csc_k)
    assert sw and all(k % 10 == 0 for k in sw)
    env.reset(layout_seed=1)
    n = torch.zeros(2, 48, dtype=torch.long)
    for _ in range(env.T):                                                  # op 3 (NOOP-like, as in test_scale) for a chunk
        _, _, _, _, info = env.step(n + 3, n, torch.zeros(2, 48))
    assert {"ret_fwd", "ret_bwd", "ret_f15", "ret_b15"} <= set(info)
    seen = [k for k in ("ret_fwd", "ret_bwd", "ret_f15", "ret_b15") if np.isfinite(info[k])]
    assert seen
