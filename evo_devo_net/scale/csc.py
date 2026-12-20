"""Cued-Switching Cheetah (CSC): the HalfCheetah body with 4 tasks and a cue (docs/game_queue.md).

Tasks: 0 fwd (run forward), 1 bwd (run backward), 2 f15 (forward at 1.5 m/s), 3 b15 (backward at 1.5 m/s).
Reward per control step (sgn = +1 forward tasks, -1 backward tasks; u the torques):
  run   tasks: sgn * vx - 0.1 sum u^2
  speed tasks: -|sgn * vx - 1.5| - 0.1 sum u^2
Switching (rule of the world, not a learner): each env holds its task for an interval min + Geometric with mean
`mean` control steps in all; when the interval is over, the task changes at the next allowed boundary (segment
boundary for the hypernet, any step when seg = 1) to one of the 3 other tasks, uniformly.
Cue: a one-hot of the task on 4 extra sensors. Variant A: always on. Variant B: on only for the first
`cue_steps` control steps after a switch, the first draw, and a body reset (the net state / GRU memory is cleared
with the body, so a new body is a new trial), then all zero (the task must be remembered).
Numpy only; shared by the hypernet world (cheetah.py, --task csc) and the CONTROL baselines (baselines/csc_*.py).
"""
from __future__ import annotations

import numpy as np

TASKS = ("fwd", "bwd", "f15", "b15")
N_TASKS = 4
SGN = np.array([1.0, -1.0, 1.0, -1.0])
SPEED = np.array([False, False, True, True])
TARGET_V = 1.5
CTRL_COST = 0.1


def csc_reward(task, vx, u):
    """task (B,) int, vx (B,) forward velocity, u (B, 6) torques -> rewards (B,)."""
    task = np.asarray(task)
    sv = SGN[task] * np.asarray(vx, dtype=np.float64)
    r = np.where(SPEED[task], -np.abs(sv - TARGET_V), sv)
    return r - CTRL_COST * np.square(np.asarray(u, dtype=np.float64)).sum(-1)


class CueSchedule:
    """Per-env task, switch countdown and cue; advanced by the world once per control step."""

    def __init__(self, n_envs: int, rng: np.random.Generator, variant: str = "A", mean: int = 1000,
                 min_steps: int = 300, cue_steps: int = 20):
        assert variant in ("A", "B"), "csc variant must be A or B"
        assert mean > min_steps >= 1
        self.B, self.rng, self.variant = n_envs, rng, variant
        self.mean, self.min, self.cue_steps = mean, min_steps, cue_steps
        self.p = 1.0 / (mean - min_steps + 1)                              # min - 1 + Geometric(p): mean = mean
        self.task = rng.integers(0, N_TASKS, n_envs)
        self.left = self._interval(n_envs)                                 # control steps until a switch is due
        self.since = np.zeros(n_envs, dtype=np.int64)                      # control steps since the last switch
        self.cue_t = np.zeros(n_envs, dtype=np.int64)                      # control steps since the cue came on (B)
        self.switches = 0

    def _interval(self, n):
        return self.min - 1 + self.rng.geometric(self.p, n)

    def cue(self) -> np.ndarray:
        """(B, 4) one-hot cue for the current step."""
        c = np.zeros((self.B, N_TASKS))
        on = np.ones(self.B, dtype=bool) if self.variant == "A" else self.cue_t < self.cue_steps
        c[np.arange(self.B)[on], self.task[on]] = 1.0
        return c

    def tick(self):
        """One control step has passed."""
        self.left -= 1
        self.since += 1
        self.cue_t += 1

    def new_body(self, mask=None):
        """Bodies restarted (all, or where mask): the cue comes on again (variant B)."""
        if mask is None:
            self.cue_t[:] = 0
        else:
            self.cue_t[mask] = 0

    def boundary(self):
        """An allowed switch point: envs whose interval is over get a new (different) task."""
        due = self.left <= 0
        n = int(due.sum())
        if n:
            self.task[due] = (self.task[due] + self.rng.integers(1, N_TASKS, n)) % N_TASKS
            self.left[due] = self._interval(n)
            self.since[due] = 0
            self.cue_t[due] = 0
            self.switches += n
        return due


class TaskReturns:
    """Per-task mean reward per step x 1000 (a per-1000-step return), accumulated over a window."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.s, self.n = np.zeros(N_TASKS), np.zeros(N_TASKS)

    def add(self, task, r):
        np.add.at(self.s, np.asarray(task), np.asarray(r, dtype=np.float64))
        np.add.at(self.n, np.asarray(task), 1.0)

    def result(self, steps: int = 1000) -> dict:
        return {f"ret_{k}": (steps * self.s[i] / self.n[i] if self.n[i] > 0 else float("nan")) for i, k in enumerate(TASKS)}


class CSCEnv:
    """Standalone vectorised CSC env on raw MuJoCo (for the CONTROL baselines). Observation: the 17 cheetah
    observations (qpos[1:], qvel; raw, unscaled) + the 4 cue sensors = 21. Episodes of ep_steps control steps;
    the task schedule runs on across body resets; a switch can happen at any step (seg = 1)."""

    def __init__(self, n_envs: int = 1, seed: int = 0, variant: str = "A", mean: int = 1000, min_steps: int = 300,
                 cue_steps: int = 20, ep_steps: int = 1000):
        import mujoco
        from .cheetah import FRAME_SKIP, RESET_NOISE, _model_path
        self.mujoco, self.frame_skip, self.noise = mujoco, FRAME_SKIP, RESET_NOISE
        self.m = mujoco.MjModel.from_xml_path(_model_path())
        self.d = [mujoco.MjData(self.m) for _ in range(n_envs)]
        self.dt = self.m.opt.timestep * FRAME_SKIP
        self.B, self.ep_steps = n_envs, ep_steps
        self.rng = np.random.default_rng(seed)
        self.sched = CueSchedule(n_envs, self.rng, variant, mean, min_steps, cue_steps)
        self.obs_dim, self.act_dim = 21, 6
        self.t = np.zeros(n_envs, dtype=np.int64)

    def _reset_body(self, b):
        m, d = self.m, self.d[b]
        self.mujoco.mj_resetData(m, d)
        d.qpos[:] = m.qpos0 + self.rng.uniform(-self.noise, self.noise, m.nq)
        d.qvel[:] = self.noise * self.rng.standard_normal(m.nv)
        self.mujoco.mj_forward(m, d)
        self.t[b] = 0
        self.sched.new_body(b)

    def reseed(self, seed: int):
        """A fresh rng and task schedule (ARS: the same schedule and body noise for a +/- pair)."""
        s = self.sched
        self.rng = np.random.default_rng(seed)
        self.sched = CueSchedule(self.B, self.rng, s.variant, s.mean, s.min, s.cue_steps)

    def _obs(self):
        body = np.stack([np.concatenate([d.qpos[1:], d.qvel]) for d in self.d])
        return np.concatenate([body, self.sched.cue()], -1)

    def reset(self):
        for b in range(self.B):
            self._reset_body(b)
        return self._obs()

    def step(self, u):
        """u (B, 6), clipped to [-1, 1]. Returns obs (B, 21), reward (B,), done (B,), task of the step (B,)."""
        u = np.clip(np.asarray(u, dtype=np.float64), -1.0, 1.0)
        vx = np.empty(self.B)
        for b, d in enumerate(self.d):
            x0 = d.qpos[0]
            d.ctrl[:] = u[b]
            self.mujoco.mj_step(self.m, d, self.frame_skip)
            vx[b] = (d.qpos[0] - x0) / self.dt
        task = self.sched.task.copy()
        r = csc_reward(task, vx, u)
        self.sched.tick()
        self.sched.boundary()
        self.t += 1
        done = self.t >= self.ep_steps
        for b in np.nonzero(done)[0]:
            self._reset_body(b)
        return self._obs(), r, done, task
