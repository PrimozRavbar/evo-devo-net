"""Closed-loop exploration tasks for the devnet game (design C, coordinator 2026-12-27): the animal acts in
the real environment; designated motor HNs' states ARE the actions (fixed I/O layout, game rule); no
trained head. Env side only; the game side is evo_devo_net/devnet/closed.py.

Single-env interface: env = make(task, seed); u = env.reset() -> (din,) float64; u, r, done =
env.step(y) with y = (n_out,) motor readout (mean state of the motor HNs of each group). Discrete
tasks take argmax(y) (ties -> lowest index); continuous tasks take clip(y, -1, 1). The k-th reset of
an env made with seed s uses env seed s * 1000 + k (deterministic episode sequence).

Tasks:
  fourrooms / doorkey8 / memory13: MiniGrid-FourRooms-v0 / DoorKey-8x8-v0 / MemoryS13Random-v0
    (minigrid 3.3.0), partial 7x7 egocentric view, per cell one-hot of the object over the 7 kinds these
    envs contain (unseen, empty, wall, door, key, ball, goal; anything else -> unseen) + door state
    (open / closed / locked) = 10 channels; colour dropped (no task here depends on it); 49 cells + one
    10-channel group with the direction one-hot = din 500 (--in-layout group --in-C 5 or 10: a group
    never straddles two cells); 7 actions; reward 1 - 0.9 t / max_steps on success, else 0; max_steps
    100 / 640 / 845.
  waterworld: PettingZoo SISL waterworld_v4, 1 pursuer (tasks2/waterworld.py encoding, din 182), 2-d thrust.
CONTROL references (runs/explore_gap/, seed 0, 15 min / 1 thread; ret50 = last 50 training episodes):
  fourrooms: PPO GRU64 0.596 (1.15M steps), random ESN256 + PPO head 0.243 at 500k steps.
  waterworld: PPO GRU64 +0.81, ESN256 + head -25.4, uniform random -148.0, zero thrust +18.73 (32 eps).
"""
from __future__ import annotations

import numpy as np

MG = {"fourrooms": "MiniGrid-FourRooms-v0", "doorkey8": "MiniGrid-DoorKey-8x8-v0",
      "memory13": "MiniGrid-MemoryS13Random-v0"}
TASKS = {**{k: dict(din=500, n_out=7, discrete=True) for k in MG},
         "waterworld": dict(din=182, n_out=2, discrete=False)}


def is_closed(task):
    return task in TASKS


_OBJ = np.zeros(11, np.int64)          # minigrid OBJECT_TO_IDX -> compact kind (0 unseen)
for _i, _k in ((1, 1), (2, 2), (4, 3), (5, 4), (6, 5), (8, 6)):
    _OBJ[_i] = _k


def mg_encode(o):
    flat = o["image"].reshape(49, 3)
    x = np.zeros((50, 10))
    c = np.arange(49)
    x[c, _OBJ[flat[:, 0]]] = 1
    door = flat[:, 0] == 4
    x[c[door], 7 + np.minimum(flat[door, 2], 2)] = 1
    x[49, o["direction"]] = 1
    return x.ravel()


class MiniGridEnv:
    def __init__(self, task, seed):
        import gymnasium as gym
        import minigrid  # noqa: F401
        self.env = gym.make(MG[task])
        self.seed, self.k = int(seed), 0

    def reset(self):
        o, _ = self.env.reset(seed=self.seed * 1000 + self.k)
        self.k += 1
        return mg_encode(o)

    def step(self, y):
        o, r, te, tr, _ = self.env.step(int(np.argmax(y)))
        return mg_encode(o), float(r), bool(te or tr)


class WaterWorldEnv:
    def __init__(self, seed):
        from evo_devo_net.tasks2 import waterworld as WW
        self.seed, self.k = int(seed), 0
        self.b = WW.Batch(1, 0)

    def reset(self):
        self.b.seed = self.seed * 1000 + self.k          # episode k: env seed (s*1000+k)*1000
        self.k += 1
        return self.b.reset()[0]

    def step(self, y):
        u, r, done = self.b.step(np.clip(np.asarray(y, np.float64), -1, 1)[None])
        return u[0], float(r[0]), bool(done)


def make(task, seed):
    return WaterWorldEnv(seed) if task == "waterworld" else MiniGridEnv(task, seed)


def readout_flops(n_motor, n_out):
    """Motor readout per step: group sums + means (n_motor + n_out) and argmax / clip (n_out)."""
    return n_motor + 2 * n_out
