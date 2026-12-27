"""Waterworld (PettingZoo SISL waterworld_v4, single pursuer) as a closed-loop task for the devnet game
(design C, coordinator 2026-12-27): designated motor HNs' states ARE the actions (fixed linear I/O
layout = game rule, no trained head); development runs inside real Waterworld episodes with the
reward as global dopamine; score = closed-loop return, no post-dev training. This module is the
env side only (no game code).

Env: waterworld_v4.parallel_env(n_pursuers=1, n_coop=1), all other parameters default (30 sensors,
range 0.2, 5 food (+10), 10 poison (-1), 1 obstacle, thrust penalty -0.5 |a|, max_cycles 500, no
early termination). pettingzoo 1.24.3 + pymunk 6 (waterworld was removed from pettingzoo >= 1.26);
numpy-2 scalar fix patched (baselines/tasks/explore_envs._patch_waterworld). Episode j of a batch
from seed s is reset with seed s * 1000 + j (deterministic).
Input encoding (fixed I/O game rule, DIN = 182): the 240 sensor channels minus the 60 other-pursuer
channels (always 0 with one pursuer); distance channels (obstacle, barrier, food, poison: raw 1 =
nothing in range) as proximity clip(1 - d, 0, 1.5) (0 = nothing sensed); velocity channels raw; then
the 2 collision flags (food, poison). Action: 2-d thrust = clip(y, -1, 1) of the 2 motor outputs.
CONTROL references (baselines/explore_gap.py, seed 0, 15 min/1 thread): random policy ret50 -148.0,
PPO GRU64 +0.81, random ESN256 + PPO head -25.4, ESN1024 + head -51.0 (runs/explore_gap/).
"""
from __future__ import annotations

import numpy as np

T_EP = 500
DIN = 182
DOUT = 2
WW_SEED = 7171                       # fixed data seed of the reported TEST
_DIST = [slice(0, 30), slice(30, 60), slice(60, 90), slice(120, 150)]
_VEL = [slice(90, 120), slice(150, 180)]


def encode(o):
    """(B, 242) raw obs -> (B, DIN) net input."""
    o = np.asarray(o, np.float64)
    parts = [np.clip(1.0 - o[:, s], 0.0, 1.5) for s in _DIST] + [o[:, s] for s in _VEL] + [o[:, 240:242]]
    return np.concatenate(parts, 1)


class Batch:
    """B independent Waterworld episodes (seed * 1000 + j). reset() -> u (B, DIN);
    step(y (B, 2)) -> (u, r (B,), done bool) ; done after T_EP steps (all episodes together)."""

    def __init__(self, B, seed):
        from baselines.tasks.explore_envs import _patch_waterworld
        _patch_waterworld()
        from pettingzoo.sisl import waterworld_v4
        self.B, self.seed = B, int(seed)
        self.envs = [waterworld_v4.parallel_env(n_pursuers=1, n_coop=1) for _ in range(B)]
        self.t = 0

    def reset(self):
        self.t = 0
        return encode(np.stack([e.reset(seed=self.seed * 1000 + j)[0]["pursuer_0"]
                                for j, e in enumerate(self.envs)]))

    def step(self, y):
        a = np.clip(np.asarray(y, np.float64).reshape(self.B, DOUT), -1, 1).astype(np.float32)
        O, R = [], np.zeros(self.B)
        for j, e in enumerate(self.envs):
            o, r, te, tr, _ = e.step({"pursuer_0": a[j]})
            R[j] = r["pursuer_0"]
            O.append(o["pursuer_0"])
        self.t += 1
        return encode(np.stack(O)), R, self.t >= T_EP


def run_closed(policy, B, seed):
    """policy(u (B, DIN)) -> y (B, 2), called once per step (the caller resets its own state).
    Returns per-episode returns (B,)."""
    env = Batch(B, seed)
    u = env.reset()
    R = np.zeros(B)
    done = False
    while not done:
        u, r, done = env.step(policy(u))
        R += r
    return R


def reference(kind, B, seed):
    """CONTROL references: 'zero' (no thrust) or 'random' (uniform [-1, 1]^2)."""
    rng = np.random.default_rng([seed, 99])
    if kind == "zero":
        return run_closed(lambda u: np.zeros((len(u), DOUT)), B, seed)
    return run_closed(lambda u: rng.uniform(-1, 1, (len(u), DOUT)), B, seed)
