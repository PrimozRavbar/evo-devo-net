"""Retina WaterWorld task (candidate task 2; all runs on it are CONTROL until a genome game is built). SPEC FROZEN 2026-12-23
before any run.

Vectorized numpy, B independent envs stepped together.
- Arena: unit torus [0,1)^2. One agent (position, heading angle). N_FOOD = 12 food and N_POISON = 12 poison items, each
  with a constant velocity of speed 0.003 per step in a uniformly random direction. Agent speed 0.01 per step.
- Actions (5): 0 forward; 1 turn left 30 deg then forward; 2 turn right 30 deg then forward; 3 stay; 4 back (move
  -0.01 along heading). Sticky 0.1: with prob 0.1 the previous executed action is repeated (initial previous = 3).
- Step order: apply action to agent (turn, move, wrap); move items (wrap); every item within torus distance 0.03 of the
  agent is eaten: +1 food, -1 poison; an eaten item respawns at a uniform random position with a new random direction.
- Observation: egocentric retina 2 x 16 x 16 (channel 0 food, channel 1 poison), float32 0/1. Window: square of side
  0.5, rotated with the heading, centred 0.25 ahead of the agent (agent at the middle of its rear edge): forward
  coordinate f in [0, 0.5), lateral l in [-0.25, 0.25) (l > 0 = left). Row = floor((0.5 - f) * 32) (row 0 farthest),
  col = floor((0.25 - l) * 32) (col 0 leftmost). Cell = 1 if any item of that channel lies in it. Items use the
  minimal torus displacement from the agent.
- Episode: 1000 steps, no termination (truncation only). Return = sum of rewards.
- Randomness: everything (initial agent pos/heading, item pos/dirs, sticky draws, respawn pos/dirs) comes from
  np.random.default_rng(ep_seed) drawn at reset: init, then 1000 sticky uniforms, then a pool of 4096 respawn
  (x, y, angle) triples consumed in order (wraps; never reached in practice). So an episode is a function of
  (ep_seed, action sequence).
- Score: mean return over held-out ep seeds 9_000_000 + k, k = 0..15 (greedy policies).
"""
from __future__ import annotations

import numpy as np

N_FOOD, N_POISON = 12, 12
N_ITEMS = N_FOOD + N_POISON
N_ACT = 5
RET = 16
OBS_SHAPE = (2, RET, RET)
EP_LEN = 1000
STICKY = 0.1
V_AGENT, V_ITEM, R_EAT = 0.01, 0.003, 0.03
TURN = np.pi / 6
POOL = 4096
HELDOUT = [9_000_000 + k for k in range(16)]


class WaterWorld:
    def __init__(self, B: int, sticky: float = STICKY):
        self.B, self.sticky = B, sticky
        self.sign = np.concatenate([np.ones(N_FOOD), -np.ones(N_POISON)])
        self.ch = np.concatenate([np.zeros(N_FOOD, np.int64), np.ones(N_POISON, np.int64)])

    def reset(self, ep_seeds) -> np.ndarray:
        B = self.B
        assert len(ep_seeds) == B
        self.pos = np.zeros((B, 2)); self.head = np.zeros(B)
        self.ipos = np.zeros((B, N_ITEMS, 2)); self.ivel = np.zeros((B, N_ITEMS, 2))
        self.u = np.zeros((B, EP_LEN)); self.pool = np.zeros((B, POOL, 3)); self.ptr = np.zeros(B, np.int64)
        for b, s in enumerate(ep_seeds):
            rng = np.random.default_rng(int(s))
            self.pos[b] = rng.random(2); self.head[b] = rng.random() * 2 * np.pi
            self.ipos[b] = rng.random((N_ITEMS, 2))
            ang = rng.random(N_ITEMS) * 2 * np.pi
            self.ivel[b] = V_ITEM * np.stack([np.cos(ang), np.sin(ang)], -1)
            self.u[b] = rng.random(EP_LEN)
            self.pool[b] = rng.random((POOL, 3))
        self.prev = np.full(B, 3, np.int64)
        self.t = 0
        return self.obs()

    def obs(self) -> np.ndarray:
        B = self.B
        d = (self.ipos - self.pos[:, None] + 0.5) % 1.0 - 0.5                 # (B, I, 2) minimal displacement
        c, s = np.cos(self.head)[:, None], np.sin(self.head)[:, None]
        f = d[..., 0] * c + d[..., 1] * s
        l = -d[..., 0] * s + d[..., 1] * c
        row = np.floor((0.5 - f) * 2 * RET).astype(np.int64)
        col = np.floor((0.25 - l) * 2 * RET).astype(np.int64)
        ok = (f >= 0) & (f < 0.5) & (l >= -0.25) & (l < 0.25) & (row >= 0) & (row < RET) & (col >= 0) & (col < RET)
        o = np.zeros((B, 2, RET, RET), np.float32)
        bi, ii = np.nonzero(ok)
        o[bi, self.ch[ii], row[bi, ii], col[bi, ii]] = 1.0
        return o

    def step(self, a) -> tuple[np.ndarray, np.ndarray, bool]:
        """a: (B,) ints. Returns obs, reward (B,), done (True after EP_LEN steps for all envs)."""
        a = np.asarray(a, np.int64)
        a = np.where(self.u[:, self.t] < self.sticky, self.prev, a)
        self.prev = a
        self.head = (self.head + TURN * (a == 1) - TURN * (a == 2)) % (2 * np.pi)
        mv = V_AGENT * ((a <= 2).astype(np.float64) - (a == 4))
        self.pos = (self.pos + mv[:, None] * np.stack([np.cos(self.head), np.sin(self.head)], -1)) % 1.0
        self.ipos = (self.ipos + self.ivel) % 1.0
        d = (self.ipos - self.pos[:, None] + 0.5) % 1.0 - 0.5
        eat = (d ** 2).sum(-1) < R_EAT ** 2
        r = (eat * self.sign).sum(1)
        bi, ii = np.nonzero(eat)
        for b, i in zip(bi.tolist(), ii.tolist()):
            x, y, g = self.pool[b, self.ptr[b] % POOL]
            self.ptr[b] += 1
            self.ipos[b, i] = (x, y)
            self.ivel[b, i] = V_ITEM * np.array([np.cos(2 * np.pi * g), np.sin(2 * np.pi * g)])
        self.t += 1
        return self.obs(), r, self.t >= EP_LEN
