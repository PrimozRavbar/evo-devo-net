"""Designed-capacity WaterWorld variants (CONTROL task candidates). SPEC FROZEN 2026-12-23 before any run.

Everything as the frozen WaterWorld spec (baselines/tasks/waterworld.py: torus, agent speed 0.01, item speed 0.003,
5 actions, sticky 0.1 with initial previous action 3, step order, contact radius 0.03, 16x16 egocentric retina window
of side 0.5 centred 0.25 ahead, 1000-step episodes, held-out seeds 9_000_000 + k, k < 16), except:
- Items carry a type t, drawn from the variant's type pool at spawn and again at every respawn. Reward on eating = the
  type's value.
- Retina channels: c0 = item present; c1.. = the type's feature bits. A cell's channel = 1 if any item in the cell
  has that bit (OR over items; item centre decides the cell).
- V1 "xor" (36 items, retina 3x16x16, features A, B):
    (A,B) = 10: +1 p 0.3 | 01: +1 p 0.3 | 00: -1 p 0.3 | 11: -4 p 0.1.   E[value] = -0.1.
- V2 "parity3" (40 items, retina 4x16x16, features A, B, C). Rule as specified ("odd parity +1, even -1, 111 -4"),
  read as: 111 is odd parity, so it is the exception: odd parity except 111 -> +1; 111 -> -4; even parity -> -1.
    100, 010, 001: +1 p 0.165 each | 000: -1 p 0.385 | 011, 101, 110: -1 p 0.03 each | 111: -4 p 0.03.
    P(food | A=1) = 0.165 / (0.165 + 0.03 + 0.03 + 0.03) = 0.647 (same for B, C by symmetry). E[value] = -0.1.
- V1b (declared 2026-12-23 after V1/V2 failed A0, frozen before any run): as V1 except the value of 11:
    "xor_m1": 11 -> -1 (E[value] = +0.2); "xor_m2": 11 -> -2 (E[value] = +0.1). Frequencies unchanged.
- Randomness from np.random.default_rng(ep_seed) at reset, in order: agent pos (2), heading (1), item pos (n, 2),
  item angles (n), 1000 sticky uniforms, respawn pool (4096, 4) = (x, y, angle/2pi, type uniform), then n initial
  type uniforms. Types are drawn by inverse CDF over the pool's listed order.
"""
from __future__ import annotations

import numpy as np

from baselines.tasks.waterworld import EP_LEN, HELDOUT, N_ACT, POOL, R_EAT, RET, STICKY, TURN, V_AGENT, V_ITEM  # noqa: F401

VARIANTS = {
    "xor": dict(n=36, bits=[(1, 0), (0, 1), (0, 0), (1, 1)], val=[1, 1, -1, -4], p=[0.3, 0.3, 0.3, 0.1]),
    "xor_m1": dict(n=36, bits=[(1, 0), (0, 1), (0, 0), (1, 1)], val=[1, 1, -1, -1], p=[0.3, 0.3, 0.3, 0.1]),
    "xor_m2": dict(n=36, bits=[(1, 0), (0, 1), (0, 0), (1, 1)], val=[1, 1, -1, -2], p=[0.3, 0.3, 0.3, 0.1]),
    "parity3": dict(n=40, bits=[(1, 0, 0), (0, 1, 0), (0, 0, 1), (0, 0, 0), (0, 1, 1), (1, 0, 1), (1, 1, 0), (1, 1, 1)],
                    val=[1, 1, 1, -1, -1, -1, -1, -4], p=[0.165, 0.165, 0.165, 0.385, 0.03, 0.03, 0.03, 0.03]),
}


class TypedWaterWorld:
    def __init__(self, B: int, variant: str, sticky: float = STICKY):
        v = VARIANTS[variant]
        self.B, self.sticky, self.n = B, sticky, v["n"]
        self.bits = np.array(v["bits"], np.float32)                         # (T, K)
        self.val = np.array(v["val"], np.float64)
        self.cdf = np.cumsum(v["p"]); assert abs(self.cdf[-1] - 1) < 1e-9
        self.K = self.bits.shape[1]
        self.obs_shape = (1 + self.K, RET, RET)

    def _type(self, u):
        return np.minimum(np.searchsorted(self.cdf, u, side="right"), len(self.val) - 1)

    def reset(self, ep_seeds) -> np.ndarray:
        B, n = self.B, self.n
        assert len(ep_seeds) == B
        self.pos = np.zeros((B, 2)); self.head = np.zeros(B)
        self.ipos = np.zeros((B, n, 2)); self.ivel = np.zeros((B, n, 2)); self.typ = np.zeros((B, n), np.int64)
        self.u = np.zeros((B, EP_LEN)); self.pool = np.zeros((B, POOL, 4)); self.ptr = np.zeros(B, np.int64)
        for b, s in enumerate(ep_seeds):
            rng = np.random.default_rng(int(s))
            self.pos[b] = rng.random(2); self.head[b] = rng.random() * 2 * np.pi
            self.ipos[b] = rng.random((n, 2))
            ang = rng.random(n) * 2 * np.pi
            self.ivel[b] = V_ITEM * np.stack([np.cos(ang), np.sin(ang)], -1)
            self.u[b] = rng.random(EP_LEN)
            self.pool[b] = rng.random((POOL, 4))
            self.typ[b] = self._type(rng.random(n))
        self.prev = np.full(B, 3, np.int64)
        self.t = 0
        return self.obs()

    def disp(self):
        return (self.ipos - self.pos[:, None] + 0.5) % 1.0 - 0.5

    def obs(self) -> np.ndarray:
        d = self.disp()
        c, s = np.cos(self.head)[:, None], np.sin(self.head)[:, None]
        f = d[..., 0] * c + d[..., 1] * s
        l = -d[..., 0] * s + d[..., 1] * c
        row = np.floor((0.5 - f) * 2 * RET).astype(np.int64)
        col = np.floor((0.25 - l) * 2 * RET).astype(np.int64)
        ok = (f >= 0) & (f < 0.5) & (l >= -0.25) & (l < 0.25) & (row >= 0) & (row < RET) & (col >= 0) & (col < RET)
        o = np.zeros((self.B,) + self.obs_shape, np.float32)
        bi, ii = np.nonzero(ok)
        feat = np.concatenate([np.ones((len(bi), 1), np.float32), self.bits[self.typ[bi, ii]]], 1)   # (m, 1+K)
        r_, c_ = row[bi, ii], col[bi, ii]
        for k in range(1 + self.K):
            np.maximum.at(o, (bi, np.full(len(bi), k), r_, c_), feat[:, k])
        return o

    def step(self, a):
        a = np.asarray(a, np.int64)
        a = np.where(self.u[:, self.t] < self.sticky, self.prev, a)
        self.prev = a
        self.head = (self.head + TURN * (a == 1) - TURN * (a == 2)) % (2 * np.pi)
        mv = V_AGENT * ((a <= 2).astype(np.float64) - (a == 4))
        self.pos = (self.pos + mv[:, None] * np.stack([np.cos(self.head), np.sin(self.head)], -1)) % 1.0
        self.ipos = (self.ipos + self.ivel) % 1.0
        d = self.disp()
        eat = (d ** 2).sum(-1) < R_EAT ** 2
        r = (eat * self.val[self.typ]).sum(1)
        bi, ii = np.nonzero(eat)
        for b, i in zip(bi.tolist(), ii.tolist()):
            x, y, g, ut = self.pool[b, self.ptr[b] % POOL]
            self.ptr[b] += 1
            self.ipos[b, i] = (x, y)
            self.ivel[b, i] = V_ITEM * np.array([np.cos(2 * np.pi * g), np.sin(2 * np.pi * g)])
            self.typ[b, i] = self._type(ut)
        self.t += 1
        return self.obs(), r, self.t >= EP_LEN
