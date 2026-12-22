"""The shared policy (the genome): obs -> tanh(hidden) -> heads {op, own-axon slot, dy, dx, amount}.
Every HN runs the same parameters on its own local observation. Sampling uses counter-based random
numbers keyed by (episode seed, step, HN id, draw) so the + and - members of an antithetic pair
share all randomness (common random numbers)."""
from __future__ import annotations

import numpy as np

from .net import N_OPS, N_SLOTS, OBS_DIM

AMT_NOISE = 0.3                                                            # fixed exploration noise of the amount
_M = (1 << 64) - 1


class PolicySpec:
    def __init__(self, hidden: int = 16, R: int = 2, obs_dim: int = OBS_DIM):
        self.obs_dim, self.hidden, self.R = obs_dim, hidden, R
        self.nd = 2 * R + 1
        self.n_out = N_OPS + N_SLOTS + 2 * self.nd + 1
        self.shapes = [(obs_dim, hidden), (hidden,), (hidden, self.n_out), (self.n_out,)]
        self.P = sum(int(np.prod(s)) for s in self.shapes)
        self.n_u = N_OPS + N_SLOTS + 2 * self.nd + 2                       # uniforms per decision
        # flops per decision: 2 per weight, 1 per hidden tanh, 3 per sampled logit (Gumbel), ~6 amount
        self.flops = 2 * (obs_dim * hidden + hidden * self.n_out) + hidden + self.n_out \
            + 3 * (N_OPS + N_SLOTS + 2 * self.nd) + 6 \
            + 12 * self.n_u + 20                                           # hash_uniform (~12 int ops each) + Box-Muller

    def init(self, seed: int) -> np.ndarray:
        rng = np.random.default_rng([seed, 999])
        parts = []
        for s in self.shapes:
            parts.append(rng.standard_normal(s).ravel() / np.sqrt(s[0]) if len(s) == 2 else np.zeros(s))
        return np.concatenate(parts)

    def unpack(self, theta):
        out, k = [], 0
        for s in self.shapes:
            n = int(np.prod(s))
            out.append(theta[k:k + n].reshape(s))
            k += n
        return out

    def act(self, theta, obs, u):
        """obs (n, obs_dim), u (n, n_u) uniforms -> op, slot, dy, dx, amount."""
        W1, b1, W2, b2 = self.unpack(theta)
        z = np.tanh(obs @ W1 + b1) @ W2 + b2
        g = -np.log(-np.log(u[:, :-2]))                                    # Gumbel noise
        a, k = 0, 0
        res = []
        for size in (N_OPS, N_SLOTS, self.nd, self.nd):
            res.append(np.argmax(z[:, a:a + size] + g[:, a:a + size], 1))
            a += size
        op, slot, iy, ix = res
        normal = np.sqrt(-2 * np.log(u[:, -2])) * np.cos(2 * np.pi * u[:, -1])
        amt = np.tanh(z[:, a] + AMT_NOISE * normal)
        return op.astype(np.int64), slot.astype(np.int64), iy - self.R, ix - self.R, amt


def hash_uniform(seed: int, t: int, ids: np.ndarray, n: int) -> np.ndarray:
    """Uniforms in (0, 1), shape (len(ids), n), a pure function of (seed, t, id, draw)."""
    key = ((seed * 0x9E3779B97F4A7C15) ^ (t * 0xC2B2AE3D27D4EB4F) ^ 0x165667B19E3779F9) & _M
    z = np.uint64(key) + ids.astype(np.uint64)[:, None] * np.uint64(0xD6E8FEB86659FD93) \
        + np.arange(n, dtype=np.uint64)[None, :] * np.uint64(0x9E3779B97F4A7C15)
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    z = z ^ (z >> np.uint64(31))
    return ((z >> np.uint64(11)).astype(np.float64) + 0.5) * (1.0 / (1 << 53))
