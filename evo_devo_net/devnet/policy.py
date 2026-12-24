"""Shared policy for G1: local obs -> tanh hidden -> heads {op, slot, amount, count}.
Sampling uses counter-based uniforms (genome.policy.hash_uniform) keyed by (episode seed, step,
HN id), so all candidates on the same seed share randomness (common random numbers)."""
import numpy as np

from evo_devo_net.genome.policy import hash_uniform

OPS = ("NOOP", "DIVIDE", "WIRE", "CUT", "EDIT_W", "SET_BIAS", "SET_LEAK", "DIE")
N_OPS = len(OPS)
NOOP, DIVIDE, WIRE, CUT, EDIT_W, SET_BIAS, SET_LEAK, DIE = range(N_OPS)
AMT_NOISE = 0.3                       # fixed exploration noise of the amount head


class Spec:
    def __init__(self, obs_dim, n_slots, hidden=16):
        self.obs_dim, self.n_slots, self.hidden = obs_dim, n_slots, hidden
        self.n_out = N_OPS + n_slots + 2                     # op logits, slot logits, amount, count
        self.shapes = [(obs_dim, hidden), (hidden,), (hidden, self.n_out), (self.n_out,)]
        self.P = sum(int(np.prod(s)) for s in self.shapes)
        self.n_u = N_OPS + n_slots + 2                       # uniforms per decision
        self.flops = (2 * (obs_dim * hidden + hidden * self.n_out) + 2 * hidden + self.n_out
                      + 3 * (N_OPS + n_slots) + 30 + 12 * self.n_u)

    def init(self, seed):
        rng = np.random.default_rng([seed, 999])
        return np.concatenate([rng.standard_normal(s).ravel() / np.sqrt(s[0]) if len(s) == 2
                               else np.zeros(s) for s in self.shapes])

    def unpack(self, theta):
        out, k = [], 0
        for s in self.shapes:
            n = int(np.prod(s))
            out.append(theta[k:k + n].reshape(s))
            k += n
        return out

    def act(self, theta, obs, ep_seed, t, ids, op_mask=None):
        """obs (n, obs_dim) -> op (n,), slot (n,), amount (n,) in (-1,1), count (n,) in (-1,1)."""
        W1, b1, W2, b2 = self.unpack(theta)
        h = np.tanh(obs @ W1 + b1)
        z = h @ W2 + b2
        u = hash_uniform(ep_seed, t, ids, self.n_u)
        g = -np.log(-np.log(u[:, :N_OPS + self.n_slots]))
        v = z[:, :N_OPS] + g[:, :N_OPS]
        if op_mask is not None:
            v = np.where(op_mask, v, -np.inf)
        op = np.argmax(v, 1)
        slot = np.argmax(z[:, N_OPS:N_OPS + self.n_slots] + g[:, N_OPS:], 1)
        nrm = np.sqrt(-2 * np.log(u[:, -2])) * np.cos(2 * np.pi * u[:, -1])
        amt = np.tanh(z[:, -2] + AMT_NOISE * nrm)
        cnt = np.tanh(z[:, -1])
        return op, slot, amt, cnt
