"""CONTROL: RL2-style GRU (hidden Hg) trained by the same ES (EliteGA) on the same lives.
Input each pull: one-hot last action, last reward (+ one-hot current cue on ctxrev). Output: arm logits (CRN hash sampling as G2).
Not the system (no HNs, no development): reported only as a CONTROL bound."""
import numpy as np

from evo_devo_net.genome.policy import hash_uniform
from evo_devo_net.lifenet.env import Bandit
from evo_devo_net.lifenet.game import HASH, K_ACT


class GRUSpec:
    def __init__(self, k=2, hidden=16, cues=0):
        self.k, self.H, self.I, self.C = k, hidden, k + 1 + cues, cues
        H, I = hidden, k + 1 + cues
        self.shapes = [(I, 3 * H), (H, 3 * H), (3 * H,), (H, k), (k,)]
        self.P = sum(int(np.prod(s)) for s in self.shapes)
        self.flops = 2 * 3 * H * (I + H) + 3 * H + 4 * 3 * H + 6 * H + 2 * H * k + k * (HASH + 12)

    def init(self, seed):
        rng = np.random.default_rng([seed, 998])
        return np.concatenate([rng.standard_normal(s).ravel() / np.sqrt(s[0]) if len(s) == 2
                               else np.zeros(s) for s in self.shapes])

    def unpack(self, theta):
        out, i = [], 0
        for s in self.shapes:
            n = int(np.prod(s))
            out.append(theta[i:i + n].reshape(s))
            i += n
        return out


def sig(x):
    return 1 / (1 + np.exp(-x))


def run_lives(theta, spec: GRUSpec, task, L, seed, split="train"):
    Wx, Wh, b, Wo, bo = spec.unpack(theta)
    env = Bandit(L, task, spec.k, seed, split, max(spec.C, 1))
    assert (spec.C > 0) == (task == "ctxrev")
    H = spec.H
    h = np.zeros((L, H))
    inp = np.zeros((L, spec.I))
    reg = np.zeros(L)
    li = np.arange(L)
    for t in range(env.T):
        if spec.C:
            inp[:, spec.k + 1:] = (env.cue[:, t][:, None] == np.arange(spec.C)[None])
        gx, gh = inp @ Wx + b, h @ Wh
        zr = sig(gx[:, :2 * H] + gh[:, :2 * H])
        zg, rg = zr[:, :H], zr[:, H:]
        n = np.tanh(gx[:, 2 * H:] + rg * gh[:, 2 * H:])
        h = (1 - zg) * n + zg * h
        logits = h @ Wo + bo
        u = hash_uniform(seed, t, K_ACT + li, spec.k)
        a = np.argmax(logits - np.log(-np.log(u)), 1)
        r, g = env.step(a)
        reg += g
        inp = np.zeros((L, spec.I))
        inp[li, a] = 1.0
        inp[:, spec.k] = r
    return dict(score=-float(reg.mean()), regret_mean=float(reg.mean()), regret=reg,
                fwd=float(spec.flops * env.T), learn=0.0)
