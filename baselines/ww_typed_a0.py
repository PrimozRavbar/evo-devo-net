"""CONTROL pre-check A0 on typed WaterWorld variants: random play, constant actions, scripted oracle and
linear-feature sector-greedy, greedy held-out 16, plus speed.
Oracle (full state): target = nearest positive-value item (torus distance); bearing = atan2(lateral, forward);
|bearing| < 15 deg -> forward, else turn toward it (left 1 / right 2).
Linear sector-greedy (retina only): cell score = w . (c0, c1, ..); sector sums over cols [0,5) left, [5,11) centre,
[11,16) right; action = argmax over (forward: centre, left: left, right: right), ties -> forward. Fixed weightings
listed below; best reported.  PASS rule (declared): 0.2 <= best_linear / oracle <= 0.6, random and constants <~ 0."""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np  # noqa: E402

from baselines.tasks.waterworld_typed import HELDOUT, N_ACT, TURN, TypedWaterWorld  # noqa: E402

W = {"xor": [(1, 0, 0), (-1, 0, 0), (0, 1, 1), (-0.5, 1, 1), (-1, 1, 1), (-1.5, 1, 1), (-2, 1, 1), (0, 1, -1), (0, 1, 0)],
     "parity3": [(1, 0, 0, 0), (-1, 0, 0, 0), (0, 1, 1, 1), (-0.5, 1, 1, 1), (-1, 1, 1, 1), (-1.5, 1, 1, 1), (-2, 1, 1, 1),
                 (0, 1, 0, 0), (0, 1, -1, 0)]}


def run(env, pick):
    o = env.reset(HELDOUT); R = np.zeros(env.B); done = False
    while not done:
        o, r, done = env.step(pick(o)); R += r
    return R


def oracle(env):
    def pick(o):
        d = env.disp()
        dist = (d ** 2).sum(-1) + np.where(env.val[env.typ] > 0, 0.0, 1e9)
        j = dist.argmin(1); dd = d[np.arange(env.B), j]
        c, s = np.cos(env.head), np.sin(env.head)
        b = np.arctan2(-dd[:, 0] * s + dd[:, 1] * c, dd[:, 0] * c + dd[:, 1] * s)
        return np.where(np.abs(b) < TURN / 2, 0, np.where(b > 0, 1, 2))
    return pick


def linear(w):
    w = np.array(w, np.float32)
    def pick(o):
        cell = np.einsum("k,bkrc->bc", w, o)
        sec = np.stack([cell[:, 5:11].sum(1), cell[:, :5].sum(1), cell[:, 11:].sum(1)], 1)   # fwd, left, right
        return np.array([0, 1, 2])[sec.argmax(1)]
    return pick


def line(tag, R):
    print(f"{tag} heldout16 mean {R.mean():.3f} sd {R.std(ddof=1):.3f}", flush=True)
    return R.mean()


for var in sys.argv[1:]:
    env = TypedWaterWorld(16, var)
    rng = np.random.default_rng(0)
    t0 = time.time(); rr = run(env, lambda o: rng.integers(N_ACT, size=16)); dt = time.time() - t0
    print(f"== {var} SPEED B16 {16 * 1000 / dt:.0f} env-steps/s/core", flush=True)
    line(f"{var} RANDOM", rr)
    for a in range(N_ACT):
        line(f"{var} CONST a{a}", run(env, lambda o: np.full(16, a)))
    orc = line(f"{var} ORACLE", run(env, oracle(env)))
    best = max((line(f"{var} LINEAR w={w}", run(env, linear(w))), w) for w in W[var])
    print(f"{var} A0 best_linear {best[0]:.3f} w={best[1]} oracle {orc:.3f} ratio {best[0] / orc:.3f}", flush=True)
