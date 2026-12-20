"""CONTROL ONLY, not part of the system: ARS V2-t (Mania, Guy & Recht 2018) on the Cued-Switching Cheetah.

A linear policy u = clip(M (s - mu) / sigma) with M 6 x 21 (17 body observations + 4 cue sensors; no bias, as in
the paper), states normalised by running statistics of all visited states (V2), the top b of N directions used
(-t). Same env and reward as the hypernet world (evo_devo_net/scale/csc.py, raw MuJoCo). A +/- pair shares its
task schedule and body noise. Logs per-task mean return (reward per step x 1000) over the last 100k env steps.

Gate (docs/game_queue.md): the linear policy should be >= 30% worse on one direction than an MLP on variant A.
"""
from __future__ import annotations

import argparse
import collections
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from evo_devo_net.scale.csc import CSCEnv, N_TASKS, TASKS  # noqa: E402


class RunningStat:
    def __init__(self, d):
        self.n, self.mean, self.m2 = 0, np.zeros(d), np.zeros(d)

    def push_batch(self, x):
        x = np.asarray(x, dtype=np.float64)
        n_b, m_b, v_b = len(x), x.mean(0), x.var(0)
        n = self.n + n_b
        d = m_b - self.mean
        self.mean = self.mean + d * n_b / n
        self.m2 = self.m2 + v_b * n_b + d ** 2 * self.n * n_b / n
        self.n = n

    @property
    def std(self):
        return np.sqrt(self.m2 / self.n) if self.n > 1 else np.ones_like(self.mean)


def rollout(env, M, mu, sd, seed, horizon):
    env.reseed(seed)
    s = env.reset()
    tot, states = 0.0, []
    ts, tn = np.zeros(N_TASKS), np.zeros(N_TASKS)
    for _ in range(horizon):
        states.append(s[0])
        s, r, done, task = env.step((M @ ((s[0] - mu) / sd))[None])
        tot += r[0]
        ts[task[0]] += r[0]
        tn[task[0]] += 1
        if done[0]:
            break
    return tot, np.array(states), ts, tn


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--steps", type=int, default=1_000_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--variant", choices=["A", "B"], default="A")
    ap.add_argument("--dirs", type=int, default=32, help="N directions (paper, HalfCheetah: 32)")
    ap.add_argument("--top", type=int, default=4, help="b top directions (paper: 4)")
    ap.add_argument("--step-size", type=float, default=0.02)
    ap.add_argument("--noise", type=float, default=0.03)
    ap.add_argument("--horizon", type=int, default=1000)
    ap.add_argument("--window", type=int, default=100_000, help="per-task returns over the last this many env steps")
    ap.add_argument("--csc-mean", type=int, default=1000)
    ap.add_argument("--csc-min", type=int, default=300)
    ap.add_argument("--csc-cue-steps", type=int, default=20)
    a = ap.parse_args()
    print(f"CONTROL csc_ars variant {a.variant} seed {a.seed} steps {a.steps}", flush=True)
    rng = np.random.default_rng(a.seed)
    env = CSCEnv(1, a.seed, a.variant, a.csc_mean, a.csc_min, a.csc_cue_steps, ep_steps=a.horizon)
    D, A = env.obs_dim, env.act_dim
    M = np.zeros((A, D))
    stat = RunningStat(D)
    win = collections.deque()                                              # (steps, task sums, task counts) per rollout
    steps, it, t0 = 0, 0, time.time()
    while steps < a.steps:
        it += 1
        mu, sd = stat.mean.copy(), np.maximum(stat.std, 1e-2)              # frozen during the iteration (as in the paper)
        deltas = rng.standard_normal((a.dirs, A, D))
        r_pm = np.zeros((a.dirs, 2))
        seen = []
        for k in range(a.dirs):
            seed = int(rng.integers(2 ** 31))
            for j, sgn in enumerate((1.0, -1.0)):
                tot, st, ts, tn = rollout(env, M + sgn * a.noise * deltas[k], mu, sd, seed, a.horizon)
                r_pm[k, j] = tot
                seen.append(st)
                steps += len(st)
                win.append((len(st), ts, tn))
        stat.push_batch(np.concatenate(seen))
        top = np.argsort(-r_pm.max(1))[: a.top]
        sr = r_pm[top].std() + 1e-8
        M = M + a.step_size / (a.top * sr) * np.einsum("k,kad->ad", r_pm[top, 0] - r_pm[top, 1], deltas[top])
        while sum(w[0] for w in win) - win[0][0] >= a.window:
            win.popleft()
        S_, N_ = sum(w[1] for w in win), sum(w[2] for w in win)
        per = "  ".join(f"ret_{t} {1000 * S_[i] / N_[i] if N_[i] else float('nan'):+8.1f}" for i, t in enumerate(TASKS))
        print(f"it {it:4d}  steps {steps:8d}  ret_mean {r_pm.mean():+8.1f}  ret_max {r_pm.max():+8.1f}  {per}  "
              f"t {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
