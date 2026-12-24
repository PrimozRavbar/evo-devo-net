"""CONTROL (outside the framework): OpenAI-ES directly on the weights of a fixed hypernet-shaped net (--arch hnet) or of a
linear policy (--arch linear) on MuJoCo Humanoid-v5 (348 obs, 17 actions in [-0.4, 0.4]); task pre-check B.

Sensors: z = clip((obs - mu) / sd, -5, 5) with running obs mean/sd over all rollout steps (Salimans et al. 2017 style;
updated after each generation, frozen at eval). Same normalisation for both arms.
hnet: es_hnet_minatar's neuron and wiring rule: x = tanh(sum w * x_in + bias), one hop per env step (recurrent state,
reset to 0 per episode). Layout (local to this CONTROL; the obs vector has no spatial order): 40x40 grid, sensor k at
(2 (k // 20), 2 (k % 20)) (rows 0..34), 17 motors on row 17 at x = round((k + 0.5) 40 / 17), H hidden units on random
free cells (rng 20261224). Every hidden/motor unit draws F distinct inputs from sensor + hidden cells within Chebyshev
radius R (es_hnet_minatar.wire, --wire-seed). Action = 0.4 * motor x (tanh motor readout).
linear: action = 0.4 * tanh(W z + b).
ES: antithetic pairs, one episode per candidate, all candidates and the centre of a generation share one reset seed
(CRN, SeedSequence([seed, gen, 4242])), average-rank fitness, Adam. Steps = every env step of every episode (centre
included). Held-out: deterministic centre on seeds 9_000_000 + k (16); heldout16_zeroin = all sensor inputs 0.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import gymnasium as gym
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from baselines.es_hnet_minatar import ranks, wire  # noqa: E402

ENV, NO, NA, AMAX = "Humanoid-v5", 348, 17, 0.4
HELDOUT = [9_000_000 + k for k in range(16)]


def layout(H: int):
    Wg = 40
    k = np.arange(NO)
    sensors = (2 * (k // 20)) * Wg + 2 * (k % 20)
    motors = np.array([17 * Wg + int(round((m + 0.5) * Wg / NA)) for m in range(NA)], np.int64)
    taken = np.zeros(Wg * Wg, bool); taken[sensors] = True; taken[17 * Wg:18 * Wg] = True
    hidden = np.sort(np.random.default_rng(20261224).choice(np.flatnonzero(~taken), H, replace=False)).astype(np.int64)
    return Wg, sensors, motors, hidden


class Policy:
    def __init__(self, arch, H=512, F=16, R=8, wire_seed=20261225):
        self.arch = arch
        if arch == "hnet":
            Wg, sensors, motors, hidden = layout(H)
            self.net = wire(Wg, sensors, motors, hidden, H, F, R, wire_seed)
            U = self.net["idx"].shape[0]
            self.U, self.F, self.H = U, F, H
            self.D = U * F + U
        else:
            self.D = NA * NO + NA

    def init(self, seed):
        if self.arch == "hnet":
            return np.concatenate([np.random.default_rng([seed, 991]).standard_normal(self.U * self.F) / np.sqrt(self.F), np.zeros(self.U)])
        return np.zeros(self.D)

    def run(self, env, theta, ep_seed, mu, sd, zero=False, collect=False):
        if self.arch == "hnet":
            w = theta[:self.U * self.F].reshape(self.U, self.F) * self.net["mask"]; b = theta[self.U * self.F:]
            idx, x = self.net["idx"], np.zeros(self.U)
        else:
            W = theta[:NA * NO].reshape(NA, NO); b = theta[NA * NO:]
        o, _ = env.reset(seed=int(ep_seed)); ret, t, done = 0.0, 0, False
        s1, s2 = np.zeros(NO), np.zeros(NO)
        while not done:
            if collect:
                s1 += o; s2 += o * o
            z = np.zeros(NO) if zero else np.clip((o - mu) / sd, -5, 5)
            if self.arch == "hnet":
                v = np.concatenate([z, x[:self.H]])
                x = np.tanh((w * v[idx]).sum(1) + b)
                a = AMAX * x[self.H:]
            else:
                a = AMAX * np.tanh(W @ z + b)
            o, r, te, tr, _ = env.step(a); ret += r; t += 1; done = te or tr
        return ret, t, s1, s2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="hnet", choices=["hnet", "linear"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--H", type=int, default=512)
    ap.add_argument("--F", type=int, default=16)
    ap.add_argument("--R", type=int, default=8)
    ap.add_argument("--wire-seed", type=int, default=20261225)
    ap.add_argument("--pairs", type=int, default=32)
    ap.add_argument("--sigma", type=float, default=0.05)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--step-cap", type=int, default=24_000_000)
    ap.add_argument("--gens", type=int, default=100_000)
    a = ap.parse_args()
    pol = Policy(a.arch, a.H, a.F, a.R, a.wire_seed)
    D = pol.D
    env = gym.make(ENV)
    theta = pol.init(a.seed)
    rng = np.random.default_rng([a.seed, 777])
    m, v, b1, b2 = np.zeros(D), np.zeros(D), 0.9, 0.999
    S1, S2, Sn = np.zeros(NO), np.zeros(NO), 0
    mu, sd = np.zeros(NO), np.ones(NO)
    extra = ""
    if a.arch == "hnet":
        ni = pol.net["n_in"]
        extra = (f" H {a.H} F {a.F} R {a.R} wire_seed {a.wire_seed} | fan-in hidden mean {ni[:a.H].mean():.1f} motor mean "
                 f"{ni[a.H:].mean():.1f} sensor->unit axons {pol.net['n_sens_in']} sensor->motor {pol.net['motor_sens']}")
    print(f"CONTROL es_humanoid arch {a.arch} seed {a.seed} params {D} pairs {a.pairs} sigma {a.sigma} lr {a.lr}{extra}", flush=True)
    steps, t0, gen = 0, time.time(), 0
    while steps < a.step_cap and gen < a.gens:
        seed = int(np.random.SeedSequence([a.seed, gen, 4242]).generate_state(1)[0])
        eps = rng.standard_normal((a.pairs, D))
        Fv = np.zeros(2 * a.pairs); lens = []
        for i, c in enumerate([theta + s * a.sigma * e for e in eps for s in (1, -1)]):
            r, t, s1, s2 = pol.run(env, c, seed, mu, sd, collect=True)
            Fv[i] = r; steps += t; lens.append(t); S1 += s1; S2 += s2; Sn += t
        rc, tc, _, _ = pol.run(env, theta, seed, mu, sd); steps += tc
        Rk = ranks(Fv).reshape(a.pairs, 2)
        grad = ((Rk[:, 0] - Rk[:, 1])[:, None] * eps).sum(0) / (2 * a.pairs * a.sigma)
        m = b1 * m + (1 - b1) * grad; v = b2 * v + (1 - b2) * grad ** 2
        k = gen + 1
        theta = theta + a.lr * (m / (1 - b1 ** k)) / (np.sqrt(v / (1 - b2 ** k)) + 1e-8)
        mu = S1 / Sn; sd = np.sqrt(np.maximum(S2 / Sn - mu ** 2, 1e-4))
        if gen % 5 == 0:
            print(f"gen {gen} centre {rc:.1f} len {tc} cand_mean {Fv.mean():.1f} cand_max {Fv.max():.1f} mean_len {np.mean(lens):.0f} "
                  f"steps {steps} t {time.time() - t0:.0f}s", flush=True)
        gen += 1
    for tag, z in (("heldout16", False), ("heldout16_zeroin", True)):
        out = [pol.run(env, theta, s, mu, sd, zero=z) for s in HELDOUT]
        rets = np.array([o[0] for o in out])
        print(f"EVAL {tag} mean {rets.mean():.2f} sd {rets.std(ddof=1):.2f} min {rets.min():.1f} max {rets.max():.1f} "
              f"mean_len {np.mean([o[1] for o in out]):.0f}", flush=True)
    print(f"DONE gens {gen} steps {steps} wall {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
