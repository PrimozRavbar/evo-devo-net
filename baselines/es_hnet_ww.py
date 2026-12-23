"""CONTROL (outside the framework): OpenAI-ES directly on the weights of a fixed hypernet-shaped net, retina WaterWorld
(pre-check B). Neuron, wiring (es_hnet_minatar.wire: F distinct inputs from sensor + hidden cells within Chebyshev
radius R, fixed rng), init (w ~ N(0, 1/F) rng [seed, 991], bias 0), 1 hop per env step, recurrent state reset at episode
start, argmax motors (ties -> lowest), OpenAI-ES antithetic + average-rank fitness + Adam, 8 CRN episode seeds per
generation (SeedSequence([seed, gen, 4242])): all as es_hnet_minatar.
Layout: 32 x (2 C 16) grid (C channels; 32 x 64 for the plain task); retina cell (r, c), channel ch -> sensor at
(2r, 2C c + 2ch), reading 0/1; 5 motors on row 15 at cols round((k + 0.5) * Wg / 5) | 1 (odd, sensor-free); H hidden on random free cells (rng 20261224).
All candidates' episodes run batched in one WaterWorld. Budget counts all env steps (incl. centre).
Held-out: greedy on 9_000_000 + k (16); heldout16_zeroin = all sensors 0."""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from baselines.es_hnet_minatar import ranks, wire  # noqa: E402
from baselines.tasks.waterworld import EP_LEN, HELDOUT, N_ACT, RET, WaterWorld  # noqa: E402
from baselines.tasks.waterworld_typed import TypedWaterWorld  # noqa: E402

VARIANT = None


def make_env(B):
    return WaterWorld(B) if VARIANT is None else TypedWaterWorld(B, VARIANT)


def layout(H: int, C: int = 2):
    Hg, Wg = 2 * RET, 2 * C * RET
    r, c, ch = [z.ravel() for z in np.meshgrid(np.arange(RET), np.arange(RET), np.arange(C), indexing="ij")]
    pix = (2 * r) * Wg + 2 * C * c + 2 * ch                                    # in (r, c, ch) order
    order = np.argsort(ch * RET * RET + r * RET + c, kind="stable")       # re-order to obs ravel order (ch, r, c)
    sensors = pix[order].astype(np.int64)
    motors = np.array([15 * Wg + (int(round((k + 0.5) * Wg / N_ACT)) | 1) for k in range(N_ACT)], np.int64)
    taken = np.zeros(Hg * Wg, bool); taken[sensors] = True; taken[motors] = True
    hidden = np.sort(np.random.default_rng(20261224).choice(np.flatnonzero(~taken), H, replace=False)).astype(np.int64)
    return Hg, Wg, sensors, motors, hidden


def rollout(thetas, net, seeds, zero=False):
    """thetas: (C, D). Every candidate plays every seed. Returns returns (C, len(seeds))."""
    C, E, H, idx, mask = len(thetas), len(seeds), net["H"], net["idx"], net["mask"]
    U, F = idx.shape
    w = (thetas[:, :U * F].reshape(C, 1, U, F) * mask).astype(np.float32)
    b = thetas[:, U * F:].reshape(C, 1, U).astype(np.float32)
    env = make_env(C * E)
    o = env.reset(list(seeds) * C).reshape(C, E, -1)
    x = np.zeros((C, E, U), np.float32)
    R = np.zeros(C * E); done = False
    while not done:
        s = np.zeros_like(o) if zero else o
        v = np.concatenate([s, x[..., :H]], -1)
        x = np.tanh((w * v[..., idx]).sum(-1) + b)
        o, r, done = env.step(np.argmax(x[..., H:], -1).reshape(-1))
        o = o.reshape(C, E, -1); R += r
    return R.reshape(C, E)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--variant", default=None)
    ap.add_argument("--H", type=int, default=512)
    ap.add_argument("--F", type=int, default=16)
    ap.add_argument("--R", type=int, default=8)
    ap.add_argument("--wire-seed", type=int, default=20261225)
    ap.add_argument("--pairs", type=int, default=32)
    ap.add_argument("--sigma", type=float, default=0.05)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--eps", type=int, default=8)
    ap.add_argument("--step-cap", type=int, default=24_000_000)
    ap.add_argument("--max-gens", type=int, default=0)
    a = ap.parse_args()
    global VARIANT
    VARIANT = a.variant
    n_ch = 2 if a.variant is None else make_env(1).obs_shape[0]
    Hg, Wg, sensors, motors, hidden = layout(a.H, n_ch)
    net = wire(Wg, sensors, motors, hidden, a.H, a.F, a.R, a.wire_seed)
    U = net["idx"].shape[0]; D = U * a.F + U
    theta = np.concatenate([np.random.default_rng([a.seed, 991]).standard_normal(U * a.F) / np.sqrt(a.F), np.zeros(U)])
    rng = np.random.default_rng([a.seed, 777])
    m, v, b1, b2 = np.zeros(D), np.zeros(D), 0.9, 0.999
    ni = net["n_in"]
    print(f"CONTROL es_hnet_ww variant {a.variant} n_ch {n_ch} seed {a.seed} H {a.H} F {a.F} R {a.R} params {D} pairs {a.pairs} sigma {a.sigma} lr {a.lr} "
          f"eps {a.eps} | fan-in hidden mean {ni[:a.H].mean():.1f} motor {ni[a.H:].tolist()} sensor->unit {net['n_sens_in']} "
          f"sensor->motor {net['motor_sens']}", flush=True)
    steps, t0, gen = 0, time.time(), 0
    while steps < a.step_cap and not (a.max_gens and gen >= a.max_gens):
        seeds = [int(x) for x in np.random.SeedSequence([a.seed, gen, 4242]).generate_state(a.eps)]
        eps = rng.standard_normal((a.pairs, D))
        cands = np.stack([theta + s * a.sigma * e for e in eps for s in (1, -1)] + [theta])
        Rm = rollout(cands, net, seeds).mean(1)
        steps += len(cands) * a.eps * EP_LEN
        Fv = Rm[:-1]
        Rk = ranks(Fv).reshape(a.pairs, 2)
        grad = ((Rk[:, 0] - Rk[:, 1])[:, None] * eps).sum(0) / (2 * a.pairs * a.sigma)
        m = b1 * m + (1 - b1) * grad; v = b2 * v + (1 - b2) * grad ** 2
        k = gen + 1
        theta = theta + a.lr * (m / (1 - b1 ** k)) / (np.sqrt(v / (1 - b2 ** k)) + 1e-8)
        print(f"gen {gen} centre {Rm[-1]:.2f} cand_mean {Fv.mean():.2f} cand_max {Fv.max():.2f} steps {steps} t {time.time()-t0:.0f}s", flush=True)
        gen += 1
    for tag, z in (("heldout16", False), ("heldout16_zeroin", True)):
        r = rollout(theta[None], net, HELDOUT, z)[0]
        print(f"EVAL {tag} mean {r.mean():.2f} sd {r.std():.2f} min {r.min():.1f} max {r.max():.1f}", flush=True)
    print(f"DONE steps {steps} wall {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
