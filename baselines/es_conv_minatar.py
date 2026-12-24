"""CONTROL (outside the framework): OpenAI-ES directly on a small weight-SHARED conv net on MinAtar (default SI).
Question: is SI reachable by ES with CNN-like shared local structure and few (P-sized) parameters?
Protocol as es_hnet_minatar: sticky 0.1 (MinAtarGame, env seeded per episode via env_seed(ep_seed, 1)), 1000-step cap,
8 CRN episode seeds per generation (SeedSequence([seed, gen, 4242])), OpenAI-ES antithetic, average-rank fitness, Adam;
held-out greedy on 9_000_000 + k (16) and heldout16_zeroin (all inputs 0). Budget counts all env steps (incl. centre).
Input: the 10x10xC binary screen (0/1). Init: every weight ~ N(0, 1/fan_in) (rng [seed, 991]), biases 0.
Arms:
 A: conv 3x3 'same' C->16 tanh, conv 3x3 'same' 16->16 tanh, 1x1 conv 16->6 (linear), sum over the 10x10 space, argmax.
 B: as A, but logit_a = sum_p map_a[p] * R[a, p] (per-action spatial readout, 6 x 100) instead of the plain sum.
 C: MinAtar-paper CNN: conv 3x3 valid C->16 ReLU, flatten 16*8*8, FC 128 ReLU, FC 6, argmax.
Ties -> lowest action. All candidates' episodes run in lockstep; finished episodes drop out."""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from baselines.es_hnet_minatar import ranks  # noqa: E402
from evo_devo_net.genome.minatar_game import MinAtarGame  # noqa: E402

CAP = 1000                                                                 # main() sets 5000 for --game tetris
HW = (10, 10)                                                              # screen (H, W); main() sets it from the task


def shapes(arm, C):
    s = [("c1w", (9 * C, 16), 9 * C), ("c1b", (16,), 0)]
    if arm in ("A", "B"):
        s += [("c2w", (144, 16), 144), ("c2b", (16,), 0), ("ow", (16, 6), 16), ("ob", (6,), 0)]
        if arm == "B":
            s += [("R", (6, HW[0] * HW[1]), HW[0] * HW[1])]
    else:
        nf = 16 * (HW[0] - 2) * (HW[1] - 2)
        s += [("fw", (nf, 128), nf), ("fb", (128,), 0), ("ow", (128, 6), 128), ("ob", (6,), 0)]
    return s


def unpack(theta, sh):
    p, i = {}, 0
    for k, shp, _ in sh:
        n = int(np.prod(shp)); p[k] = theta[i:i + n].reshape(shp).astype(np.float32); i += n
    return p


def patches(x, pad):
    """x (n, 10, 10, c) -> (n, H', W', 9c) 3x3 patches."""
    if pad:
        x = np.pad(x, ((0, 0), (1, 1), (1, 1), (0, 0)))
    H, W = x.shape[1] - 2, x.shape[2] - 2
    return np.concatenate([x[:, i:i + H, j:j + W] for i in range(3) for j in range(3)], -1)


def logits(arm, p, x):
    if arm in ("A", "B"):
        h = np.tanh(patches(x, True) @ p["c1w"] + p["c1b"])
        h = np.tanh(patches(h, True) @ p["c2w"] + p["c2b"])
        m = h @ p["ow"] + p["ob"]                                          # (n, 10, 10, 6)
        if arm == "A":
            return m.sum((1, 2))
        return np.einsum("nyxa,ayx->na", m, p["R"].reshape(6, HW[0], HW[1]))
    h = np.maximum(patches(x, False) @ p["c1w"] + p["c1b"], 0).reshape(len(x), -1)   # (n, 8*8*16), order (y, x, ch)
    h = np.maximum(h @ p["fw"] + p["fb"], 0)
    return h @ p["ow"] + p["ob"]


def rollout(arm, sh, thetas, seeds, games, zero=False):
    """Every candidate plays every seed in lockstep. Returns (C, E) returns and total steps."""
    C, E = len(thetas), len(seeds)
    ps = [unpack(t, sh) for t in thetas]
    for c in range(C):
        for e in range(E):
            games[c * E + e].start(seeds[e], 1)
    R = np.zeros(C * E); alive = np.ones(C * E, bool); steps = 0
    for t in range(CAP):
        if not alive.any():
            break
        for c in range(C):
            idx = np.flatnonzero(alive[c * E:(c + 1) * E]) + c * E
            if len(idx) == 0:
                continue
            x = np.stack([games[i].env.state() for i in idx]).astype(np.float32)
            if zero:
                x[:] = 0
            acts = np.argmax(logits(arm, ps[c], x), 1)
            for i, a in zip(idx, acts):
                r, d = games[i].step(int(a)); R[i] += r; steps += 1
                if d:
                    alive[i] = False
    return R.reshape(C, E), steps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=["A", "B", "C"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--game", default="space_invaders")
    ap.add_argument("--pairs", type=int, default=32)
    ap.add_argument("--sigma", type=float, default=0.05)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--eps", type=int, default=8)
    ap.add_argument("--step-cap", type=int, default=24_000_000)
    ap.add_argument("--max-gens", type=int, default=0)
    a = ap.parse_args()
    global CAP, HW
    g_ = MinAtarGame(a.game)
    n_ch, HW = g_.n_ch, tuple(g_.env.state_shape()[:2])
    CAP = 5000 if a.game == "tetris" else 1000
    sh = shapes(a.arm, n_ch)
    D = sum(int(np.prod(s)) for _, s, _ in sh)
    g0 = np.random.default_rng([a.seed, 991])
    theta = np.concatenate([g0.standard_normal(int(np.prod(s))) / np.sqrt(f) if f else np.zeros(int(np.prod(s))) for _, s, f in sh])
    rng = np.random.default_rng([a.seed, 777])
    m, v, b1, b2 = np.zeros(D), np.zeros(D), 0.9, 0.999
    games = [MinAtarGame(a.game) for _ in range((2 * a.pairs + 1) * a.eps)]
    print(f"CONTROL es_conv task {a.game} n_ch {n_ch} arm {a.arm} seed {a.seed} params {D} pairs {a.pairs} sigma {a.sigma} "
          f"lr {a.lr} eps {a.eps} step_cap {a.step_cap}", flush=True)
    steps, t0, gen = 0, time.time(), 0
    while steps < a.step_cap and not (a.max_gens and gen >= a.max_gens):
        seeds = [int(x) for x in np.random.SeedSequence([a.seed, gen, 4242]).generate_state(a.eps)]
        eps = rng.standard_normal((a.pairs, D))
        cands = np.stack([theta + s * a.sigma * e for e in eps for s in (1, -1)] + [theta])
        R, n = rollout(a.arm, sh, cands, seeds, games)
        steps += n
        Fv = R.mean(1)[:-1]
        Rk = ranks(Fv).reshape(a.pairs, 2)
        grad = ((Rk[:, 0] - Rk[:, 1])[:, None] * eps).sum(0) / (2 * a.pairs * a.sigma)
        m = b1 * m + (1 - b1) * grad; v = b2 * v + (1 - b2) * grad ** 2
        k = gen + 1
        theta = theta + a.lr * (m / (1 - b1 ** k)) / (np.sqrt(v / (1 - b2 ** k)) + 1e-8)
        print(f"gen {gen} centre {R[-1].mean():.2f} cand_mean {Fv.mean():.2f} cand_max {Fv.max():.2f} steps {steps} t {time.time()-t0:.0f}s", flush=True)
        gen += 1
    ho = [9_000_000 + k for k in range(16)]
    for tag, z in (("heldout16", False), ("heldout16_zeroin", True)):
        r = rollout(a.arm, sh, theta[None], ho, games, z)[0][0]
        print(f"EVAL {tag} mean {r.mean():.2f} sd {r.std():.2f} min {r.min():.1f} max {r.max():.1f}", flush=True)
    print(f"DONE steps {steps} wall {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
