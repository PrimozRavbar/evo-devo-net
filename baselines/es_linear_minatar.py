"""CONTROL (outside the framework): OpenAI-ES on a linear controller for MinAtar.

Features: for each channel ch (n_ch, per game), count of active cells in cols 0-2 / 3-6 / 7-9 of the 10x10 screen, / 10;
--feat rows adds per channel counts in rows 0-2 / 3-6 / 7-9; plus bias 1. EVAL heldout16_zerofeat: greedy, inputs zeroed. logits = W (6 x 19) . f; action = argmax (ties -> lowest). Protocol as genome scoring: sticky 0.1,
env seeded per episode via minatar_game.env_seed(ep_seed, 1), 1000-step cap. ES: antithetic pairs, centred-rank
fitness, Adam; 8 episode seeds per generation shared by all candidates (CRN). Held-out: seeds 9_000_000 + k.
"""
from __future__ import annotations

import argparse
import time
from multiprocessing import Pool

import numpy as np

from evo_devo_net.genome.minatar_game import ACT_KEY, N_ACT, MinAtarGame

THIRDS = [(0, 3), (3, 7), (7, 10)]
CAP = 1000
_G: dict = {}


def feats(s: np.ndarray) -> np.ndarray:
    f = [s[:, a:b, ch].sum() / 10.0 for ch in range(s.shape[2]) for a, b in THIRDS]
    if _G.get("feat", "cols") == "rows":                                   # --feat rows: + row-third counts per channel
        f += [s[a:b, :, ch].sum() / 10.0 for ch in range(s.shape[2]) for a, b in THIRDS]
    if _G.get("zero", False):                                              # held-out check: inputs zeroed, bias kept
        f = [0.0] * len(f)
    return np.array(f + [1.0])


def episode(W: np.ndarray, ep_seed: int, beta: float = 0.0) -> tuple[float, int]:
    g = _G.setdefault("g", MinAtarGame(_G.get("game", "space_invaders")))
    g.start(ep_seed, 1)
    rng = np.random.default_rng([int(ep_seed), ACT_KEY, 1]) if beta > 0 else None
    ret, t = 0.0, 0
    while t < CAP:
        u = W @ feats(g.env.state())
        if beta > 0:
            p = np.exp(beta * (u - u.max())); p /= p.sum()
            a = min(int(np.searchsorted(np.cumsum(p), rng.random())), N_ACT - 1)
        else:
            a = int(np.argmax(u))
        r, d = g.step(a)
        ret += r; t += 1
        if d:
            break
    return ret, t


def evaluate(args):
    W, seeds, beta = args[:3]
    _G["zero"] = len(args) > 3 and args[3]
    out = [episode(W, s, beta) for s in seeds]
    return float(np.mean([o[0] for o in out])), int(sum(o[1] for o in out)), [o[0] for o in out]


def ranks(x: np.ndarray) -> np.ndarray:
    from scipy.stats import rankdata                                       # ties -> average rank (zero signal on a plateau)
    return (rankdata(x) - 1) / (len(x) - 1) - 0.5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--game", default="space_invaders")
    ap.add_argument("--pairs", type=int, default=32)
    ap.add_argument("--sigma", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=0.03)
    ap.add_argument("--eps", type=int, default=8)
    ap.add_argument("--gens", type=int, default=100)
    ap.add_argument("--step-cap", type=int, default=6_000_000)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--feat", default="cols", choices=["cols", "rows"])
    a = ap.parse_args()
    _G["game"] = a.game
    _G["feat"] = a.feat
    n_ch = MinAtarGame(a.game).n_ch
    D = N_ACT * ((6 if a.feat == "rows" else 3) * n_ch + 1)
    rng = np.random.default_rng([a.seed, 777])
    theta = np.zeros(D)
    m, v, b1, b2 = np.zeros(D), np.zeros(D), 0.9, 0.999
    steps, t0 = 0, time.time()
    print(f"CONTROL es_linear game {a.game} feat {a.feat} n_ch {n_ch} seed {a.seed} params {D} pairs {a.pairs} sigma {a.sigma} lr {a.lr} eps {a.eps}", flush=True)
    with Pool(a.workers) as pool:
        for gen in range(a.gens):
            if steps >= a.step_cap:
                break
            seeds = [int(x) for x in np.random.SeedSequence([a.seed, gen, 4242]).generate_state(a.eps)]
            eps = rng.standard_normal((a.pairs, D))
            cands = [theta + s * a.sigma * e for e in eps for s in (1, -1)] + [theta]
            res = pool.map(evaluate, [(c.reshape(N_ACT, -1), seeds, 0.0) for c in cands], chunksize=4)
            steps += sum(r[1] for r in res)
            F = np.array([r[0] for r in res[:-1]])
            Rk = ranks(F).reshape(a.pairs, 2)
            grad = ((Rk[:, 0] - Rk[:, 1])[:, None] * eps).sum(0) / (2 * a.pairs * a.sigma)
            m = b1 * m + (1 - b1) * grad; v = b2 * v + (1 - b2) * grad ** 2
            k = gen + 1
            theta = theta + a.lr * (m / (1 - b1 ** k)) / (np.sqrt(v / (1 - b2 ** k)) + 1e-8)
            print(f"gen {gen} centre {res[-1][0]:.2f} cand_mean {F.mean():.2f} cand_max {F.max():.2f} steps {steps} t {time.time()-t0:.0f}s", flush=True)
        W = theta.reshape(N_ACT, -1)
        ho = [9_000_000 + k for k in range(16)]
        for beta, tag, z in ((0.0, "heldout16", False), (3.0, "heldout16_softmax3", False), (0.0, "heldout16_zerofeat", True)):
            rets = [r for chunk in pool.map(evaluate, [(W, [s], beta, z) for s in ho]) for r in chunk[2]]
            print(f"EVAL {tag} mean {np.mean(rets):.2f} sd {np.std(rets):.2f} min {np.min(rets):.1f} max {np.max(rets):.1f}", flush=True)
    print(f"DONE steps {steps} wall {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
