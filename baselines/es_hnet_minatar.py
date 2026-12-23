"""CONTROL (outside the framework): OpenAI-ES directly on the weights of a fixed net shaped like a grown hypernet.

Net: same neuron as genome/net.py, x = tanh(sum w * x_in + bias), one hop per env step (recurrent: hidden/motor state
carries over within the episode, reset to 0 at episode start). Layout = minatar_game.layout(stride 2, n_ch, H): sensor
cells read the screen (bit, or 2 bit - 1 with --sensor-code pm1), H hidden units on free cells, 6 motor units.
Wiring: fixed random local sparse; every hidden and motor unit draws F distinct inputs (without replacement) from the
sensor + hidden cells within Chebyshev radius R (all of them if fewer than F; self-loops allowed for hidden), by a
fixed rng (--wire-seed). ES evolves all weights and biases directly; init w ~ N(0, 1/F) (rng [seed, 991]), bias 0.
Action = argmax of motor x, ties -> lowest index. Protocol as es_linear_minatar: sticky 0.1, env seeded per episode via
minatar_game.env_seed(ep_seed, 1), 1000-step cap, 8 CRN episode seeds per generation, average-rank fitness, Adam.
Held-out greedy on seeds 9_000_000 + k (16); heldout16_zeroin = same with every sensor input set to 0.
"""
from __future__ import annotations

import argparse
import time
from multiprocessing import Pool

import numpy as np

from evo_devo_net.genome.minatar_game import N_ACT, MinAtarGame, layout

CAP = 1000                                                                 # main() sets 5000 for --game tetris
_G: dict = {}


def layout_any(n_ch: int, H: int, rows: int = 10, cols: int = 10):
    """minatar_game.layout(2, n_ch, H) for n_ch <= 6. For n_ch > 6 (local to this CONTROL): same spacing rule with a
    taller pixel block, (2 ceil(n_ch / 3) s) x (3 s), s = 2; motors on the first sensor-free row at or below the middle."""
    if n_ch <= 6 and rows == cols == 10:
        return layout(2, n_ch, H)
    s, bh = 2, 2 * int(np.ceil(n_ch / 3))                                  # non-10x10 screens (tetris 21x10): same rule
    Hg, Wg = bh * rows, 3 * s * cols
    r, c, ch = [z.ravel() for z in np.meshgrid(np.arange(rows), np.arange(cols), np.arange(n_ch), indexing="ij")]
    ys, xs = bh * r + s * (ch // 3), 3 * s * c + s * (ch % 3)
    sensors = (ys * Wg + xs).astype(np.int64)
    taken = np.zeros(Hg * Wg, bool); taken[sensors] = True
    my = next(y for y in range(Hg // 2, Hg) if y not in set(ys.tolist()))
    motors = np.array([my * Wg + int(round((k + 0.5) * Wg / N_ACT)) for k in range(N_ACT)], np.int64)
    taken[my * Wg:(my + 1) * Wg] = True
    hidden = np.sort(np.random.default_rng(20261224).choice(np.flatnonzero(~taken), H, replace=False)).astype(np.int64)
    return Hg, Wg, sensors, motors, hidden


def build(n_ch: int, H: int, F: int, R: int, wire_seed: int, rows: int = 10, cols: int = 10):
    Hg, Wg, sensors, motors, hidden = layout_any(n_ch, H, rows, cols)
    return wire(Wg, sensors, motors, hidden, H, F, R, wire_seed)


def wire(Wg, sensors, motors, hidden, H: int, F: int, R: int, wire_seed: int):
    srcs = np.concatenate([sensors, hidden])                               # source index: 0..S-1 sensors, S.. hidden
    sy, sx = srcs // Wg, srcs % Wg
    rng = np.random.default_rng([wire_seed, 5150])
    units = np.concatenate([hidden, motors])                               # unit u: 0..H-1 hidden, H..H+5 motors
    idx = np.zeros((len(units), F), np.int64)
    mask = np.zeros((len(units), F))
    n_in = []
    for u, c in enumerate(units):
        cand = np.flatnonzero((np.abs(sy - c // Wg) <= R) & (np.abs(sx - c % Wg) <= R))
        pick = cand if len(cand) <= F else rng.choice(cand, F, replace=False)
        idx[u, :len(pick)] = pick; mask[u, :len(pick)] = 1.0
        n_in.append(len(pick))
    return dict(S=len(sensors), H=H, idx=idx, mask=mask, n_in=np.array(n_in), n_sens_in=int((idx < len(sensors)).__and__(mask > 0).sum()),
                motor_sens=int(((idx[H:] < len(sensors)) & (mask[H:] > 0)).sum()))


def episode(theta: np.ndarray, ep_seed: int, zero: bool) -> tuple[float, int]:
    net, code = _G["net"], _G["code"]
    g = _G.setdefault("g", MinAtarGame(_G["game"]))
    U, F, S, H = net["idx"].shape[0], net["idx"].shape[1], net["S"], net["H"]
    w = theta[:U * F].reshape(U, F) * net["mask"]
    b = theta[U * F:]
    x = np.zeros(U)
    g.start(ep_seed, 1)
    ret, t = 0.0, 0
    while t < _G.get("cap", CAP):
        s = g.env.state().reshape(-1).astype(np.float64)                   # order (r, c, ch), as minatar_game.layout
        if code == "pm1":
            s = 2.0 * s - 1.0
        if zero:
            s = np.zeros_like(s)
        v = np.concatenate([s, x[:H]])
        x = np.tanh((w * v[net["idx"]]).sum(1) + b)                        # one hop from the previous state
        r, d = g.step(int(np.argmax(x[H:])))
        ret += r; t += 1
        if d:
            break
    return ret, t


def evaluate(args):
    theta, seeds, zero = args
    out = [episode(theta, s, zero) for s in seeds]
    return float(np.mean([o[0] for o in out])), int(sum(o[1] for o in out)), [o[0] for o in out]


def ranks(x: np.ndarray) -> np.ndarray:
    from scipy.stats import rankdata                                       # ties -> average rank
    return (rankdata(x) - 1) / (len(x) - 1) - 0.5


def init_worker(cfg):
    _G.update(cfg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--game", default="space_invaders")                   # the task (MinAtar environment)
    ap.add_argument("--H", type=int, default=64)
    ap.add_argument("--F", type=int, default=16)
    ap.add_argument("--R", type=int, default=2)
    ap.add_argument("--wire-seed", type=int, default=20261225)
    ap.add_argument("--sensor-code", default="01", choices=["01", "pm1"])
    ap.add_argument("--pairs", type=int, default=32)
    ap.add_argument("--sigma", type=float, default=0.05)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--eps", type=int, default=8)
    ap.add_argument("--gens", type=int, default=100)
    ap.add_argument("--step-cap", type=int, default=6_000_000)
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()
    g_ = MinAtarGame(a.game)
    n_ch, (rows, cols) = g_.n_ch, g_.env.state_shape()[:2]
    net = build(n_ch, a.H, a.F, a.R, a.wire_seed, rows, cols)
    U = net["idx"].shape[0]
    D = U * a.F + U
    cfg = dict(game=a.game, net=net, code=a.sensor_code, cap=5000 if a.game == "tetris" else CAP)
    _G.update(cfg)
    theta = np.concatenate([np.random.default_rng([a.seed, 991]).standard_normal(U * a.F) / np.sqrt(a.F), np.zeros(U)])
    rng = np.random.default_rng([a.seed, 777])
    m, v, b1, b2 = np.zeros(D), np.zeros(D), 0.9, 0.999
    steps, t0 = 0, time.time()
    ni = net["n_in"]
    print(f"CONTROL es_hnet task {a.game} n_ch {n_ch} seed {a.seed} H {a.H} F {a.F} R {a.R} wire_seed {a.wire_seed} code {a.sensor_code} "
          f"params {D} pairs {a.pairs} sigma {a.sigma} lr {a.lr} eps {a.eps} | fan-in hidden mean {ni[:a.H].mean():.1f} "
          f"motor {ni[a.H:].tolist()} sensor->unit axons {net['n_sens_in']} sensor->motor {net['motor_sens']}", flush=True)
    with Pool(a.workers, initializer=init_worker, initargs=(cfg,)) as pool:
        for gen in range(a.gens):
            if steps >= a.step_cap:
                break
            seeds = [int(x) for x in np.random.SeedSequence([a.seed, gen, 4242]).generate_state(a.eps)]
            eps = rng.standard_normal((a.pairs, D))
            cands = [theta + s * a.sigma * e for e in eps for s in (1, -1)] + [theta]
            res = pool.map(evaluate, [(c, seeds, False) for c in cands], chunksize=4)
            steps += sum(r[1] for r in res)
            Fv = np.array([r[0] for r in res[:-1]])
            Rk = ranks(Fv).reshape(a.pairs, 2)
            grad = ((Rk[:, 0] - Rk[:, 1])[:, None] * eps).sum(0) / (2 * a.pairs * a.sigma)
            m = b1 * m + (1 - b1) * grad; v = b2 * v + (1 - b2) * grad ** 2
            k = gen + 1
            theta = theta + a.lr * (m / (1 - b1 ** k)) / (np.sqrt(v / (1 - b2 ** k)) + 1e-8)
            print(f"gen {gen} centre {res[-1][0]:.2f} cand_mean {Fv.mean():.2f} cand_max {Fv.max():.2f} steps {steps} t {time.time()-t0:.0f}s", flush=True)
        ho = [9_000_000 + k for k in range(16)]
        for tag, z in (("heldout16", False), ("heldout16_zeroin", True)):
            rets = [r for chunk in pool.map(evaluate, [(theta, [s], z) for s in ho]) for r in chunk[2]]
            print(f"EVAL {tag} mean {np.mean(rets):.2f} sd {np.std(rets):.2f} min {np.min(rets):.1f} max {np.max(rets):.1f}", flush=True)
    print(f"DONE steps {steps} wall {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
