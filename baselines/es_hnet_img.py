"""CONTROL (outside the framework): OpenAI-ES directly on the weights of a fixed hypernet-shaped net, image task (pre-check B).

Task: image classification as a 1-step bandit. Each episode step shows one 28x28 image; action = argmax motor x
(ties -> lowest index); reward 1 if action == label else 0. Fitness = mean bandit reward on a minibatch (CRN: every
candidate sees the same 256 training images per generation). No margins/log-probs.
Net: neuron and wiring as es_hnet_minatar (x = tanh(sum w x_in + b); wire(): every hidden/motor unit draws F distinct
inputs from sensor + hidden cells within Chebyshev radius R, fixed rng). Layout: 56x56 grid, pixel (r, c) sensor at
(2r, 2c) reading the grey value in [0, 1]; 10 motors on row 27 at odd cols spread evenly; H hidden on random free cells
(rng 20261224). Per image: state reset to 0, input held, `--hops` synchronous hops; action from motor x after the last.
OpenAI-ES antithetic, average-rank fitness, Adam. Budget counts every image shown to every candidate (incl. centre).
Held-out: full 10k test set; test_zeroin = all sensors 0."""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from baselines.es_hnet_minatar import ranks, wire  # noqa: E402
from baselines.img_data import load  # noqa: E402

N_CLS = 10


def layout(H: int):
    Hg = Wg = 56
    r, c = [z.ravel() for z in np.meshgrid(np.arange(28), np.arange(28), indexing="ij")]
    sensors = (2 * r * Wg + 2 * c).astype(np.int64)                        # order = image ravel order
    cols = [2 * int(round((k + 0.5) * Wg / N_CLS / 2)) + 1 for k in range(N_CLS)]
    motors = np.array([27 * Wg + min(x, Wg - 1) for x in cols], np.int64)
    taken = np.zeros(Hg * Wg, bool); taken[sensors] = True; taken[motors] = True
    hidden = np.sort(np.random.default_rng(20261224).choice(np.flatnonzero(~taken), H, replace=False)).astype(np.int64)
    return Hg, Wg, sensors, motors, hidden


class Net:
    def __init__(self, H, F, R, wire_seed, hops):
        Hg, Wg, sensors, motors, hidden = layout(H)
        n = wire(Wg, sensors, motors, hidden, H, F, R, wire_seed)
        self.n, self.H, self.F, self.hops, self.S = n, H, F, hops, n["S"]
        U = n["idx"].shape[0]
        self.U = U
        m = n["mask"].ravel() > 0
        self.sel = np.flatnonzero(m)                                       # theta positions of real axons
        rows = np.repeat(np.arange(U), F)[m]
        self.W0 = sp.csr_matrix((np.ones(m.sum(), np.float32), (rows, n["idx"].ravel()[m])), shape=(U, self.S + H))
        # csr reorders by (row, col); keep the map from sel order to csr data order
        order = np.lexsort((n["idx"].ravel()[m], rows))
        self.perm = order
        self.D = U * F + U

    def act(self, theta, X):
        """X: (B, 784) float32 -> actions (B,)."""
        W = self.W0.copy()
        W.data = theta[:self.U * self.F][self.sel][self.perm].astype(np.float32)
        b = theta[self.U * self.F:].astype(np.float32)[:, None]
        B = X.shape[0]
        x = np.zeros((self.U, B), np.float32)
        XT = X.T
        for _ in range(self.hops):
            v = np.concatenate([XT, x[:self.H]], 0)
            x = np.tanh(W @ v + b)
        return np.argmax(x[self.H:], 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dataset", default="fashion")
    ap.add_argument("--H", type=int, default=512)
    ap.add_argument("--F", type=int, default=16)
    ap.add_argument("--R", type=int, default=8)
    ap.add_argument("--hops", type=int, default=4)
    ap.add_argument("--wire-seed", type=int, default=20261225)
    ap.add_argument("--pairs", type=int, default=32)
    ap.add_argument("--sigma", type=float, default=0.05)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--budget", type=int, default=24_000_000)
    ap.add_argument("--log-every", type=int, default=20)
    a = ap.parse_args()
    xtr, ytr, xte, yte = load(a.dataset)
    xtr, xte = xtr.reshape(-1, 784), xte.reshape(-1, 784)
    net = Net(a.H, a.F, a.R, a.wire_seed, a.hops)
    n = net.n
    theta = np.concatenate([np.random.default_rng([a.seed, 991]).standard_normal(net.U * a.F) / np.sqrt(a.F), np.zeros(net.U)])
    theta[:net.U * a.F] *= n["mask"].ravel()
    rng = np.random.default_rng([a.seed, 777])
    D = net.D
    m, v, b1, b2 = np.zeros(D), np.zeros(D), 0.9, 0.999
    ni = n["n_in"]
    print(f"CONTROL es_hnet_img dataset {a.dataset} seed {a.seed} H {a.H} F {a.F} R {a.R} hops {a.hops} params {D} "
          f"(axons {len(net.sel)}) pairs {a.pairs} sigma {a.sigma} lr {a.lr} batch {a.batch} budget {a.budget} | fan-in hidden "
          f"mean {ni[:a.H].mean():.1f} motor {ni[a.H:].tolist()} sensor->unit {n['n_sens_in']} sensor->motor {n['motor_sens']}", flush=True)
    imgs, t0, gen = 0, time.time(), 0
    test_acc = lambda th, X: float((net.act(th, X) == yte).mean())  # noqa: E731
    while imgs < a.budget:
        bi = np.random.default_rng([a.seed, gen, 4242]).choice(len(xtr), a.batch, replace=False)
        Xb, yb = xtr[bi], ytr[bi]
        eps = rng.standard_normal((a.pairs, D))
        eps[:, :net.U * a.F] *= n["mask"].ravel()
        Fv = np.array([[float((net.act(theta + s * a.sigma * e, Xb) == yb).mean()) for s in (1, -1)] for e in eps])
        centre = float((net.act(theta, Xb) == yb).mean())
        imgs += (2 * a.pairs + 1) * a.batch
        Rk = ranks(Fv.ravel()).reshape(a.pairs, 2)
        grad = ((Rk[:, 0] - Rk[:, 1])[:, None] * eps).sum(0) / (2 * a.pairs * a.sigma)
        m = b1 * m + (1 - b1) * grad; v = b2 * v + (1 - b2) * grad ** 2
        k = gen + 1
        theta = theta + a.lr * (m / (1 - b1 ** k)) / (np.sqrt(v / (1 - b2 ** k)) + 1e-8)
        if gen % a.log_every == 0:
            extra = f" test2k {float((net.act(theta, xte[:2000]) == yte[:2000]).mean()):.4f}" if gen % (a.log_every * 10) == 0 else ""
            print(f"gen {gen} centre {centre:.4f} cand_mean {Fv.mean():.4f} cand_max {Fv.max():.4f} imgs {imgs} "
                  f"|theta| {np.linalg.norm(theta):.1f} t {time.time()-t0:.0f}s{extra}", flush=True)
        gen += 1
    print(f"EVAL test_acc {test_acc(theta, xte):.4f} test_zeroin {test_acc(theta, np.zeros_like(xte)):.4f} "
          f"train10k {float((net.act(theta, xtr[:10000]) == ytr[:10000]).mean()):.4f} gens {gen} imgs {imgs}", flush=True)
    print(f"DONE wall {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
