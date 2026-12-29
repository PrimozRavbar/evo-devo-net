"""CONTROL ONLY, no grown nets, no ES: is Lorenz-96 (40 sites, F 8, full state) a task where N and local wiring matter?
Random tanh nets + ridge readout, closed-loop forecast. Wirings at the same N, K in-links per cell, one input link per cell:
  random      input site and partners anywhere (cells on a ring of sites)
  local_in    input from the cell's own site +/-2, partners anywhere
  local       input from own site +/-2, partners from cells within +/-1.5 sites
Settings (input scale, spectral scale) and ridge alpha chosen on 10 validation windows at N 1000 per wiring, then kept for larger N.
Score: mean over 20 test windows of the steps until |err|/SD > 0.4 (vpt_inst), in Lyapunov times (lambda 1.68). Untrained seeds: 2.
Usage: OMP_NUM_THREADS=1 python scripts/l96_check.py --log runs/l96/CHECK.log"""
import argparse
import os
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np  # noqa: E402
import scipy.linalg as sl  # noqa: E402
import scipy.sparse as sp  # noqa: E402

D, F, DT, LAM, K = 40, 8.0, 0.02, 1.68, 6
WASH, TRAIN, WARM, HOR = 500, 20000, 200, 500


def traj(n, seed):
    f = lambda x: (np.roll(x, -1) - np.roll(x, 2)) * np.roll(x, 1) - x + F  # noqa: E731
    x, out, h = F + np.random.default_rng(seed).normal(size=D), np.empty((n, D)), DT / 2
    for i in range(-1000, 2 * n):
        a = f(x); b = f(x + h / 2 * a); c = f(x + h / 2 * b); d = f(x + h * c)  # noqa: E702
        x = x + h / 6 * (a + 2 * b + 2 * c + d)
        if i >= 0 and i % 2 == 0:
            out[i // 2] = x
    return out


def net(N, wiring, seed, s_in, rho):
    r = np.random.default_rng(seed)
    site = np.arange(N) * D // N
    ch = r.integers(D, size=N) if wiring == "random" else (site + r.integers(-2, 3, N)) % D
    w_in = sp.csr_matrix((r.uniform(-1, 1, N) * s_in, (np.arange(N), ch)), (N, D))
    half = max(K, int(1.5 * N / D))
    src = (np.arange(N)[:, None] + r.integers(1, half + 1, (N, K)) * r.choice([-1, 1], (N, K))) % N if wiring == "local" else r.integers(N, size=(N, K))
    A = sp.csr_matrix((r.uniform(-1, 1, N * K), (np.repeat(np.arange(N), K), src.ravel())), (N, N))
    v = r.normal(size=N)
    g = []
    for _ in range(100):                                 # spectral radius by growth rate
        v = A @ v; g.append(np.linalg.norm(v)); v /= g[-1]  # noqa: E702
    return A * (rho / np.exp(np.mean(np.log(g[50:])))), w_in, r.uniform(-1, 1, N)


def score(p, y, val, test):
    A, B, b = p
    N, x = A.shape[0], np.zeros(A.shape[0])
    X = np.empty((TRAIN, N + 1)); X[:, N] = 1  # noqa: E702
    for t in range(WASH + TRAIN):
        x = np.tanh(A @ x + B @ y[t] + b)
        if t >= WASH:
            X[t - WASH, :N] = x
    G, C = X.T @ X, X.T @ y[WASH + 1:WASH + TRAIN + 1]

    def roll(W, z):                                      # z (windows, WARM + HOR, D)
        x, u, v = np.zeros((N, len(z))), z[:, 0].T, np.full(len(z), HOR)
        for t in range(WARM + HOR - 1):
            x = np.tanh(A @ x + B @ u + b[:, None])
            u = z[:, t + 1].T
            if t >= WARM - 1:
                h = np.clip(W[:-1].T @ x + W[-1][:, None], -5, 5)
                bad = (np.sqrt(((h - u) ** 2).mean(0)) > 0.4) & (v == HOR)
                v[bad] = t - WARM + 1
                u = h
                if (v < HOR).all():
                    break
        return v.mean() * DT * LAM
    best = (-1, None, None)
    for a in (1e-8, 1e-6, 1e-4):
        W = sl.solve(G + a * TRAIN * np.eye(N + 1), C, assume_a="pos")
        s = roll(W, val)
        if s > best[0]:
            best = (s, a, W)
    return best[0], roll(best[2], test), best[1]


p = argparse.ArgumentParser()
p.add_argument("--log", required=True)
p.add_argument("--Ns", default="1000,4000")
a = p.parse_args()
fh = open(a.log, "a")
say = lambda s: (print(s, flush=True), fh.write(s + "\n"), fh.flush())  # noqa: E731
T0, n_w, L = time.time(), 30, WARM + HOR
y = traj(WASH + TRAIN + 1 + n_w * (L + 100) + 1, 7)
y = (y - y[:TRAIN].mean()) / y[:TRAIN].std()
wins = np.stack([y[(s0 := WASH + TRAIN + 101 + i * (L + 100)):s0 + L] for i in range(n_w)])
val, test = wins[:10], wins[10:]
say(f"persistence-free scale: 1 Lyapunov time = {1 / LAM / DT:.0f} steps, max score {HOR * DT * LAM:.1f} | {time.time() - T0:.0f}s")
sets = {}
for w in ("random", "local_in", "local"):
    r = [(score(net(1000, w, 0, s, q), y, val, test[:1])[0], s, q) for s in (0.1, 0.5) for q in (0.1, 0.6)]
    sets[w] = max(r)[1:]
    say(f"{w}: settings by validation at N 1000 " + " ".join(f"in{s}/rho{q}:{v:.2f}" for v, s, q in r) + f" | {time.time() - T0:.0f}s")
for N in map(int, a.Ns.split(",")):
    for w in sets:
        for seed in (1, 2):
            v, t, al = score(net(N, w, seed, *sets[w]), y, val, test)
            say(f"N {N} {w} seed {seed}: val {v:.2f} TEST {t:.2f} Lyapunov times (alpha {al:g}) | {time.time() - T0:.0f}s")
say("DONE l96_check")
