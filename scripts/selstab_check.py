"""CONTROL (info only) pre-check for game D1 SEL-STAB (docs/dev_genome_study_2026-12-25.md).
Does pruning 30% of a random ESN's recurrent synapses by a LOCAL criterion beat random pruning?
Task: ICL d 2 k 10 (tasks2/icl.py episodes; ridge readout on the query-step state, fit 3000 /
val 500 (alpha) / test 1000, refit on fit+val). ESN: N 500, fan-in 16, w ~ N(0,1)/sqrt(16) * rho,
dense input U[-in, in], bias U[-.2, .2], leaky tanh; config = best unpruned val NMSE of a fixed
4-point (rho, in, leak) grid per seed. Local synapse stats from a 2000-step dev stream (own seed,
concatenated episodes, x reset at episode starts): corr_ij = corr(x_j(t-1), x_i(t)).
Prune criteria (30% of synapses): small |w|, low |corr|, high |corr|, random (3 draws averaged).
Usage: python scripts/selstab_check.py --seeds 5"""
import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from evo_devo_net.tasks2 import icl as I  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--N", type=int, default=500)
p.add_argument("--fi", type=int, default=16)
p.add_argument("--d", type=int, default=2)
p.add_argument("--k", type=int, default=10)
p.add_argument("--frac", type=float, default=0.3)
p.add_argument("--seeds", type=int, default=5)
a = p.parse_args()
GRID = [(0.9, 0.5, 0.5), (0.95, 0.2, 0.3), (0.8, 1.0, 1.0), (1.0, 0.3, 0.2)]
N, F = a.N, a.fi
U, Y = I.episodes(I.N_FIT + I.N_VAL + I.N_TEST, I.ICL_SEED, a.d, a.k)


def run_eps(W, Win, b, leak, U):
    S = np.zeros((len(U), N))
    for t in range(U.shape[1]):
        S = (1 - leak) * S + leak * np.tanh(S @ W.T + U[:, t] @ Win.T + b)
    return S


def score(W, Win, b, leak):
    r = I.ridge_nmse(run_eps(W, Win, b, leak, U), Y)
    return r["nmse_val"], r["nmse_test"]


def dense(src, w):
    W = np.zeros((N, N))
    np.add.at(W, (np.repeat(np.arange(N), F), src.ravel()), w.ravel())
    return W


t0 = time.time()
res = {k: [] for k in ("full", "small|w|", "low|corr|", "high|corr|", "random")}
for s in range(a.seeds):
    g = np.random.default_rng([s, 4242])
    src = np.stack([g.choice(N, F, replace=False) for _ in range(N)])
    z = g.standard_normal((N, F)) / np.sqrt(F)
    Win0 = g.uniform(-1, 1, (N, a.d + 2))
    b = g.uniform(-0.2, 0.2, N)
    best = None
    for rho, ins, leak in GRID:
        v, te = score(dense(src, z * rho), Win0 * ins, b, leak)
        if best is None or v < best[0]:
            best = (v, te, rho, ins, leak)
    v, te, rho, ins, leak = best
    w, Win = z * rho, Win0 * ins
    W = dense(src, w)
    Ud, st = I.dev_stream(2000, 7000 + s, a.d, a.k, with_starts=True)
    X = np.zeros((2000, N))
    x = np.zeros(N)
    for t in range(2000):
        if st[t]:
            x = np.zeros(N)
        x = (1 - leak) * x + leak * np.tanh(W @ x + Win @ Ud[t] + b)
        X[t] = x
    Xp, Xq = X[:-1], X[1:]
    Zp = (Xp - Xp.mean(0)) / (Xp.std(0) + 1e-9)
    Zq = (Xq - Xq.mean(0)) / (Xq.std(0) + 1e-9)
    C = (Zq.T @ Zp) / len(Zp)                       # C[i, j] = corr(x_j(t-1), x_i(t))
    corr = C[np.repeat(np.arange(N), F), src.ravel()].reshape(N, F)
    m = int(round(a.frac * N * F))
    res["full"].append((v, te))
    line = f"seed {s} rho {rho} in {ins} leak {leak} | full val {v:.4f} test {te:.4f}"
    for name, key in (("small|w|", np.abs(w)), ("low|corr|", np.abs(corr)),
                      ("high|corr|", -np.abs(corr))):
        cut = np.argsort(key.ravel(), kind="stable")[:m]
        wp = w.ravel().copy()
        wp[cut] = 0
        r = score(dense(src, wp.reshape(N, F)), Win, b, leak)
        res[name].append(r)
        line += f" | {name} val {r[0]:.4f} test {r[1]:.4f}"
    rr = []
    for q in range(3):
        wp = w.ravel().copy()
        wp[np.random.default_rng([s, 99, q]).choice(N * F, m, replace=False)] = 0
        rr.append(score(dense(src, wp.reshape(N, F)), Win, b, leak))
    r = tuple(np.mean(rr, 0))
    res["random"].append(r)
    line += f" | random(3) val {r[0]:.4f} test {r[1]:.4f} | {time.time() - t0:.0f}s"
    print(line, flush=True)
rnd = np.mean([r[1] for r in res["random"]])
print(f"RESULT CONTROL selstab ESN N {N} fi {F} ICL d {a.d} k {a.k} prune {a.frac:.0%} seeds "
      f"{a.seeds} mean nmse_test: " + " ".join(
          f"{k} {np.mean([r[1] for r in v]):.4f}" for k, v in res.items())
      + " | rel. to random: " + " ".join(
          f"{k} {(np.mean([r[1] for r in v]) - rnd) / rnd:+.3f}" for k, v in res.items()
          if k not in ("full", "random")) + f" | {time.time() - t0:.0f}s", flush=True)
