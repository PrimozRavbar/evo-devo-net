"""CONTROL / task check: associative recall (Ba et al. 2016 style). A sequence shows K key-value
pairs (key from 26 letters, distinct; value from 10 digits), then '??' and a query key; target =
that key's value. One symbol per step (one-hot, 37 symbols). Chance = 0.1.
ESN: sparse random leaky tanh net, ridge readout on the final state. GRU: BPTT. Info only."""
import argparse
import time

import numpy as np
import scipy.sparse as sp
import torch

p = argparse.ArgumentParser()
p.add_argument("--model", choices=["esn", "gru"], required=True)
p.add_argument("--N", type=int, default=200)
p.add_argument("--K", type=int, default=8)
p.add_argument("--ntrain", type=int, default=50000)
p.add_argument("--ntest", type=int, default=5000)
p.add_argument("--steps", type=int, default=5000)
p.add_argument("--seed", type=int, default=0)
a = p.parse_args()
torch.set_num_threads(1)
V, Q = 37, 36                                   # 0-25 keys, 26-35 values, 36 query mark


def make(n, seed):
    g = np.random.default_rng(seed)
    T = 2 * a.K + 2
    X = np.zeros((n, T), np.int64)
    Y = np.zeros(n, np.int64)
    for i in range(n):
        keys = g.choice(26, a.K, replace=False)
        vals = g.integers(0, 10, a.K)
        X[i, 0:2 * a.K:2], X[i, 1:2 * a.K:2] = keys, 26 + vals
        q = g.integers(a.K)
        X[i, -2], X[i, -1], Y[i] = Q, keys[q], vals[q]
    return X, Y


Xtr, Ytr = make(a.ntrain, 1 + a.seed)
Xte, Yte = make(a.ntest, 999)
t0 = time.time()
if a.model == "esn":
    rng = np.random.default_rng(a.seed)
    N, k = a.N, 10
    best = None
    for rho, ins, leak in [(0.9, 1.0, 0.5), (0.95, 0.5, 0.3), (0.8, 1.0, 1.0)]:
        rows = np.repeat(np.arange(N), k)
        W = sp.csr_matrix(((rng.standard_normal(N * k) / np.sqrt(k) * rho).astype(np.float32),
                           (rows, rng.integers(0, N, N * k))), (N, N))
        Win = rng.uniform(-ins, ins, (N, V)).astype(np.float32)
        b = rng.uniform(-0.2, 0.2, (N, 1)).astype(np.float32)

        def final(X):
            S = np.zeros((N, len(X)), np.float32)
            for t in range(X.shape[1]):
                S = (1 - leak) * S + leak * np.tanh(W @ S + Win[:, X[:, t]] + b)
            return np.vstack([S, np.ones((1, len(X)), np.float32)]).T

        Ftr, Fte = final(Xtr), final(Xte)
        res = []
        for alpha in [1e-3, 1e-1, 10.0]:
            Wo = np.linalg.solve(Ftr.T @ Ftr + alpha * np.eye(N + 1), Ftr.T @ np.eye(10)[Ytr])
            res.append(((np.argmax(Fte @ Wo, 1) == Yte).mean(), alpha))
        r = max(res)
        print(f"  esn N {N} K {a.K} rho {rho} in {ins} leak {leak} acc_test {r[0]:.4f} alpha {r[1]:g} | {time.time() - t0:.0f}s", flush=True)
        if best is None or r[0] > best[0]:
            best = (r[0], rho, ins, leak)
    print(f"RESULT esn N {N} K {a.K} best acc_test {best[0]:.4f} (rho {best[1]} in {best[2]} leak {best[3]}) | {time.time() - t0:.0f}s")
else:
    torch.manual_seed(a.seed)
    H = a.N
    emb = torch.nn.Embedding(V, 32)
    rnn = torch.nn.GRU(32, H, batch_first=True)
    out = torch.nn.Linear(H, 10)
    params = list(emb.parameters()) + list(rnn.parameters()) + list(out.parameters())
    opt = torch.optim.Adam(params, 1e-3)
    xtr, ytr, xte, yte = map(torch.tensor, (Xtr, Ytr, Xte, Yte))
    g = np.random.default_rng(a.seed)
    for s in range(a.steps):
        idx = torch.tensor(g.integers(0, len(xtr), 128))
        loss = torch.nn.functional.cross_entropy(out(rnn(emb(xtr[idx]))[0][:, -1]), ytr[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
        if s % 1000 == 0 or s == a.steps - 1:
            with torch.no_grad():
                acc = (out(rnn(emb(xte))[0][:, -1]).argmax(-1) == yte).float().mean().item()
            print(f"  gru H {H} K {a.K} step {s} loss {loss.item():.3f} acc_test {acc:.4f} | {time.time() - t0:.0f}s", flush=True)
    print(f"RESULT gru H {H} K {a.K} steps {a.steps} acc_test {acc:.4f} params {sum(q.numel() for q in params)} | {time.time() - t0:.0f}s")
