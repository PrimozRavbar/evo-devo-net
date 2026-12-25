"""CONTROL / task check (info only): in-context linear regression (Garg et al. 2022 style).
Each episode: a new random w in R^d; k pairs (x_i, y_i = w.x_i) shown one per step, then a query x
with y masked; target = w.x_query. Score = NMSE at the query (0 = perfect, 1 = predicting the mean).
Least squares on the k pairs is optimal (0 when k >= d).
ESN: sparse random leaky tanh net, ridge readout on the final state, small grid over (rho, in, leak).
GRU: BPTT on the final step."""
import argparse
import time

import numpy as np
import scipy.sparse as sp
import torch

p = argparse.ArgumentParser()
p.add_argument("--model", choices=["esn", "gru"], required=True)
p.add_argument("--N", type=int, default=200)
p.add_argument("--d", type=int, default=10)
p.add_argument("--k", type=int, default=20)
p.add_argument("--ntrain", type=int, default=50000)
p.add_argument("--ntest", type=int, default=5000)
p.add_argument("--steps", type=int, default=10000)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--one-ch", type=float, default=0.0, help="CONTROL layout: if >0, only this fraction of neurons get input, each from ONE channel (as in the devnet game)")
p.add_argument("--in-gate", type=float, default=0.0, help="CONTROL: fraction of input synapses that are gates: pre = (W x + Win_drive u) * prod sigmoid(Win_gate u) + b")
a = p.parse_args()
torch.set_num_threads(1)


def make(n, seed):
    g = np.random.default_rng(seed)
    w = g.standard_normal((n, a.d))
    X = g.standard_normal((n, a.k + 1, a.d))
    Y = np.einsum("nkd,nd->nk", X, w)
    m = np.ones((n, a.k + 1))
    m[:, -1] = 0
    U = np.concatenate([X, (Y * m)[..., None], m[..., None]], -1).astype(np.float32)
    return U, Y[:, -1].astype(np.float32)


Utr, Ytr = make(a.ntrain, 1 + a.seed)
Ute, Yte = make(a.ntest, 999)
nmse = lambda pr, y: float(((pr - y) ** 2).mean() / y.var())
t0 = time.time()
if a.model == "esn":
    rng = np.random.default_rng(a.seed)
    N, kk, D = a.N, 10, Utr.shape[-1]
    best = None
    for rho, ins, leak in [(0.9, 0.5, 0.5), (0.95, 0.2, 0.3), (0.8, 1.0, 1.0), (1.0, 0.3, 0.2)]:
        rows = np.repeat(np.arange(N), kk)
        W = sp.csr_matrix(((rng.standard_normal(N * kk) / np.sqrt(kk) * rho).astype(np.float32),
                           (rows, rng.integers(0, N, N * kk))), (N, N))
        Win = rng.uniform(-ins, ins, (N, D)).astype(np.float32)
        if a.one_ch > 0:
            keep = np.zeros((N, D), np.float32)
            hit = rng.random(N) < a.one_ch
            keep[np.flatnonzero(hit), rng.integers(0, D, hit.sum())] = 1
            Win *= keep * np.sqrt(D)
        b = rng.uniform(-0.2, 0.2, (N, 1)).astype(np.float32)
        Gm = (rng.random((N, D)) < a.in_gate) & (Win != 0)       # gate-type input synapses
        Wd, Wg = np.where(Gm, 0, Win).astype(np.float32), np.where(Gm, Win, 0).astype(np.float32)

        def final(U):
            S = np.zeros((N, len(U)), np.float32)
            for t in range(U.shape[1]):
                if a.in_gate > 0:
                    Z = Wg[:, :, None] * U[:, t].T[None]          # (N, D, B)
                    g = np.prod(np.where(Gm[:, :, None], 1 / (1 + np.exp(-Z)), 1.0), 1)
                    S = (1 - leak) * S + leak * np.tanh((W @ S + Wd @ U[:, t].T) * g + b)
                else:
                    S = (1 - leak) * S + leak * np.tanh(W @ S + Win @ U[:, t].T + b)
            return np.vstack([S, np.ones((1, len(U)), np.float32)]).T

        Ftr, Fte = final(Utr), final(Ute)
        res = []
        for alpha in [1e-4, 1e-2, 1.0]:
            Wo = np.linalg.solve(Ftr.T @ Ftr + alpha * np.eye(N + 1), Ftr.T @ Ytr)
            res.append((nmse(Fte @ Wo, Yte), alpha))
        r = min(res)
        print(f"  esn N {N} d {a.d} k {a.k} in_gate {a.in_gate} gates {int(Gm.sum())}/{int((Win != 0).sum())} rho {rho} in {ins} leak {leak} nmse_test {r[0]:.4f} alpha {r[1]:g} | {time.time() - t0:.0f}s", flush=True)
        if best is None or r[0] < best[0]:
            best = (r[0], rho, ins, leak)
    print(f"RESULT esn N {N} d {a.d} k {a.k} in_gate {a.in_gate} best nmse_test {best[0]:.4f} (rho {best[1]} in {best[2]} leak {best[3]}) | {time.time() - t0:.0f}s")
else:
    torch.manual_seed(a.seed)
    H = a.N
    rnn = torch.nn.GRU(Utr.shape[-1], H, batch_first=True)
    out = torch.nn.Linear(H, 1)
    params = list(rnn.parameters()) + list(out.parameters())
    opt = torch.optim.Adam(params, 1e-3)
    xtr, ytr, xte, yte = map(torch.tensor, (Utr, Ytr, Ute, Yte))
    g = np.random.default_rng(a.seed)
    for s in range(a.steps):
        idx = torch.tensor(g.integers(0, len(xtr), 128))
        loss = ((out(rnn(xtr[idx])[0][:, -1])[:, 0] - ytr[idx]) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if s % 2000 == 0 or s == a.steps - 1:
            with torch.no_grad():
                e = nmse(out(rnn(xte)[0][:, -1])[:, 0].numpy(), Yte)
            print(f"  gru H {H} d {a.d} k {a.k} step {s} loss {loss.item():.3f} nmse_test {e:.4f} | {time.time() - t0:.0f}s", flush=True)
    print(f"RESULT gru H {H} d {a.d} k {a.k} steps {a.steps} nmse_test {e:.4f} params {sum(q.numel() for q in params)} | {time.time() - t0:.0f}s")
