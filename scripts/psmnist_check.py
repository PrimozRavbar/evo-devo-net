"""CONTROL / task check: permuted pixel-by-pixel MNIST (784 steps, 1 pixel per step, fixed
permutation). Questions: do random nets lose clearly to backprop, and does size (N) help?
ESN: sparse random leaky tanh net, ridge readout on the final state. GRU: BPTT, same data.
Info only; not a framework result."""
import argparse
import time

import numpy as np
import scipy.sparse as sp
import torch

p = argparse.ArgumentParser()
p.add_argument("--data", required=True)
p.add_argument("--model", choices=["esn", "gru"], required=True)
p.add_argument("--N", type=int, default=500)
p.add_argument("--ntrain", type=int, default=20000)
p.add_argument("--ntest", type=int, default=5000)
p.add_argument("--steps", type=int, default=1500)
p.add_argument("--seed", type=int, default=0)
a = p.parse_args()
torch.set_num_threads(1)
z = np.load(a.data)
perm = np.random.default_rng(12345).permutation(784)
Xtr = (z["x_train"].reshape(-1, 784)[:, perm] / 255.0).astype(np.float32)[: a.ntrain]
Ytr = z["y_train"][: a.ntrain]
Xte = (z["x_test"].reshape(-1, 784)[:, perm] / 255.0).astype(np.float32)[: a.ntest]
Yte = z["y_test"][: a.ntest]
t0 = time.time()

if a.model == "esn":
    rng = np.random.default_rng(a.seed)
    N, k = a.N, 10
    best = None
    for rho, ins, leak in [(0.95, 1.0, 0.1), (0.99, 0.5, 0.03), (0.9, 1.0, 0.3)]:
        rows = np.repeat(np.arange(N), k)
        W = sp.csr_matrix(((rng.standard_normal(N * k) / np.sqrt(k) * rho).astype(np.float32),
                           (rows, rng.integers(0, N, N * k))), (N, N))
        win = rng.uniform(-ins, ins, (N, 1)).astype(np.float32)
        b = rng.uniform(-0.2, 0.2, (N, 1)).astype(np.float32)

        def final(X):
            S = np.zeros((N, len(X)), np.float32)
            for t in range(784):
                S = (1 - leak) * S + leak * np.tanh(W @ S + win * X[:, t][None] + b)
            return np.vstack([S, np.ones((1, len(X)), np.float32)]).T

        Ftr, Fte = final(Xtr), final(Xte)
        Y = np.eye(10)[Ytr]
        res = []
        for alpha in [1e-3, 1e-1, 10.0]:
            Wo = np.linalg.solve(Ftr.T @ Ftr + alpha * np.eye(N + 1), Ftr.T @ Y)
            res.append(((np.argmax(Fte @ Wo, 1) == Yte).mean(), alpha))
        r = max(res)
        print(f"  esn N {N} rho {rho} in {ins} leak {leak} acc_test {r[0]:.4f} alpha {r[1]:g} | {time.time() - t0:.0f}s", flush=True)
        if best is None or r[0] > best[0]:
            best = (r[0], rho, ins, leak)
    print(f"RESULT esn N {N} best acc_test {best[0]:.4f} (rho {best[1]} in {best[2]} leak {best[3]}) ntrain {a.ntrain} | {time.time() - t0:.0f}s")
else:
    torch.manual_seed(a.seed)
    H = a.N
    rnn = torch.nn.GRU(1, H, batch_first=True)
    out = torch.nn.Linear(H, 10)
    params = list(rnn.parameters()) + list(out.parameters())
    opt = torch.optim.Adam(params, 1e-3)
    xtr, ytr = torch.tensor(Xtr)[..., None], torch.tensor(Ytr)
    xte, yte = torch.tensor(Xte)[..., None], torch.tensor(Yte)
    g = np.random.default_rng(a.seed)

    def test():
        with torch.no_grad():
            return np.mean([(out(rnn(xte[i:i + 500])[0][:, -1]).argmax(-1) == yte[i:i + 500]).float().mean().item()
                            for i in range(0, len(xte), 500)])

    for s in range(a.steps):
        idx = torch.tensor(g.integers(0, len(xtr), 64))
        loss = torch.nn.functional.cross_entropy(out(rnn(xtr[idx])[0][:, -1]), ytr[idx])
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if s % 250 == 0 or s == a.steps - 1:
            acc = test()
            print(f"  gru H {H} step {s} loss {loss.item():.3f} acc_test {acc:.4f} | {time.time() - t0:.0f}s", flush=True)
    print(f"RESULT gru H {H} steps {a.steps} acc_test {acc:.4f} params {sum(q.numel() for q in params)} | {time.time() - t0:.0f}s")
