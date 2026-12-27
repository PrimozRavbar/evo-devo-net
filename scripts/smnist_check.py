"""CONTROL baselines for --task smnist | psmnist | sfmnist (tasks2/smnist.py data, 1 pixel/step, 784
steps). Info only; not a framework result. Readout protocol = the dev-net TEST protocol: features
[final state, mean state over time], centered ridge, alpha by val (5000 from train 50000..59999),
fit on 20000 from train 0..49999 (seed SMNIST_SEED), accuracy on the full 10k test set.
  esn : random sparse leaky tanh net (N, k = 10), 3 (rho, in, leak) configs, best by val.
  gru : GRU H (BPTT, Adam lr, batch 64, grad clip 1, linear head on final h) for a time budget;
        logs test acc (2000-sample test subset) vs training FLOPs (3x fwd per sample-step) at
        checkpoints, full 10k at the end; then the FROZEN-GRU CEILING: recurrent + input weights
        frozen, ridge readout refit on [final, mean] h (same protocol as the dev nets).
Usage: OMP_NUM_THREADS=1 python scripts/smnist_check.py --model gru --task smnist --minutes 40
"""
import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from evo_devo_net.tasks2 import smnist as SM  # noqa: E402
from evo_devo_net.tasks2.dyck import _onehot  # noqa: E402
from evo_devo_net.tasks2.reservoir import Flops, _basis  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--model", choices=["esn", "gru"], required=True)
p.add_argument("--task", choices=list(SM.TASKS), required=True)
p.add_argument("--N", type=int, default=1024)
p.add_argument("--H", type=int, default=128)
p.add_argument("--minutes", type=float, default=40.0)
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--batch", type=int, default=64)
p.add_argument("--ckpt", type=int, default=100, help="GRU: steps between checkpoints")
p.add_argument("--seed", type=int, default=0)
a = p.parse_args()
t0 = time.time()
Xtr, ytr, Xte, yte = SM.data(a.task)
rng = np.random.default_rng(SM.SMNIST_SEED)
fi = rng.choice(50000, SM.N_FIT_TEST, replace=False)
vi = 50000 + rng.choice(10000, SM.N_VAL_TEST, replace=False)


def ridge_eval(feat):
    """feat(X uint8 (B, 784)) -> (B, F). Dev-net TEST protocol; returns (acc_val, acc_test, alpha)."""
    Ff, Fv, Ft = feat(Xtr[fi]), feat(Xtr[vi]), feat(Xte)
    e, proj, coef, lam0 = _basis(Ff, Flops())
    Tg = _onehot(ytr[fi], 10)
    ym = Tg.mean(0)
    C = coef(Tg - ym)
    Zv, Zt = proj(Fv), proj(Ft)
    best = None
    for al in SM.ALPHAS:
        Wc = C / (e + al * lam0)[:, None]
        av = float(((Zv @ Wc + ym).argmax(1) == ytr[vi]).mean())
        if best is None or av > best[0]:
            best = (av, float(((Zt @ Wc + ym).argmax(1) == yte).mean()), al)
    return best


if a.model == "esn":
    import scipy.sparse as sp
    r = np.random.default_rng(a.seed)
    N, k = a.N, 10
    rows = np.repeat(np.arange(N), k)
    W0 = sp.csr_matrix((r.standard_normal(N * k) / np.sqrt(k), (rows, r.integers(0, N, N * k))), (N, N))
    win0 = r.uniform(-1, 1, N)
    b = r.uniform(-0.2, 0.2, N)
    best = None
    for rho, ins, leak in [(0.95, 1.0, 0.1), (0.99, 0.5, 0.03), (0.9, 1.0, 0.3)]:
        W = (W0 * rho).T.tocsr()                        # x @ W = (W0 x')'

        def feat(X, W=W, ins=ins, leak=leak):
            out = []
            for i in range(0, len(X), 1000):
                U = X[i:i + 1000] / 255.0
                x = np.zeros((len(U), N))
                m = np.zeros_like(x)
                for t in range(784):
                    x = (1 - leak) * x + leak * np.tanh(W.T.dot(x.T).T + U[:, t:t + 1] * (win0 * ins) + b)
                    m += x
                out.append(np.hstack([x, m / 784]))
            return np.vstack(out)
        av, at, al = ridge_eval(feat)
        print(f"  esn {a.task} N {N} rho {rho} in {ins} leak {leak} acc_val {av:.4f} acc_test {at:.4f} "
              f"alpha {al:.0e} | {time.time() - t0:.0f}s", flush=True)
        if best is None or av > best[0]:
            best = (av, at, rho, ins, leak)
    fwd = 2 * N * k + 2 * N + 8 * N
    print(f"RESULT CONTROL {a.task} esn N {N} best-by-val acc_test {best[1]:.4f} acc_val {best[0]:.4f} "
          f"(rho {best[2]} in {best[3]} leak {best[4]}) features [final, mean] fit {SM.N_FIT_TEST} "
          f"fwd/step {fwd} | {time.time() - t0:.0f}s", flush=True)
else:
    import torch
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    H = a.H
    rnn = torch.nn.GRU(1, H, batch_first=True)
    head = torch.nn.Linear(H, 10)
    ps = list(rnn.parameters()) + list(head.parameters())
    opt = torch.optim.Adam(ps, lr=a.lr)
    fwd_ss = 2 * 3 * (1 * H + H * H) + 6 * 3 * H + 5 * H     # GRU fwd flops per sample-step
    train_ss = 3 * fwd_ss                                      # fwd + bwd ~ 3x fwd
    r = np.random.default_rng(a.seed)
    sub = r.choice(10000, 2000, replace=False)

    def run(X):
        with torch.no_grad():
            hs = []
            for i in range(0, len(X), 1000):
                h, _ = rnn(torch.tensor(X[i:i + 1000, :, None] / 255.0, dtype=torch.float32))
                hs.append(torch.cat([h[:, -1], h.mean(1)], 1).numpy())
            return np.vstack(hs).astype(np.float64)

    def test_acc(idx):
        with torch.no_grad():
            F = run(Xte[idx])
            z = head(torch.tensor(F[:, :H], dtype=torch.float32)).numpy()
        return float((z.argmax(1) == yte[idx]).mean())

    s, flops = 0, 0.0
    budget = a.minutes * 60
    while True:
        if s % a.ckpt == 0:
            print(f"  gru {a.task} H {H} step {s} train_flops {flops:.3e} acc_test2k {test_acc(sub):.4f} "
                  f"| {time.time() - t0:.0f}s", flush=True)
        if time.time() - t0 > budget:
            break
        ii = r.integers(0, 50000, a.batch)
        x = torch.tensor(Xtr[ii, :, None] / 255.0, dtype=torch.float32)
        h, _ = rnn(x)
        loss = torch.nn.functional.cross_entropy(head(h[:, -1]), torch.tensor(ytr[ii]))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(ps, 1.0)
        opt.step()
        s += 1
        flops += train_ss * 784 * a.batch
    full = test_acc(np.arange(10000))
    print(f"RESULT CONTROL {a.task} gru H {H} steps {s} train_flops {flops:.3e} acc_test {full:.4f} "
          f"(full 10k, trained head) fwd/step {fwd_ss} | {time.time() - t0:.0f}s", flush=True)
    av, at, al = ridge_eval(run)
    print(f"RESULT CONTROL {a.task} frozen-gru-ceiling H {H} (weights at step {s}) ridge on [final, mean] h "
          f"fit {SM.N_FIT_TEST}: acc_test {at:.4f} acc_val {av:.4f} alpha {al:.0e} | {time.time() - t0:.0f}s",
          flush=True)
