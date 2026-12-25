"""CONTROL / task check (info only): delayed n-bit parity (tasks2/parity.py), copy of dyck_check.
Same episodes and splits as --task parity (fixed seed PARITY_SEED, fit/val/test 3000/500/1000).
ESN: sparse random leaky tanh net (fan-in 10), DENSE input (every neuron sees the input channel),
x = 0 at each episode start, readout = the task's one-vs-all ridge (dyck.ridge_acc with k = 2: alpha by val
accuracy, refit fit+val, test once) on the final state; small grid (rho, in, leak) picked by val.
GRU-H: BPTT (Adam 1e-3, batch 128, cross-entropy on the final step) on FRESH episodes from the same
generator (independent seeds), checkpoint picked by val accuracy every 250 steps, test once.
Example: python scripts/parity_check.py --model esn --N 200 --n 5 --tau 10 --T 30"""
import argparse
import itertools
import os
import sys
import time

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from evo_devo_net.tasks2 import dyck as D  # noqa: E402
from evo_devo_net.tasks2 import parity as Q  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--model", choices=["esn", "gru"], required=True)
p.add_argument("--N", type=int, default=200)
p.add_argument("--n", type=int, default=Q.N_DEF)
p.add_argument("--tau", type=int, default=Q.TAU_DEF)
p.add_argument("--T", type=int, default=Q.T_DEF)
p.add_argument("--steps", type=int, default=3000)
p.add_argument("--seed", type=int, default=0)
a = p.parse_args()

nf, nv, nt = D.N_FIT, D.N_VAL, D.N_TEST
U, Y = Q.episodes(nf + nv + nt, Q.PARITY_SEED, a.n, a.tau, a.T)
NC = 2
maj = float((Y[nf + nv:] == np.bincount(Y[:nf + nv], minlength=NC).argmax()).mean())
t0 = time.time()
tag = f"parity n {a.n} tau {a.tau} T {a.T}"
if a.model == "esn":
    rng = np.random.default_rng(a.seed)
    N, kk, Din = a.N, 10, 1
    best = None
    for rho, ins, leak in itertools.product([0.9, 1.1], [0.5, 1.5], [0.3, 1.0]):
        rows = np.repeat(np.arange(N), kk)
        W = sp.csr_matrix((rng.standard_normal(N * kk) / np.sqrt(kk) * rho,
                           (rows, rng.integers(0, N, N * kk))), (N, N))
        Win = rng.uniform(-ins, ins, (N, Din))
        b = rng.uniform(-0.2, 0.2, (N, 1))
        S = np.zeros((N, len(U)))
        for t in range(a.T):
            S = (1 - leak) * S + leak * np.tanh(W @ S + Win @ U[:, t].T + b)
        r = D.ridge_acc(S.T, Y, NC)
        print(f"  esn N {N} {tag} rho {rho} in {ins} leak {leak} acc_val {r['acc_val']:.4f} "
              f"acc_test {r['acc_test']:.4f} alpha {r['alpha']:.0e} | {time.time() - t0:.0f}s", flush=True)
        if best is None or r["acc_val"] > best[0]["acc_val"]:
            best = (r, rho, ins, leak)
    r = best[0]
    print(f"RESULT CONTROL esn N {N} {tag} (dense input) best-by-val acc_val {r['acc_val']:.4f} "
          f"acc_test {r['acc_test']:.4f} majority_test {maj:.4f} (rho {best[1]} in {best[2]} leak "
          f"{best[3]}) | {time.time() - t0:.0f}s", flush=True)
else:
    import torch
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    H = a.N
    rnn = torch.nn.GRU(1, H, batch_first=True)
    out = torch.nn.Linear(H, NC)
    params = list(rnn.parameters()) + list(out.parameters())
    opt = torch.optim.Adam(params, 1e-3)
    xv, yv = torch.tensor(U[nf:nf + nv], dtype=torch.float32), Y[nf:nf + nv]
    xt, yt = torch.tensor(U[nf + nv:], dtype=torch.float32), Y[nf + nv:]

    def acc(x, y):
        with torch.no_grad():
            return float((out(rnn(x)[0][:, -1]).argmax(1).numpy() == y).mean())

    best = (-1.0, 0, None)
    for s in range(a.steps):
        ub, yb = Q.episodes(128, 10 ** 7 + 1000 * a.seed + s, a.n, a.tau, a.T)
        loss = torch.nn.functional.cross_entropy(out(rnn(torch.tensor(ub, dtype=torch.float32))[0][:, -1]),
                                                 torch.tensor(yb))
        opt.zero_grad()
        loss.backward()
        opt.step()
        if (s + 1) % 250 == 0 or s == a.steps - 1:
            av = acc(xv, yv)
            if av > best[0]:
                best = (av, s + 1, [q.detach().clone() for q in params])
            print(f"  gru H {H} {tag} step {s + 1} loss {loss.item():.3f} acc_val {av:.4f} | "
                  f"{time.time() - t0:.0f}s", flush=True)
    with torch.no_grad():
        for q, v in zip(params, best[2]):
            q.copy_(v)
    print(f"RESULT CONTROL gru H {H} {tag} steps {a.steps} (fresh data, batch 128) best-val step "
          f"{best[1]} acc_val {best[0]:.4f} acc_test {acc(xt, yt):.4f} majority_test {maj:.4f} params "
          f"{sum(q.numel() for q in params)} | {time.time() - t0:.0f}s", flush=True)
