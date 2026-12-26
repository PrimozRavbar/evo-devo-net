"""CONTROL scaling check: char-level LM on tiny Shakespeare (does the task need big N?).
GRU (backprop, truncated BPTT) vs random leaky ESN + ridge readout. Metric: next-char test
accuracy and bits/char. Usage:
  OMP_NUM_THREADS=1 python scripts/charlm_check.py --model gru --N 256 --steps 4000
  OMP_NUM_THREADS=1 python scripts/charlm_check.py --model esn --N 2000
"""
import argparse
import time

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--model", choices=["esn", "gru"], required=True)
p.add_argument("--N", type=int, default=256)
p.add_argument("--steps", type=int, default=4000)
p.add_argument("--seq", type=int, default=100)
p.add_argument("--batch", type=int, default=32)
p.add_argument("--ntrain", type=int, default=200000, help="ESN: train chars for ridge")
p.add_argument("--seed", type=int, default=0)
a = p.parse_args()

txt = open("data/charlm/tinyshakespeare.txt").read()
chars = sorted(set(txt)); V = len(chars)
ids = np.array([chars.index(c) for c in txt], dtype=np.int64)
n = len(ids); tr, va, te = ids[:int(.9 * n)], ids[int(.9 * n):int(.95 * n)], ids[int(.95 * n):]
rng = np.random.default_rng(a.seed); t0 = time.time()


def softmax_ce(z, y):
    z = z - z.max(1, keepdims=True); lp = z - np.log(np.exp(z).sum(1, keepdims=True))
    return -lp[np.arange(len(y)), y].mean() / np.log(2), (z.argmax(1) == y).mean()


if a.model == "gru":
    import torch
    torch.manual_seed(a.seed)
    emb = torch.nn.Embedding(V, 32); rnn = torch.nn.GRU(32, a.N, batch_first=True)
    out = torch.nn.Linear(a.N, V)
    ps = list(emb.parameters()) + list(rnn.parameters()) + list(out.parameters())
    opt = torch.optim.Adam(ps, lr=2e-3); nparam = sum(q.numel() for q in ps)

    def evaluate(d, L=20000):
        with torch.no_grad():
            x = torch.tensor(d[:L])[None]; h, _ = rnn(emb(x[:, :-1])); z = out(h)[0].numpy()
        return softmax_ce(z, d[1:L])
    best = None
    for s in range(a.steps + 1):
        if s % 500 == 0:
            bv, av = evaluate(va); bt, at = evaluate(te)
            if best is None or bv < best[0]: best = (bv, av, bt, at, s)
            print(f"  gru H {a.N} step {s} bpc_val {bv:.3f} acc_val {av:.4f} | {time.time()-t0:.0f}s", flush=True)
        if s == a.steps: break
        st = rng.integers(0, len(tr) - a.seq - 1, a.batch)
        x = torch.tensor(np.stack([tr[i:i + a.seq + 1] for i in st]))
        h, _ = rnn(emb(x[:, :-1])); loss = torch.nn.functional.cross_entropy(out(h).reshape(-1, V), x[:, 1:].reshape(-1))
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(ps, 1.0); opt.step()
    print(f"RESULT CONTROL charlm gru H {a.N} steps {a.steps} best-val step {best[4]} bpc_test {best[2]:.3f} "
          f"acc_test {best[3]:.4f} params {nparam} | {time.time()-t0:.0f}s", flush=True)
else:
    N = a.N; best = None
    Win0 = rng.normal(0, 1, (V, N)); leak0 = rng.uniform(0.1, 1.0, N)
    W0 = np.zeros((N, N)); k = 10
    for i in range(N): W0[rng.choice(N, k, replace=False), i] = rng.normal(0, 1, k)
    rad = np.abs(np.linalg.eigvals(W0)).max() if N <= 2000 else np.sqrt(k)
    for rho in (0.9, 1.0, 1.1):
        for ins in (0.1, 0.3, 1.0):
            W = W0 * rho / rad; Win = Win0 * ins

            def run(d):
                x = np.zeros(N); X = np.empty((len(d), N))
                for t, c in enumerate(d):
                    x = (1 - leak0) * x + leak0 * np.tanh(x @ W + Win[c]); X[t] = x
                return X
            Xtr = run(tr[:a.ntrain + 1]); Ytr = tr[1:a.ntrain + 1]; Xtr = Xtr[:-1]
            Xtr1 = np.hstack([Xtr, np.ones((len(Xtr), 1))]); T = np.eye(V)[Ytr]
            A = Xtr1.T @ Xtr1; B = Xtr1.T @ T
            Xv = run(va[:20001]); Xv1 = np.hstack([Xv[:-1], np.ones((20000, 1))])
            Xt = run(te[:20001]); Xt1 = np.hstack([Xt[:-1], np.ones((20000, 1))])
            for lam in (1e-4, 1e-2, 1.0):
                Wo = np.linalg.solve(A + lam * len(Xtr) * np.eye(N + 1) * 1e-3, B)
                zv = Xv1 @ Wo; av = (zv.argmax(1) == va[1:20001]).mean()
                # bpc via temperature-scaled softmax over ridge outputs (temp fit on val)
                bv, tv = min((softmax_ce(zv * tt, va[1:20001])[0], tt) for tt in (1, 3, 10, 30))
                if best is None or av > best[0]:
                    bt, at = softmax_ce((Xt1 @ Wo) * tv, te[1:20001])
                    best = (av, bv, at, bt, rho, ins, lam)
                print(f"  esn N {N} rho {rho} in {ins} lam {lam} acc_val {av:.4f} bpc_val {bv:.3f} | {time.time()-t0:.0f}s", flush=True)
    print(f"RESULT CONTROL charlm esn N {N} best-by-val acc_test {best[2]:.4f} bpc_test {best[3]:.3f} "
          f"(rho {best[4]} in {best[5]} lam {best[6]}) ntrain {a.ntrain} | {time.time()-t0:.0f}s", flush=True)
