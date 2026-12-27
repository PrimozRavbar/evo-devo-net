"""CONTROL gap check: adding problem T=200 (Hochreiter & Schmidhuber 1997; Le et al. 2015 version:
one marked value in each half). Target = sum of 2 marked values; baseline MSE 0.167 (predict 1).
  esn : UNTRAINED random leaky tanh net N + ridge readout on [final, mean] state; small config grid,
        best by val MSE. Reports test MSE.
  gru : GRU H, BPTT (Adam), --minutes wall budget, best-by-val test MSE.
CONTROL only, not a framework result. 1 thread.
"""
import argparse, time
import numpy as np, torch
torch.set_num_threads(1)
p = argparse.ArgumentParser()
p.add_argument("--model", choices=["esn", "gru"], required=True)
p.add_argument("--N", type=int, default=256)
p.add_argument("--T", type=int, default=200)
p.add_argument("--ntr", type=int, default=8000)
p.add_argument("--minutes", type=float, default=10)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--final-only", dest="fo", type=int, default=0, help="esn: ridge on final state only")
a = p.parse_args()
t0 = time.time()


def batch(n, rng):
    v = rng.uniform(0, 1, (n, a.T)).astype(np.float32)
    m = np.zeros((n, a.T), np.float32)
    h = a.T // 2
    m[np.arange(n), rng.integers(0, h, n)] = 1
    m[np.arange(n), rng.integers(h, a.T, n)] = 1
    return np.stack([v, m], 2), (v * m).sum(1)


rv = np.random.default_rng(999)
Xva, yva = batch(2000, rv)
Xte, yte = batch(4000, rv)
print(f"adding T {a.T} baseline test MSE (predict mean) {np.mean((yte - yte.mean())**2):.4f}", flush=True)
if a.model == "esn":
    g = torch.Generator().manual_seed(a.seed)
    N = a.N
    W0 = torch.randn(N, N, generator=g)
    W0 /= torch.linalg.eigvals(W0).abs().max()
    Win0 = torch.randn(2, N, generator=g)
    b = (torch.rand(N, generator=g) - 0.5) * 0.4
    Xtr, ytr = batch(a.ntr, np.random.default_rng(a.seed + 1))

    def feat(X, W, Win, leak):
        out = []
        for i in range(0, len(X), 1000):
            U = torch.tensor(X[i:i + 1000])
            x = torch.zeros(len(U), N); s = torch.zeros_like(x)
            for t in range(a.T):
                x = (1 - leak) * x + leak * torch.tanh(x @ W + U[:, t] @ Win + b)
                s += x
            out.append(x if a.fo else torch.cat([x, s / a.T], 1))
        return torch.cat(out).double()

    best = None
    for rho, ins, leak in [(0.95, 1.0, 1.0), (0.99, 1.0, 0.1), (1.0, 2.0, 0.05)]:
        W, Win = (W0 * rho).T.contiguous(), Win0 * ins
        F = [feat(X, W, Win, leak) for X in (Xtr, Xva, Xte)]
        mu, sd = F[0].mean(0), F[0].std(0) + 1e-8
        F = [torch.cat([(f - mu) / sd, torch.ones(len(f), 1, dtype=torch.float64)], 1) for f in F]
        G = F[0].T @ F[0]; c = F[0].T @ torch.tensor(ytr, dtype=torch.float64)
        for al in [1e-4, 1e-2, 1, 1e2, 1e4]:
            w = torch.linalg.solve(G + al * len(F[0]) * 1e-3 * torch.eye(len(G), dtype=torch.float64), c)
            mv = float(((F[1] @ w).numpy() - yva) .__pow__(2).mean())
            mt = float(((F[2] @ w).numpy() - yte).__pow__(2).mean())
            if best is None or mv < best[0]:
                best = (mv, mt, rho, ins, leak, al)
        print(f"  esn N {N} rho {rho} in {ins} leak {leak} best-so-far val {best[0]:.4f} test {best[1]:.4f} | {time.time()-t0:.0f}s", flush=True)
    print(f"RESULT CONTROL adding T {a.T} random-esn N {N} ridge{" final-only" if a.fo else " [final,mean]"} test MSE {best[1]:.4f} val {best[0]:.4f} cfg {best[2:]} ntr {a.ntr} | {time.time()-t0:.0f}s", flush=True)
else:
    torch.manual_seed(a.seed)
    H = a.N
    rnn = torch.nn.GRU(2, H, batch_first=True); head = torch.nn.Linear(H, 1)
    opt = torch.optim.Adam(list(rnn.parameters()) + list(head.parameters()), lr=1e-3)
    rng = np.random.default_rng(a.seed + 1)

    def pred(X):
        with torch.no_grad():
            return torch.cat([head(rnn(torch.tensor(X[i:i+1000]))[0][:, -1])[:, 0] for i in range(0, len(X), 1000)]).numpy()
    s, best = 0, (9, 9, 0)
    while time.time() - t0 < a.minutes * 60:
        X, y = batch(64, rng)
        loss = ((head(rnn(torch.tensor(X))[0][:, -1])[:, 0] - torch.tensor(y)) ** 2).mean()
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(rnn.parameters(), 1.0); opt.step(); s += 1
        if s % 250 == 0:
            mv = float(((pred(Xva) - yva) ** 2).mean())
            if mv < best[0]:
                best = (mv, float(((pred(Xte) - yte) ** 2).mean()), s)
            print(f"  gru H {H} step {s} train {loss.item():.4f} val {mv:.4f} | {time.time()-t0:.0f}s", flush=True)
    print(f"RESULT CONTROL adding T {a.T} gru H {H} BPTT test MSE {best[1]:.4f} val {best[0]:.4f} at step {best[2]} ({s} steps, {a.minutes} min) | {time.time()-t0:.0f}s", flush=True)
