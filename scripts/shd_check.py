"""CONTROL gap check for --task shd (tasks2/shd.py data: 100 bins x 10 ms, 700 channels, 20 classes).
Info only; not a framework result. Readout protocol = the dev-net TEST protocol: features
[final state, mean state over time], centered ridge, alpha by val (speaker-held-out val pool, 1169),
fit on the whole fit pool (6987), accuracy on the full test file (2264).
  esn : random leaky tanh net, dense Gaussian recurrent W scaled to spectral radius rho, dense
        Gaussian input weights; 3 (rho, in, leak) configs, best by val.
  gru : GRU H (BPTT, Adam lr, batch 64, grad clip 1, linear head on final h) for a time budget;
        logs val / test acc (trained head) vs training FLOPs (3x fwd per sample-step) at checkpoints;
        best-by-val checkpoint is reported. Also ridge on [final, mean] h of the RANDOM GRU (step 0)
        and of the trained GRU at the end (frozen-GRU ceiling).
Usage: OMP_NUM_THREADS=1 python scripts/shd_check.py --model gru --H 128 --minutes 40
"""
import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from evo_devo_net.tasks2 import seqcls as SQ  # noqa: E402
from evo_devo_net.tasks2 import shd as S  # noqa: E402
from evo_devo_net.tasks2.dyck import _onehot  # noqa: E402
from evo_devo_net.tasks2.reservoir import Flops, _basis  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--task", choices=["shd", "gsc"] + list(SQ.GROUPS), default="shd")
p.add_argument("--n-fit", dest="n_fit", type=int, default=0, help="ridge fit subset of the fit pool (0: all)")
p.add_argument("--grid", default="", help='esn: explicit configs "rho:in:leak,..." (replaces the 3 defaults)')
p.add_argument("--configs", default="all", help="esn: comma list of config indices (0,1,2) or all")
p.add_argument("--subset", default="", help='esn: also the ES-fitness protocol "FIT,VAL,SEEDS" (val acc, mean over readout seeds)')
p.add_argument("--model", choices=["esn", "gru"], required=True)
p.add_argument("--N", type=int, default=1024)
p.add_argument("--H", type=int, default=128)
p.add_argument("--minutes", type=float, default=40.0)
p.add_argument("--steps", type=int, default=0, help="GRU: train exactly this many steps instead of --minutes (machine load has no effect)")
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--batch", type=int, default=64)
p.add_argument("--ckpt", type=int, default=200, help="GRU: steps between checkpoints")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--head", choices=["final", "finalmean"], default="final",
               help="GRU head input: final h, or [final h, mean h] (same features as the ridge arms)")
a = p.parse_args()
t0 = time.time()
if a.task == "shd":
    Xtr, ytr, _, Xte, yte = S.data()
    fi, vi = S.pools()
    T, DIN, NCLS, CFGS, WSC = S.T_BINS, S.DIN, S.NCLS, [(0.9, 1.0, 0.5), (0.95, 1.0, 0.2), (0.99, 0.5, 0.05)], 10.0
elif a.task in SQ.GROUPS:                          # a word group of GSC (tasks2/gsc_groups.py): same settings as gsc
    M = SQ.module(a.task)
    X, y, _, Xte, yte = M.data5()
    f0, v0 = M.pools()
    Xtr, ytr, Xte = np.concatenate([X[f0], X[v0]]), np.concatenate([y[f0], y[v0]]), Xte[np.arange(len(yte))]
    fi, vi = np.arange(len(f0)), len(f0) + np.arange(len(v0))
    T, DIN, NCLS, WSC = M.T_BINS, M.DIN, M.NCLS, np.sqrt(M.DIN)
    CFGS = [(0.9, 1.0, 0.5), (0.95, 1.0, 0.2), (0.99, 0.5, 0.1)]
else:                                              # Google Speech Commands v2, 35 words, log-mel 40 (tasks2/gsc.py)
    from evo_devo_net.tasks2 import gsc as GS
    d = GS.data()
    ntr, nva = len(d["train"][1]), len(d["val"][1])
    Xtr = np.concatenate([d["train"][0], d["val"][0]])   # train | val in one array (index pools)
    ytr = np.concatenate([d["train"][1], d["val"][1]])
    Xte, yte = d["test"]
    fi, vi = np.arange(ntr), ntr + np.arange(nva)
    T, DIN, NCLS, WSC = GS.T_FR, GS.N_MEL, GS.NCLS, np.sqrt(GS.N_MEL)
    CFGS = [(0.9, 1.0, 0.5), (0.95, 1.0, 0.2), (0.99, 0.5, 0.1)]
if a.grid:
    CFGS = [tuple(float(v) for v in c.split(":")) for c in a.grid.split(",")]
if a.n_fit:
    fi = np.sort(np.random.default_rng(1234).choice(fi, a.n_fit, replace=False))


def ridge_eval(feat):
    """feat(X uint8 (B, T, 700)) -> (B, F). Dev-net TEST protocol; returns (acc_val, acc_test, alpha)."""
    Ff, Fv, Ft = feat(Xtr[fi]), feat(Xtr[vi]), feat(Xte)
    e, proj, coef, lam0 = _basis(Ff, Flops())
    Tg = _onehot(ytr[fi], NCLS)
    ym = Tg.mean(0)
    C = coef(Tg - ym)
    Zv, Zt = proj(Fv), proj(Ft)
    best = None
    for al in S.ALPHAS:
        Wc = C / (e + al * lam0)[:, None]
        av = float(((Zv @ Wc + ym).argmax(1) == ytr[vi]).mean())
        if best is None or av > best[0]:
            best = (av, float(((Zt @ Wc + ym).argmax(1) == yte).mean()), al)
    return best


if a.model == "esn":
    r = np.random.default_rng(a.seed)
    N = a.N
    W0 = r.standard_normal((N, N)).astype(np.float32)
    W0 /= np.abs(np.linalg.eigvals(W0)).max()
    win0 = (r.standard_normal((DIN, N)) / WSC).astype(np.float32)   # shd |u|^2 ~ 100 spikes/bin; gsc 40 std bands
    b = r.uniform(-0.2, 0.2, N).astype(np.float32)
    best = None
    for ci, (rho, ins, leak) in enumerate(CFGS):
        if a.configs != "all" and str(ci) not in a.configs.split(","):
            continue
        W, Win = (W0 * rho).T.copy(), win0 * ins

        def feat(X, W=W, Win=Win, leak=leak):
            out = []
            for i in range(0, len(X), 500):
                U = np.asarray(X[i:i + 500], np.float32)
                x = np.zeros((len(U), N), np.float32)
                m = np.zeros_like(x)
                for t in range(T):
                    x = (1 - leak) * x + leak * np.tanh(x @ W + U[:, t] @ Win + b)
                    m += x
                out.append(np.hstack([x, m / T]))
            return np.vstack(out).astype(np.float64)
        av, at, al = ridge_eval(feat)
        if a.subset:                                 # ES fitness protocol (tasks2/shd.evaluate_ds, test=False)
            from evo_devo_net.devnet.game import data_seeds
            nf, nv, ns = (int(v) for v in a.subset.split(","))
            M = SQ.module(a.task)
            sv = [S.evaluate_ds(M, lambda U, f=feat: f(U), data_seeds(1000 + j)[1], False, nf, nv)["acc_val"]
                  for j in range(ns)]
            print(f"  SUBSET {a.subset} esn {a.task} N {N} rho {rho} in {ins} leak {leak} acc_val mean "
                  f"{np.mean(sv):.4f} sd {np.std(sv):.4f} {np.round(sv, 4).tolist()}", flush=True)
        print(f"  esn {a.task} N {N} rho {rho} in {ins} leak {leak} acc_val {av:.4f} acc_test {at:.4f} "
              f"alpha {al:.0e} | {time.time() - t0:.0f}s", flush=True)
        if best is None or av > best[0]:
            best = (av, at, rho, ins, leak)
    fwd = 2 * N * N + 2 * DIN * N + 8 * N
    print(f"RESULT CONTROL {a.task} esn N {N} best-by-val acc_test {best[1]:.4f} acc_val {best[0]:.4f} "
          f"(rho {best[2]} in {best[3]} leak {best[4]}) features [final, mean] fit {len(fi)} "
          f"fwd/step {fwd} (dense input) | {time.time() - t0:.0f}s", flush=True)
else:
    import torch
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    H = a.H
    rnn = torch.nn.GRU(DIN, H, batch_first=True)
    HF = 2 * H if a.head == "finalmean" else H
    head = torch.nn.Linear(HF, NCLS)
    ps = list(rnn.parameters()) + list(head.parameters())
    opt = torch.optim.Adam(ps, lr=a.lr)
    fwd_ss = 2 * 3 * (DIN * H + H * H) + 6 * 3 * H + 5 * H     # GRU fwd flops per sample-step
    train_ss = 3 * fwd_ss                                          # fwd + bwd ~ 3x fwd
    r = np.random.default_rng(a.seed)

    def run(X):
        with torch.no_grad():
            hs = []
            for i in range(0, len(X), 500):
                h, _ = rnn(torch.tensor(np.asarray(X[i:i + 500], np.float32)))
                hs.append(torch.cat([h[:, -1], h.mean(1)], 1).numpy())
            return np.vstack(hs).astype(np.float64)

    def acc(X, y):
        F = run(X)
        with torch.no_grad():
            z = head(torch.tensor(F[:, :HF], dtype=torch.float32)).numpy()
        return float((z.argmax(1) == y).mean())

    av0, at0, al0 = ridge_eval(run)
    print(f"  CONTROL {a.task} random-gru H {H} (step 0) ridge [final, mean] acc_val {av0:.4f} acc_test {at0:.4f} "
          f"alpha {al0:.0e} | {time.time() - t0:.0f}s", flush=True)
    Xv, Xt = Xtr[vi], Xte
    s, flops, best = 0, 0.0, (-1, 0, 0, 0)
    budget = a.minutes * 60
    while True:
        if s % a.ckpt == 0:
            av, at = acc(Xv, ytr[vi]), acc(Xt, yte)
            if av > best[0]:
                best = (av, at, s, flops)
            print(f"  gru {a.task} H {H} step {s} train_flops {flops:.3e} acc_val {av:.4f} acc_test {at:.4f} "
                  f"| {time.time() - t0:.0f}s", flush=True)
        if s >= a.steps if a.steps else time.time() - t0 > budget:
            break
        ii = fi[r.integers(0, len(fi), a.batch)]
        x = torch.tensor(np.asarray(Xtr[np.sort(ii)], np.float32))
        h, _ = rnn(x)
        hf = torch.cat([h[:, -1], h.mean(1)], 1) if a.head == "finalmean" else h[:, -1]
        loss = torch.nn.functional.cross_entropy(head(hf), torch.tensor(ytr[np.sort(ii)]))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(ps, 1.0)
        opt.step()
        s += 1
        flops += train_ss * T * a.batch
    print(f"RESULT CONTROL {a.task} gru H {H} head {a.head} lr {a.lr} steps {s} train_flops {flops:.3e} last acc_test {at:.4f}; "
          f"best-by-val step {best[2]} acc_val {best[0]:.4f} acc_test {best[1]:.4f} flops {best[3]:.3e} "
          f"fwd/step {fwd_ss} | {time.time() - t0:.0f}s", flush=True)
    if a.subset:                                     # ES fitness protocol on the trained GRU's [final, mean] h
        from evo_devo_net.devnet.game import data_seeds
        nf, nv, ns = (int(v) for v in a.subset.split(","))
        M = SQ.module(a.task)
        sv = [S.evaluate_ds(M, run, data_seeds(1000 + j)[1], False, nf, nv)["acc_val"] for j in range(ns)]
        print(f"RESULT SUBSET {a.subset} CONTROL {a.task} frozen-gru H {H} (weights at step {s}) ridge acc_val mean "
              f"{np.mean(sv):.4f} sd {np.std(sv):.4f} {np.round(sv, 4).tolist()}", flush=True)
    av, at, al = ridge_eval(run)
    print(f"RESULT CONTROL {a.task} frozen-gru-ceiling H {H} (weights at step {s}) ridge on [final, mean] h: "
          f"acc_test {at:.4f} acc_val {av:.4f} alpha {al:.0e} | {time.time() - t0:.0f}s", flush=True)
