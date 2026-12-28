"""Regime A on SHD: short BPTT of the GROWN net (after development; allowed by CLAUDE.md "Direction").
Development and genome are untouched; the trained copy is a new net. Trains only synapses that development made
(recurrent w, input w), biases and the linear readout; topology, tags, leaks, rates and neuron function stay fixed.
Readout starts from the ridge solution (fit pool), so epoch 0 = the dev-only headline protocol with alpha by val.
Arms: grown | newborn (CONTROL: undeveloped cells, random sources, same N / fan-in / neuron; shuffle_control.arm).
Loss: cross-entropy on GAIN * readout; Adam; batch 64; fit pool only; epoch chosen by val; test at every epoch is
logged but never used to choose. Cost: training FLOPs = 3 x forward (forward + backward) of the sparse net + readout,
plus the ridge init, counted per epoch.
Usage: python scripts/refine_shd.py --arm grown --epochs 6 --lr 1e-3 --seed 0"""
import argparse
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import shuffle_control as SC  # noqa: E402
from evo_devo_net.devnet import game as G  # noqa: E402
from evo_devo_net.tasks2 import shd as SH  # noqa: E402

GAIN = 10.0
ACT = {"tanh": torch.tanh, "sigmoid": torch.sigmoid, "relu": torch.relu}


class NM(torch.nn.Module):
    def __init__(self, p, net):
        super().__init__()
        t = lambda x: torch.tensor(np.asarray(x), dtype=torch.float32)  # noqa: E731
        self.k, self.n = net.cfg.nm_k, len(p["a"])
        n, k = self.n, self.k
        r, c = np.nonzero(p["S"] >= 0)
        self.r, self.c = torch.tensor(r), torch.tensor(p["S"][r, c])
        tag = p["tag"][r, c] & (k > 1)
        self.i0, self.i1 = torch.tensor(np.flatnonzero(~tag)), torch.tensor(np.flatnonzero(tag))
        self.w = torch.nn.Parameter(t(p["w"][r, c]))
        self.ri, self.ci = map(torch.tensor, np.nonzero(p["wu"]))
        self.wu = torch.nn.Parameter(t(p["wu"][p["wu"] != 0]))
        self.b = torch.nn.Parameter(t(p["b"]))
        self.P = {q: t(v) for q, v in net.nmp.items()}
        ac = np.empty((n, k))
        ac[:, 0] = p["a"]
        ac[:, 1:] = np.clip(net.nmp["lam"][1:] * p["rr"][:, None], 0, 1)
        self.ac, self.act, self.din = t(ac), ACT[net.cfg.nm_act], net.din
        self.out = torch.nn.Linear(2 * n * k, SH.NCLS)

    def feats(self, U):
        n, k, P = self.n, self.k, self.P
        B, T = U.shape[:2]
        M0 = torch.zeros(n, n).index_put((self.r[self.i0], self.c[self.i0]), self.w[self.i0], accumulate=True)
        M1 = torch.zeros(n, n).index_put((self.r[self.i1], self.c[self.i1]), self.w[self.i1], accumulate=True)
        du = U @ torch.zeros(n, self.din).index_put((self.ri, self.ci), self.wu).T
        X, tot = torch.zeros(B, n, k), 0.0
        for t in range(T):
            msg = X @ P["gv"]
            i0, i1 = msg @ M0.T + du[:, t] + self.b, msg @ M1.T
            In = [i0] + [torch.zeros_like(i0)] * (k - 1)
            In[k - 1] = In[k - 1] + i1
            In = torch.stack(In, 2)
            Z = In @ P["Ain"] + X @ P["Arec"] + (X @ P["U1"]) * (In @ P["U2"]) + P["cb"]
            X = (1 - self.ac) * X + self.ac * self.act(Z)
            tot = tot + X
        return torch.cat([X.reshape(B, -1), (tot / T).reshape(B, -1)], 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default="runs/seqcls/SQGG_screen_s0.log")
    ap.add_argument("--arm", default="grown", choices=("grown", "newborn"))
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-fit", type=int, default=0)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    net = SC.grow(a.log)
    p = SC.params(net)
    if a.arm == "newborn":
        p = SC.arm(p, net, "newborn", a.seed + 1)
    m = NM(p, net)
    Xtr, ytr, _, Xte, yte = SH.data()
    fp, vp = SH.pools()
    if a.check:
        U = SH.seqs(Xtr[:4])
        d = np.abs(m.feats(torch.tensor(U, dtype=torch.float32)).detach().numpy() - SC.query(p, net)(U)).max()
        print(f"check max|torch - numpy| {d:.2e}")
        t = time.time()
        m.feats(torch.tensor(SH.seqs(Xtr[:64]), dtype=torch.float32)).sum().backward()
        print(f"one train step {time.time() - t:.2f}s")
        return
    rng = np.random.default_rng(a.seed)
    fi = np.sort(rng.choice(fp, a.n_fit, replace=False)) if a.n_fit else fp
    yt = torch.tensor(np.asarray(ytr, np.int64))

    def feats(X, idx):
        with torch.no_grad():
            return torch.cat([m.feats(torch.tensor(SH.seqs(X[idx[i:i + 250]]), dtype=torch.float32))
                              for i in range(0, len(idx), 250)])
    net.frozen_flag = True
    fwd = G.shd_query(net)[1] + 2 * m.n * m.k                          # net step + mean accumulation
    ro = 2 * m.out.weight.numel()
    t0 = time.time()
    F, Fv, Ft = feats(Xtr, fi).double(), feats(Xtr, vp).double(), feats(Xte, np.arange(len(yte))).double()
    mu, Y = F.mean(0), torch.nn.functional.one_hot(yt[fi], SH.NCLS).double()
    ev, V = torch.linalg.eigh((F - mu).T @ (F - mu))
    R = V.T @ ((F - mu).T @ (Y - Y.mean(0)))
    flops = fwd * SH.T_BINS * len(fi) + 2 * len(fi) * F.shape[1] ** 2 + 10 * F.shape[1] ** 3
    acc = lambda Q, y: float((Q.argmax(1).numpy() == np.asarray(y)).mean())  # noqa: E731
    best = (-1, None)
    for al in 10.0 ** np.arange(-9, 1.0):
        W = V @ (R / (ev.clamp(min=0) + al * ev[-1])[:, None])
        v = acc((Fv - mu) @ W, ytr[vp])
        if v > best[0]:
            best = (v, W, al)
    W = best[1]
    with torch.no_grad():
        m.out.weight.copy_((GAIN * W.T).float())
        m.out.bias.copy_((GAIN * (Y.mean(0) - mu @ W)).float())
    kind = "CONTROL " if a.arm != "grown" else ""
    head = f"{kind}refine shd arm {a.arm} seed {a.seed} lr {a.lr:g}"
    print(f"{head} | N {m.n} synapses {len(m.w)} + {len(m.wu)} in | trained params {sum(q.numel() for q in m.parameters())}"
          f" | epoch 0 (no backprop, ridge alpha {best[2]:.0e}) acc_val {best[0]:.4f} acc_test {acc((Ft - mu) @ W, yte):.4f}"
          f" flops {flops:.3g} | {time.time() - t0:.0f}s", flush=True)
    hist = [(best[0], acc((Ft - mu) @ W, yte), 0, flops)]
    opt = torch.optim.Adam(m.parameters(), lr=a.lr)
    for ep in range(1, a.epochs + 1):
        o, ls = rng.permutation(fi), []
        for i in range(0, len(o) - 63, 64):
            j = np.sort(o[i:i + 64])
            loss = torch.nn.functional.cross_entropy(m.out(m.feats(torch.tensor(SH.seqs(Xtr[j]), dtype=torch.float32))), yt[j])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            ls.append(loss.item())
            flops += 3 * 64 * (fwd * SH.T_BINS + ro)
        with torch.no_grad():
            v, te = acc(m.out(feats(Xtr, vp)), ytr[vp]), acc(m.out(feats(Xte, np.arange(len(yte)))), yte)
        hist.append((v, te, ep, flops))
        print(f"  epoch {ep} loss {np.mean(ls):.3f} acc_val {v:.4f} acc_test {te:.4f} train flops {flops:.3g} | "
              f"{time.time() - t0:.0f}s", flush=True)
    b = max(hist, key=lambda h: h[0])
    print(f"RESULT {head} best-by-val epoch {b[2]} acc_val {b[0]:.4f} acc_test {b[1]:.4f} train flops {b[3]:.3g} | "
          f"before backprop acc_test {hist[0][1]:.4f}", flush=True)


if __name__ == "__main__":
    main()
