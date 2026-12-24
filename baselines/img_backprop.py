"""CONTROL (outside the framework): backprop baselines for the image-classification task (pre-check A).
Arms: logreg (784->10), mlp8 (784-8-10 tanh), mlp256 (784-256-10 relu), cnn (conv32 3x3-pool-conv64 3x3-pool-FC128-10).
Adam lr 1e-3, batch 128; 55k train / 5k val split (fixed rng); early stop on val (patience 5 epochs), cap epochs and
--wall seconds. Reports test accuracy of the best-val checkpoint."""
from __future__ import annotations

import argparse
import copy
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from img_data import load  # noqa: E402


def make(arm: str) -> nn.Module:
    if arm == "logreg":
        return nn.Sequential(nn.Flatten(), nn.Linear(784, 10))
    if arm == "mlp8":
        return nn.Sequential(nn.Flatten(), nn.Linear(784, 8), nn.Tanh(), nn.Linear(8, 10))
    if arm == "mlp256":
        return nn.Sequential(nn.Flatten(), nn.Linear(784, 256), nn.ReLU(), nn.Linear(256, 10))
    if arm == "cnn":
        return nn.Sequential(nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                             nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                             nn.Flatten(), nn.Linear(64 * 7 * 7, 128), nn.ReLU(), nn.Linear(128, 10))
    raise ValueError(arm)


def acc(model, x, y):
    model.eval()
    with torch.no_grad():
        return float(sum((model(x[i:i + 2000]).argmax(1) == y[i:i + 2000]).sum() for i in range(0, len(x), 2000))) / len(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dataset", default="fashion")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--wall", type=float, default=600)
    a = ap.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    xtr, ytr, xte, yte = load(a.dataset)
    perm = np.random.default_rng(12345).permutation(len(xtr))
    va, tr = perm[:5000], perm[5000:]
    X = lambda z: torch.from_numpy(z[:, None])  # noqa: E731
    xt, yt = X(xtr[tr]), torch.from_numpy(ytr[tr])
    xv, yv = X(xtr[va]), torch.from_numpy(ytr[va])
    xs, ys = X(xte), torch.from_numpy(yte)
    model = make(a.arm)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    nparam = sum(p.numel() for p in model.parameters())
    print(f"CONTROL img_backprop dataset {a.dataset} arm {a.arm} seed {a.seed} params {nparam}", flush=True)
    g = torch.Generator().manual_seed(a.seed)
    best, best_state, bad, t0 = -1.0, None, 0, time.time()
    for ep in range(a.epochs):
        model.train()
        idx = torch.randperm(len(xt), generator=g)
        for i in range(0, len(idx), 128):
            b = idx[i:i + 128]
            loss = nn.functional.cross_entropy(model(xt[b]), yt[b])
            opt.zero_grad(); loss.backward(); opt.step()
        v = acc(model, xv, yv)
        if v > best:
            best, best_state, bad = v, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
        print(f"epoch {ep} loss {loss.item():.4f} val {v:.4f} best {best:.4f} t {time.time()-t0:.0f}s", flush=True)
        if bad >= a.patience or time.time() - t0 > a.wall:
            break
    model.load_state_dict(best_state)
    print(f"EVAL test_acc {acc(model, xs, ys):.4f} best_val {best:.4f} epochs {ep + 1} wall {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
