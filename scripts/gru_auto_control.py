"""CONTROL: GRU-128 BPTT on Autoencode-L (same streams as FW-CAP, popgym_tasks.auto_stream),
one episode per sequence, Adam 1e-3, batch 32; masked accuracy on 256 held-out episodes.
  PYTHONPATH=. python scripts/gru_auto_control.py --L 4 --steps 3000 --log runs/fwcap/CONTROL_gru_L4.log"""
import argparse
import time

import numpy as np
import torch
import torch.nn as nn

from evo_devo_net.tasks2 import popgym_tasks as P


def batch(L, B, seed):
    U, Y, M, E, _ = P.auto_stream(L, B, seed)
    T = 2 * L + 1 if L != 52 else 104
    return (torch.tensor(U.reshape(B, T, -1), dtype=torch.float32),
            torch.tensor(Y.reshape(B, T)), torch.tensor(M.reshape(B, T), dtype=torch.float32))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--L", type=int, default=4)
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--log", default="")
    a = p.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    fh = open(a.log, "a") if a.log else None
    net, head = nn.GRU(6, 128, batch_first=True), nn.Linear(128, 4)
    opt = torch.optim.Adam(list(net.parameters()) + list(head.parameters()), 1e-3)
    Ut, Yt, Mt = batch(a.L, 256, 999_999)
    t0 = time.time()
    for it in range(1, a.steps + 1):
        U, Y, M = batch(a.L, 32, a.seed * 10 ** 6 + it)
        lg = head(net(U)[0])
        l = nn.functional.cross_entropy(lg.reshape(-1, 4), Y.reshape(-1), reduction="none")
        loss = (l * M.reshape(-1)).sum() / M.sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if it % 500 == 0:
            with torch.no_grad():
                pr = head(net(Ut)[0]).argmax(-1)
            acc = float(((pr == Yt).float() * Mt).sum() / Mt.sum())
            s = f"CONTROL GRU128 L {a.L} step {it} acc_test {acc:.4f} reward {2 * acc - 1:+.4f} | {time.time() - t0:.0f}s"
            print(s, flush=True)
            if fh:
                fh.write(s + "\n")
                fh.flush()


if __name__ == "__main__":
    main()
