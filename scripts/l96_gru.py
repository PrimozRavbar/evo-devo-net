"""CONTROL (backprop bar): GRU by BPTT on the chaotic tasks, same data, windows and score as tasks2/chaos.py (long protocol).
One-step prediction of the change to the next step, truncated BPTT over 50 steps, Adam, 20000 fit steps, small input noise by setting.
Settings (hidden, lr, noise) and the epoch are chosen by validation vpt; TEST once for the chosen one. Ops = 3 x forward per trained step.
Usage: OMP_NUM_THREADS=1 python scripts/l96_gru.py --task l96_40_8 --log runs/l96/GRU_l96_40_8.log --minutes 12"""
import argparse
import copy
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np  # noqa: E402
import torch  # noqa: E402

from evo_devo_net.tasks2 import chaos as H  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--task", required=True)
p.add_argument("--log", required=True)
p.add_argument("--minutes", type=float, default=12)
a = p.parse_args()
torch.set_num_threads(1)
fh = open(a.log, "a")
say = lambda s: (print(s, flush=True), fh.write(s + "\n"), fh.flush())  # noqa: E731
y, val, test = (torch.tensor(v, dtype=torch.float32) for v in H.data(a.task))
D, B, L = y.shape[1], 32, 50


class Net(torch.nn.Module):
    def __init__(self, n):
        super().__init__()
        self.g, self.o = torch.nn.GRU(D, n, batch_first=True), torch.nn.Linear(n, D)

    def forward(self, u, h=None):
        x, h = self.g(u, h)
        return u + self.o(x), h


@torch.no_grad()
def vpt(m, z):
    out, h = m(z[:, :H.WARM])
    u, v = out[:, -1:], np.full(len(z), H.HOR)
    for k in range(H.HOR):
        bad = (((u[:, 0] - z[:, H.WARM + k]) ** 2).mean(1).sqrt() > H.THR).numpy() & (v == H.HOR)
        v[bad] = k
        if (v < H.HOR).all() or k == H.HOR - 1:
            break
        u, h = m(u, h)
    return float(v.mean() * H.DT)


sets = [(128, 3e-3, 0.0), (256, 1e-3, 0.0), (256, 3e-3, 0.01), (512, 1e-3, 0.01)]
best, res = (-1,), []
for q, (n, lr, nz) in enumerate(sets):
    torch.manual_seed(q)
    m, t0, step, T = Net(n), time.time(), 0, a.minutes * 60 / len(sets)
    opt = torch.optim.Adam(m.parameters(), lr)
    r, top, fl = np.random.default_rng(q), (-1,), 2 * 3 * n * (n + D) + 2 * n * D
    while time.time() - t0 < T:
        for gr in opt.param_groups:                          # cosine decay over the time budget
            gr["lr"] = lr * (0.02 + 0.98 * 0.5 * (1 + np.cos(np.pi * min((time.time() - t0) / T, 1))))
        s = r.integers(0, len(y) - L - 1, B)
        u = torch.stack([y[i:i + L] for i in s])
        w = torch.stack([y[i + 1:i + L + 1] for i in s])
        out, _ = m(u + nz * torch.randn_like(u))
        loss = ((out - w)[:, 5:] ** 2).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        step += 1
        if step % 250 == 0:
            s = vpt(m, val)
            if s > top[0]:
                top = (s, step, copy.deepcopy(m), step * B * L * 3 * fl)
    say(f"{a.task} hidden {n} lr {lr} noise {nz}: val vpt {top[0]:.3f} time units at step {top[1]} of {step}, loss {loss.item():.2e}, ops {top[3]:.2e}")
    if top[0] > best[0]:
        best = top + (n,)
say(f"DONE GRU {a.task}: hidden {best[4]} val {best[0]:.3f} TEST {vpt(best[2], test):.3f} time units (x 1.68 = Lyapunov times at F 8) ops {best[3]:.2e}")
