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
p.add_argument("--every", type=int, default=1, help="see and predict only every k-th site (as l96_partial_check.py)")
p.add_argument("--conv", action="store_true", help="shared local conv over sites and the last 12 steps instead of the GRU")
a = p.parse_args()
torch.set_num_threads(1)
fh = open(a.log, "a")
say = lambda s: (print(s, flush=True), fh.write(s + "\n"), fh.flush())  # noqa: E731
y, val, test = (torch.tensor(v, dtype=torch.float32) for v in H.data(a.task))
y, val, test = y[:, ::a.every], val[..., ::a.every], test[..., ::a.every]
D, B, L = y.shape[1], 32, 50


class Net(torch.nn.Module):
    def __init__(self, n):
        super().__init__()
        self.g, self.o = torch.nn.GRU(D, n, batch_first=True), torch.nn.Linear(n, D)

    def forward(self, u, h=None):
        x, h = self.g(u, h)
        return u + self.o(x), h


class Conv(torch.nn.Module):
    """h = the last K - 1 inputs; the change at a site = 3-layer net of the last K steps of sites within +/-2, then +/-1."""
    K = 12

    def __init__(self, n):
        super().__init__()
        self.a, self.b = torch.nn.Conv2d(1, n, (self.K, 5)), torch.nn.Conv2d(n, n, (1, 3))
        self.c = torch.nn.Conv2d(n, 1, 1)

    def forward(self, u, h=None):
        z = torch.cat([u.new_zeros(len(u), self.K - 1, D) if h is None else h, u], 1)
        pad = lambda x, q: torch.cat([x[..., -q:], x, x[..., :q]], -1)  # noqa: E731
        x = torch.tanh(self.a(pad(z[:, None], 2)))
        x = torch.nn.functional.silu(self.b(pad(x, 1)))
        return u + self.c(x)[:, 0], z[:, 1 - self.K:]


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
if a.conv:
    sets = [(32, 3e-3, 0.0), (64, 3e-3, 0.0), (64, 3e-3, 0.01), (128, 2e-3, 0.003)]
best, res = (-1,), []
for q, (n, lr, nz) in enumerate(sets):
    torch.manual_seed(q)
    m, t0, step, T = (Conv if a.conv else Net)(n), time.time(), 0, a.minutes * 60 / len(sets)
    opt = torch.optim.Adam(m.parameters(), lr)
    r, top, fl = np.random.default_rng(q), (-1,), 2 * 3 * n * (n + D) + 2 * n * D
    fl = 2 * D * n * (12 * 5 + 3 * n + 1) if a.conv else fl
    while time.time() - t0 < T:
        for gr in opt.param_groups:                          # cosine decay over the time budget
            gr["lr"] = lr * (0.02 + 0.98 * 0.5 * (1 + np.cos(np.pi * min((time.time() - t0) / T, 1))))
        s = r.integers(0, len(y) - L - 1, B)
        u = torch.stack([y[i:i + L] for i in s])
        w = torch.stack([y[i + 1:i + L + 1] for i in s])
        out, _ = m(u + nz * torch.randn_like(u))
        loss = ((out - w)[:, 12 if a.conv else 5:] ** 2).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        step += 1
        if step % 250 == 0:
            s = vpt(m, val)
            if s > top[0]:
                top = (s, step, copy.deepcopy(m), step * B * L * 3 * fl)
    say(f"{a.task} every {a.every} {"conv" if a.conv else "gru"} hidden {n} lr {lr} noise {nz}: val vpt {top[0]:.3f} time units at step {top[1]} of {step}, loss {loss.item():.2e}, ops {top[3]:.2e}")
    if top[0] > best[0]:
        best = top + (n,)
say(f"DONE {"conv" if a.conv else "GRU"} {a.task} every {a.every}: hidden {best[4]} val {best[0]:.3f} TEST {vpt(best[2], test):.3f} time units (x 1.68 = Lyapunov times at F 8) ops {best[3]:.2e}")
