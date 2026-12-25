"""CONTROL (info only): GRU trained with BPTT on the MG17 free-run harness (evo_devo_net/tasks2/freerun.py).
Teacher-forced one-step prediction on the same train segment, truncated BPTT on random windows;
then the SAME closed-loop protocol (_closed_loop, WARM teacher-forced steps, vpt / vpt_inst).
Checkpoint chosen by mean val vpt_inst; test reported once."""
import argparse
import time

import numpy as np
import torch

from evo_devo_net.tasks2 import freerun as fr

p = argparse.ArgumentParser()
p.add_argument("--H", type=int, default=64)
p.add_argument("--steps", type=int, default=20000)
p.add_argument("--win", type=int, default=200)
p.add_argument("--batch", type=int, default=32)
p.add_argument("--lr", type=float, default=3e-3)
p.add_argument("--eval-every", type=int, default=2000)
p.add_argument("--seed", type=int, default=0)
a = p.parse_args()
torch.set_num_threads(1)
torch.manual_seed(a.seed)
y = fr.series()
tr = y[: fr.TRAIN_WASH + fr.TRAIN_LEN + 1].astype(np.float32)
sd = float(np.std(y[fr.TRAIN_WASH + 1: fr.TRAIN_WASH + fr.TRAIN_LEN + 1]))
gru = torch.nn.GRU(1, a.H, batch_first=True)
lin = torch.nn.Linear(a.H, 1)
opt = torch.optim.Adam(list(gru.parameters()) + list(lin.parameters()), a.lr)
g = np.random.default_rng(a.seed)
t0 = time.time()


def make_states_fn(B):
    h = [torch.zeros(1, B, a.H)]

    def step(u):
        with torch.no_grad():
            o, h[0] = gru(torch.tensor(u, dtype=torch.float32).view(B, 1, 1), h[0])
        return o[:, 0].numpy().astype(np.float64)
    return step


def score(split):
    W = lin.weight.detach().numpy().astype(np.float64)
    b = lin.bias.detach().numpy().astype(np.float64)
    vpt, vpti, _ = fr._closed_loop(make_states_fn, y, fr.starts(split), W, b, sd)
    return float(vpt.mean()), float(vpti.mean())


best = (-1, None)
for s in range(a.steps + 1):
    if s % a.eval_every == 0:
        v, vi = score("val")
        print(f"  step {s} val vpt {v:.1f} vpt_inst {vi:.1f} | {time.time() - t0:.0f}s", flush=True)
        if vi > best[0]:
            best = (vi, [q.detach().clone() for q in list(gru.parameters()) + list(lin.parameters())])
    if s == a.steps:
        break
    st = g.integers(fr.TRAIN_WASH, len(tr) - a.win - 1, a.batch)
    x = torch.tensor(np.stack([tr[i:i + a.win] for i in st]))[..., None]
    t = torch.tensor(np.stack([tr[i + 1:i + a.win + 1] for i in st]))
    loss = ((lin(gru(x)[0])[..., 0][:, 50:] - t[:, 50:]) ** 2).mean()
    opt.zero_grad()
    loss.backward()
    opt.step()
with torch.no_grad():
    for q, v in zip(list(gru.parameters()) + list(lin.parameters()), best[1]):
        q.copy_(v)
vt, vit = score("test")
n = sum(q.numel() for q in list(gru.parameters()) + list(lin.parameters()))
print(f"RESULT CONTROL gru H {a.H} steps {a.steps} best val vpt_inst {best[0]:.1f} | test vpt {vt:.1f} vpt_inst {vit:.1f} params {n} | {time.time() - t0:.0f}s")
