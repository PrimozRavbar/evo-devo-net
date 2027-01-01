"""CONTROL: GRU at the same training steps as the grown nets (clip tasks, validation clips; best size and rate per task are chosen on the same validation clips, which favours the GRU)."""
import sys

import numpy as np
import torch

from evo_devo_net.answer.train import GRU, budget_curve, gru_ops
from evo_devo_net.tasks2 import standard

torch.set_num_threads(1)
P = [0, 5, 15, 50, 150, 500]
for t in sys.argv[1].split(","):
    d = standard.load(t)
    i = np.random.default_rng(0).permutation(len(d["yv"]))[:300]
    R = {}
    for H in (16, 64, 128):
        for lr in (0.003, 0.01):
            q = []
            for s in range(3):
                torch.manual_seed(s)
                q.append(budget_curve(GRU(d["X"].shape[2], d["C"], H), d, lr, s, 0, 1 / 96, [x + 1e-6 for x in P], [(d["Xv"][i], d["yv"][i])])[0][:, 0])
            R[H, lr] = np.mean(q, 0)
    b = max(R, key=lambda k: R[k][:4].mean())
    print(f"CONTROL GRU {t}: mean of steps 0-50 {R[b][:4].mean():.2f} (size {b[0]} rate {b[1]}) | best at 50 {max(r[3] for r in R.values()):.2f} at 150 {max(r[4] for r in R.values()):.2f} at 500 {max(r[5] for r in R.values()):.2f} | forward ops per clip, size 64: {gru_ops(d['X'].shape[2], 64, d['C'], d['X'].shape[1]):.2e}", flush=True)
