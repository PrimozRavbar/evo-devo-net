"""First look, no ES: nets GROWN by an existing genome (evolved on speech + running, never on this task) on Lorenz-96, full state.
I/O layout (game rule): input cell (y, x < in_cols) reads the 5 consecutive sites around y * 40 / H, so nearby rows see nearby sites.
Task, windows, ridge, score: scripts/l96_check.py. Per net, same cells, weights, inputs and connection counts:
  grown | CONTROL anywhere: partners redrawn from all cells | CONTROL near: partners redrawn from cells within 8 squares
Usage: OMP_NUM_THREADS=1 python scripts/l96_grown.py --theta X.npy --log runs/l96/GROWN.log"""
import argparse
import dataclasses
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402

import l96_task as L  # noqa: E402
import tryandkeep_speech as S  # noqa: E402
from evo_devo_net.devnet import game as G  # noqa: E402
from evo_devo_net.devnet import trykeep as TK  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--theta", required=True)
p.add_argument("--log", required=True)
p.add_argument("--sizes", default="64:8000,128:16000")
p.add_argument("--seeds", default="1,2")
a = p.parse_args()
fh = open(a.log, "a")
say = lambda s: (print(s, flush=True), fh.write(s + "\n"), fh.flush())  # noqa: E731
TK.SPEECH = tuple(TK.SPEECH) + ("l96",)
base_din, base_idx = G.input_dim_for, G.Net.retino_idx
G.input_dim_for = lambda c: L.D if c.task == "l96" else base_din(c)
G.Net.retino_idx = lambda n, y, x: ((int(y) * L.D // n.cfg.H + np.arange(-2, 3)) % L.D) if n.cfg.task == "l96" else base_idx(n, y, x)
T0, th = time.time(), np.load(a.theta)
y, val, test = L.data()
dev = L.traj(16001, 11)
dev = (dev - dev.mean()) / dev.std()


def redraw(net, src0, r, how):
    A = np.flatnonzero(net.alive)
    for i in A:
        f = np.flatnonzero(src0[i] < net.cap)
        C = A if how == "anywhere" else A[(np.abs(net.pos[A] - net.pos[i]).max(1) <= 8)]
        C = C[C != i]
        net.src[i, f] = r.choice(C, len(f), replace=len(C) < len(f)) if len(C) else src0[i, f]


for size in a.sizes.split(","):
    H, T = map(int, size.split(":"))
    for sd in map(int, a.seeds.split(",")):
        c = dataclasses.replace(S.CFG, task="l96", look=1, offer_range=1, H=H, W=H, T_d=T)
        sp, net = G.spec_for(c), G.Net(c, 96_000 + sd)
        net.develop(sp.map_theta(th), sp, dev[:T] * 0.5, starts=np.arange(T) % 100 == 0)
        net.frozen_flag = True
        A = np.flatnonzero(net.alive)
        rr, cc = np.nonzero(net.src[A] < net.cap)
        dist = np.abs(net.pos[A[rr]] - net.pos[net.src[A[rr], cc]]).max(1) if len(rr) else np.zeros(1)
        say(f"== {H}x{H} T_d {T} seed {sd}: N {net.N} E {net.edges()} input cells {int(net.inp(A).sum())} P {th.size} N/P {net.N / th.size:.1f} "
            f"learn/fwd_dev {(net.cnt['obs'] + net.cnt['pol']) / net.cnt['fwd']:.2f} | link length median {np.median(dist):.0f} | {time.time() - T0:.0f}s")
        src0 = net.src.copy()
        for arm in ("grown", "anywhere", "near"):
            if arm != "grown":
                redraw(net, src0, np.random.default_rng(sd), arm)
            mk, _ = net.frozen_batch()
            v, t, al = L.score(lambda B: (lambda st: lambda u: st(u * 0.5))(mk(B)), net.N, y, val, test)
            say(f"  {'grown' if arm == 'grown' else 'CONTROL ' + arm}: val {v:.2f} TEST {t:.2f} Lyapunov times (alpha {al:g}) | {time.time() - T0:.0f}s")
say("DONE l96_grown")
