"""CONTROL: how good is a RANDOM net with the grown net's connection counts? (no learning; no verdict of any ES run uses it)
The dense random net (scripts/shd_check.py --model esn) has the grown net's N but 35-116x its ops per step. Here the net of a
finished run is regrown (as deploy_genome.py: same development) and everything but the counts is replaced: every HN keeps its
number of recurrent sources and of input channels; sources and channels are drawn uniformly, weights are Gaussian (recurrent
matrix scaled to spectral radius rho; input std ins / sqrt(channels held)), bias U(-0.2, 0.2), one leak. The 3 (rho, ins, leak)
settings and the choice among them by validation accuracy are those of the dense random net. Same readout, features, splits.
Usage: OMP_NUM_THREADS=1 python scripts/sparse_random_control.py --log runs/trykeep/ES_gsc_long_s2.log --draws 5
       --out runs/trykeep/CONTROL_sparse_gsc_long_s2_n256.log [--H 32 --W 32 --in-cols 16 --T-d 16000] [--val-only]"""
import argparse
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import deploy_genome as D  # noqa: E402
from evo_devo_net.devnet import game as G  # noqa: E402
from evo_devo_net.devnet import trykeep as TK  # noqa: E402
from evo_devo_net.tasks2 import gsc as M  # noqa: E402
from evo_devo_net.tasks2 import shd as SH  # noqa: E402

CFGS = [(0.9, 1.0, 0.5), (0.95, 1.0, 0.2), (0.99, 0.5, 0.1)]      # scripts/shd_check.py, gsc


def grow(log, **over):
    """The net deploy_genome.py scores (net seed 0, test development stream)."""
    import dataclasses
    keep, box = G.episode_seqcls, {}

    def fake(th, spec, cfg, seed, test=False):
        c = dataclasses.replace(cfg, task="gsc")
        net = G.Net(c, seed)
        net.develop(th, spec, M.dev_stream(c.T_d, G.SHD_DEV_TEST_SEED), starts=TK.clip_starts(net, M))
        box["net"] = net
        return {}
    G.episode_seqcls = fake
    try:
        D.deploy(log, **over)
    finally:
        G.episode_seqcls = keep
    return box["net"]


def randomise(net, cfg, draw, own_mask=False):
    """In place: same counts per HN, everything else random. The draw is shared by the 3 settings.
    own_mask: an HN's input channels are drawn from those its cell may hold (the game's I/O layout), not from all."""
    rho, ins, leak = cfg
    r = np.random.default_rng([4242, draw])
    A = np.flatnonzero(net.alive)
    k_in = (net.wu != 0).sum(1)
    W = np.zeros((net.cap, net.cap))
    for i in A:
        s = np.flatnonzero(net.src[i] < net.cap)
        net.src[i, s] = r.choice(A[A != i], len(s), replace=False)
        net.w[i, s] = r.standard_normal(len(s))
        W[i, net.src[i, s]] = net.w[i, s]
        net.wu[i] = 0.0
        if k_in[i]:
            net.wu[i, r.choice(net._in_mask(i) if own_mask else net.wu.shape[1], k_in[i], replace=False)] = r.standard_normal(k_in[i]) * ins / np.sqrt(k_in[i])
    rad = np.abs(np.linalg.eigvals(W[np.ix_(A, A)])).max()
    net.w[A] *= rho / rad if rad > 1e-6 else 1.0          # no loop in the net: nothing to scale
    net.b[A] = r.uniform(-0.2, 0.2, len(A))
    net.a[A] = leak
    return net


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--log", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--draws", type=int, default=5)
    for f in ("--H", "--W", "--in-cols", "--T-d"):
        p.add_argument(f, type=int, default=None)
    p.add_argument("--val-only", action="store_true", help="smoke: small validation subset, TEST not read")
    a = p.parse_args()
    import copy
    f = open(a.out, "a")

    def say(s):
        print(s, flush=True)
        f.write(s + "\n")
        f.flush()
    base = grow(a.log, H=a.H, W=a.W, in_cols=a.in_cols, T_d=a.T_d)
    say(f"CONTROL sparse random net, counts of {a.log}: N {base.N} E {base.edges()} E_in {int((base.wu != 0).sum())}")
    best = []
    for q in range(a.draws):
        rows = []
        for c in CFGS:
            net = randomise(copy.deepcopy(base), c, q)
            assert (net.N, net.edges(), (net.wu != 0).sum()) == (base.N, base.edges(), (base.wu != 0).sum())
            net.frozen_flag = True
            fn, fl = G.shd_query(net)
            e = SH.evaluate_ds(M, fn, M.GSC_SEED, not a.val_only, n_fit=2000 if a.val_only else None,
                               n_val=1000 if a.val_only else None)
            rows.append((e["acc_val"], e.get("acc_test", float("nan"))))
            say(f"  draw {q} rho {c[0]} in {c[1]} leak {c[2]} acc_val {rows[-1][0]:.4f} acc_test {rows[-1][1]:.4f} fwd_step {fl:.0f}")
        best.append(max(rows, key=lambda r: r[0])[1])            # validation only
    say(f"RESULT CONTROL sparse random net N {base.N} E {base.edges()}: best-by-val acc_test mean {np.mean(best):.4f} "
        f"max {max(best):.4f} each {' '.join(f'{x:.4f}' for x in best)}")


if __name__ == "__main__":
    main()
