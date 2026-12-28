"""Does the ES score (ridge readout on 600 clips) rank genomes as a readout on many clips does? (validation only, no learning)
Genomes: start + the 4 parents in each checkpoint. Each is grown with the same fresh net seeds and scored on validation clips
with the readout fitted on each --fits size. CONTROL per parents[0]: sparse random nets with its counts
(sparse_random_control.randomise), all 3 settings printed. TEST is never read.
Usage: OMP_NUM_THREADS=1 python scripts/fit_size_check.py --ckpts a_ckpt.npz,b_ckpt.npz --out runs/trykeep/FIT_gsc.log"""
import argparse
import copy
import json
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sparse_random_control as C  # noqa: E402
import tryandkeep_score as Q  # noqa: E402
from evo_devo_net.devnet import game as G  # noqa: E402

STREAM = 61000                                    # net seeds used nowhere else


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpts", required=True)
    p.add_argument("--start", default="runs/trykeep/gsc_best_theta.npy")
    p.add_argument("--fits", default="600,8000")
    p.add_argument("--n-val", type=int, default=3000)
    p.add_argument("--nets", type=int, default=3)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    fits, f = [int(x) for x in a.fits.split(",")], open(a.out, "a")

    def say(s):
        print(s, flush=True)
        f.write(s + "\n")
        f.flush()
    gen = [("start", np.load(a.start), True)]
    for c in a.ckpts.split(","):
        z = np.load(c)
        n = os.path.basename(c).replace("_ckpt.npz", "")
        gen += [(f"{n}_p{i}", th, i == 0) for i, th in enumerate(z["parents"])]
    say(f"fit_size_check fits {fits} n_val {a.n_val} nets {a.nets} genomes {len(gen)} | validation only")

    def ev(net, seed):
        net.frozen_flag = True
        q, _ = G.shd_query(net)
        return [C.SH.evaluate_ds(C.M, q, G.data_seeds(seed)[1], False, n_fit=k, n_val=a.n_val)["acc_val"] for k in fits]
    tab, rnd = {}, {}
    for n, th, ctl in gen:
        for k in range(a.nets):
            s = STREAM + k
            net = Q.grow(np.asarray(th, np.float64), s)
            r = ev(copy.deepcopy(net), s)
            tab.setdefault(n, []).append(r)
            say("DATA " + json.dumps(dict(genome=n, net=k, N=net.N, E=net.edges(), acc=r)))
            if ctl:
                rr = [ev(C.randomise(copy.deepcopy(net), c, 100 + k), s) for c in C.CFGS]
                rnd.setdefault(n, []).append(rr)
                say("DATA " + json.dumps(dict(CONTROL_sparse=n, net=k, acc=rr)))
    from scipy.stats import spearmanr
    names = [n for n, _, _ in gen]
    m = np.array([np.mean(tab[n], 0) for n in names])
    for n, v in zip(names, m):
        c = "" if n not in rnd else " | CONTROL sparse, best of 3 per fit: " + " ".join(
            f"{x:.4f}" for x in np.mean(rnd[n], 0).max(0))
        say(f"  {n}: grown " + " ".join(f"{x:.4f}" for x in v) + c)
    say(f"RESULT rank correlation fit {fits[0]} vs {fits[-1]}: all genomes {spearmanr(m[:, 0], m[:, -1])[0]:+.3f} | without start "
        f"{spearmanr(m[1:, 0], m[1:, -1])[0]:+.3f} (n {len(m)})")


if __name__ == "__main__":
    main()
