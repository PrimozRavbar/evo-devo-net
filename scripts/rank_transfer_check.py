"""CONTROL / pre-check (info only, never gates): does ranking random-net settings at small N
predict their ranking at large N on POPGym Autoencode? Same episodes, splits and ridge readout as
the devnet harness. 12 settings drawn from the esn_pop_control grid, each scored at --Ns.
  OMP_NUM_THREADS=1 python scripts/rank_transfer_check.py --Ns 256 2000"""
import argparse
import sys
import time

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, "scripts")
from esn_pop_control import BIAS, INS, LEAK, RHO, make_esn  # noqa: E402

from evo_devo_net.tasks2 import popgym_tasks as P  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--Ns", type=int, nargs="+", default=[256, 2000])
p.add_argument("--n", type=int, default=12)
p.add_argument("--seed", type=int, default=0)
a = p.parse_args()
g = np.random.default_rng(a.seed)
sets = [(RHO[g.integers(len(RHO))], INS[g.integers(len(INS))], LEAK[g.integers(len(LEAK))],
         BIAS[g.integers(len(BIAS))]) for _ in range(a.n)]
d = P.input_dim("popauto")
U, Y, M, E, scale = P.episode_stream("popauto", P.N_FIT + P.N_VAL + P.N_TEST, P.POP_SEED)
t0 = time.time()
acc = {N: [] for N in a.Ns}
for i, (rho, ins, lk, bs) in enumerate(sets):
    row = []
    for N in a.Ns:
        f, _ = make_esn(N, d, 10.0, rho, ins, lk, bs, a.seed)
        r = P.ridge_acc(f(U), Y, M, E, scale=scale)
        acc[N].append(r["acc_val"])
        row.append(f"N{N} val {r['acc_val']:.4f} test {r['acc_test']:.4f}")
    print(f"set {i} rho {rho} in {ins} leak {lk} bias {bs} | " + " | ".join(row)
          + f" | {time.time() - t0:.0f}s", flush=True)
for N in a.Ns[1:]:
    rs = spearmanr(acc[a.Ns[0]], acc[N])[0]
    print(f"RESULT spearman(acc_val N{a.Ns[0]}, acc_val N{N}) = {rs:.3f} over {a.n} settings")
