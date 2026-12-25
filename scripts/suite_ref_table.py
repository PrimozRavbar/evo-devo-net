"""CONTROL (info / reference only): random dense-input ESN losses for the suite fitness table
(evo_devo_net/tasks2/suite_ref.py L_RAND). For each task key and N in REF_N: sparse random leaky tanh
ESN (fan-in 10, weights N(0,1)/sqrt(10)*rho), dense input U[-in, in] on every channel of the task,
bias U[-0.2, 0.2], x = 0 at each episode start, state after the last step; the task's own readout and
fixed TEST data (evaluate_icl / evaluate_dyck / evaluate_parity, test=True); best of a 12-point grid
rho {0.9, 1.1} x in {0.3, 0.5, 1.5} x leak {0.3, 1.0} by val loss; prints its test loss.
Example: python scripts/suite_ref_table.py --keys "parity n5 tau10 T30" "dyck k4 m16 T100"
Keys: "iclreg d<d> k<k>", "dyck k<k> m<m> T<T>", "parity n<n> tau<tau> T<T>"."""
import argparse
import itertools
import os
import re
import sys
import time

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from evo_devo_net.tasks2 import dyck as D  # noqa: E402
from evo_devo_net.tasks2 import icl as I  # noqa: E402
from evo_devo_net.tasks2 import parity as Q  # noqa: E402
from evo_devo_net.tasks2.suite_ref import REF_N  # noqa: E402


def evaluator(key):
    """-> (din, eval(query_fn) -> (val loss, test loss))."""
    v = [int(x) for x in re.findall(r"\d+", key)]
    if key.startswith("iclreg"):
        d, k = v
        return d + 2, lambda q: (lambda r: (r["nmse_val"], r["nmse_test"]))(
            I.evaluate_icl(q, test=True, d=d, k=k))
    if key.startswith("dyck"):
        k, m, T = v
        return 2 * k, lambda q: (lambda r: (1 - r["acc_val"], 1 - r["acc_test"]))(
            D.evaluate_dyck(q, test=True, k=k, m=m, T=T))
    n, tau, T = v
    return 1, lambda q: (lambda r: (1 - r["acc_val"], 1 - r["acc_test"]))(
        Q.evaluate_parity(q, test=True, n=n, tau=tau, T=T))


def esn_query(N, din, rho, ins, leak, rng):
    kk = 10
    rows = np.repeat(np.arange(N), kk)
    W = sp.csr_matrix((rng.standard_normal(N * kk) / np.sqrt(kk) * rho,
                       (rows, rng.integers(0, N, N * kk))), (N, N))
    Win = rng.uniform(-ins, ins, (N, din))
    b = rng.uniform(-0.2, 0.2, (N, 1))

    def q(U):
        S = np.zeros((N, len(U)))
        for t in range(U.shape[1]):
            S = (1 - leak) * S + leak * np.tanh(W @ S + Win @ U[:, t].T + b)
        return S.T
    return q


p = argparse.ArgumentParser()
p.add_argument("--keys", nargs="+", required=True)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--N", type=int, nargs="*", default=None, help="override REF_N (matched-N checks)")
a = p.parse_args()
t0 = time.time()
for key in a.keys:
    din, ev = evaluator(key)
    row = []
    for N in (a.N or REF_N):
        rng = np.random.default_rng([a.seed, int(N)])
        best = None
        for rho, ins, leak in itertools.product([0.9, 1.1], [0.3, 0.5, 1.5], [0.3, 1.0]):
            lv, lt = ev(esn_query(int(N), din, rho, ins, leak, rng))
            if best is None or lv < best[0]:
                best = (lv, lt, rho, ins, leak)
        row.append(best[1])
        print(f"  {key} N {N} best-by-val L_val {best[0]:.4f} L_test {best[1]:.4f} (rho {best[2]} "
              f"in {best[3]} leak {best[4]}) | {time.time() - t0:.0f}s", flush=True)
    print(f'RESULT CONTROL L_RAND "{key}": [{", ".join(f"{x:.4f}" for x in row)}],', flush=True)
