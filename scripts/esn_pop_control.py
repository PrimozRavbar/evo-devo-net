"""CONTROL: tuned random ESN (bias + leak spread grid, as esn_bias_control.py) on the POPGym tasks
of the devnet harness (same episode streams, splits and ridge one-vs-all readout as
evo_devo_net/tasks2/popgym_tasks.py). Grid tuned on val accuracy of the fixed POP_SEED split,
reported on its test episodes. Multi-channel input: w_in (N, d) ~U[-1,1]*in_scale.
  OMP_NUM_THREADS=1 python scripts/esn_pop_control.py --task popauto --N 900 --seeds 2 \
      --log runs/tasks2/CONTROL_esn_popauto.log"""
import argparse
import itertools
import time

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from evo_devo_net.tasks2 import popgym_tasks as P

RHO = [0.7, 0.8, 0.9, 1.0, 1.1, 1.3]
INS = [0.03, 0.1, 0.3, 1.0]
LEAK = [1.0, 0.5, 0.3, "U"]
BIAS = [0.0, 0.1, 0.3, 1.0]


def make_esn(N, d, epn, rho, ins, leak, bias, seed):
    rng = np.random.default_rng(seed)
    edges = min(int(round(N * epn)), N * N)
    idx = rng.choice(N * N, size=edges, replace=False)
    W = sp.csr_matrix((rng.uniform(-1, 1, edges), (idx // N, idx % N)), shape=(N, N))
    r = abs(spla.eigs(W, k=1, which="LM", return_eigenvectors=False, maxiter=5000, tol=1e-6,
                      v0=np.ones(N))[0])
    W = (W * (rho / max(r, 1e-12))).tocsr()
    Win = rng.uniform(-1, 1, (N, d)) * ins
    b = rng.uniform(-1, 1, N) * bias
    a = rng.uniform(0.1, 1.0, N) if leak == "U" else np.full(N, float(leak))

    def states_fn(U):
        D = U @ Win.T + b
        X = np.empty((len(U), N))
        x = np.zeros(N)
        for t in range(len(U)):
            x = (1 - a) * x + a * np.tanh(W @ x + D[t])
            X[t] = x
        return X

    return states_fn, 2 * edges + 8 * N + 2 * N * d


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", default="popauto")
    p.add_argument("--N", type=int, default=900)
    p.add_argument("--epn", type=float, default=10.0)
    p.add_argument("--seeds", type=int, default=2)
    p.add_argument("--log", default="")
    a = p.parse_args()
    fh = open(a.log, "a") if a.log else None

    def log(s):
        print(s, flush=True)
        if fh:
            fh.write(s + "\n")
            fh.flush()

    d = P.input_dim(a.task)
    U, Y, M, E, scale = P.episode_stream(a.task, P.N_FIT + P.N_VAL + P.N_TEST, P.POP_SEED)
    log(f"CONTROL esn_pop task {a.task} N {a.N} epn {a.epn} grid rho {RHO} in {INS} leak {LEAK} "
        f"bias {BIAS} ({len(RHO) * len(INS) * len(LEAK) * len(BIAS)} per seed), tuned on val acc, "
        f"episodes fit/val/test {P.N_FIT}/{P.N_VAL}/{P.N_TEST} seed {P.POP_SEED}")
    tests = []
    for s in range(a.seeds):
        t0 = time.time()
        best = None
        for rho, ins, lk, bs in itertools.product(RHO, INS, LEAK, BIAS):
            f, fl = make_esn(a.N, d, a.epn, rho, ins, lk, bs, s)
            r = P.ridge_acc(f(U), Y, M, E, scale=scale)
            if best is None or r["acc_val"] > best[0]["acc_val"]:
                best = (r, rho, ins, lk, bs, fl)
        r = best[0]
        tests.append(r["acc_test"])
        log(f"ESNPOP {a.task} N={a.N} seed={s} acc_test {r['acc_test']:.4f} reward_test "
            f"{r['reward_test']:+.4f} (acc_val {r['acc_val']:.4f} rho {best[1]} in {best[2]} leak "
            f"{best[3]} bias {best[4]} alpha {r['alpha']:.0e}) majority_test "
            f"{r['majority_test']:.4f} fwd/step {best[5]} readout_flops {r['flops']:.3g} | "
            f"{time.time() - t0:.0f}s")
    t = np.array(tests)
    log(f"ESNPOP {a.task} N={a.N} SUMMARY acc_test mean {t.mean():.4f} {np.round(t, 4).tolist()}")


if __name__ == "__main__":
    main()
