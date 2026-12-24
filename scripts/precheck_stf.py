"""STF-CQ pre-check (info only). CONTROL: random sparse leaky net (N, 10 in-edges/node, w ~U[-1,1]
scaled to spectral radius rho, w_in ~U[-1,1]*ins, bias ~U[-.1,.1], leak 1) with vs without random
per-synapse facilitation (U ~U[0,1], tau_f ~U[1, tau_max]; same equation as devnet --stf: u <-
clip(u + (U-u)/tau_f + U(1-u)|x_pre|, 0, 1), u = U at episode start, effective w*u). Same net
seeds, ridge readout (popgym_tasks.ridge_acc), best of a small grid rho x ins per arm on val,
reported on test. Autoencode-L streams: L=4 (tau_max 8) and L=52 (real env, tau_max 100).
  PYTHONPATH=. python scripts/precheck_stf.py --N 500 --log runs/devnet/precheck_stf.log"""
import argparse
import itertools

import numpy as np

from evo_devo_net.tasks2 import popgym_tasks as P

RHO, INS = [0.9, 1.3, 2.0], [0.3, 1.0]


def net(N, rho, ins, seed, stf, tau_max, k=10):
    r = np.random.default_rng(seed)
    S = r.integers(0, N, (N, k))
    W = r.uniform(-1, 1, (N, k))
    M = np.zeros((N, N))
    np.add.at(M, (np.repeat(np.arange(N), k), S.ravel()), W.ravel())
    W *= rho / max(np.abs(np.linalg.eigvals(M)).max(), 1e-9)
    Win = r.uniform(-1, 1, (N, 6)) * ins
    b = r.uniform(-0.1, 0.1, N)
    U0 = r.uniform(0, 1, (N, k)) if stf else np.ones((N, k))
    tf = r.uniform(1, tau_max, (N, k)) if stf else np.ones((N, k))

    def states(Uin, starts):
        X = np.empty((len(Uin), N))
        x = np.zeros(N)
        u = U0.copy()
        D = Uin @ Win.T + b
        for t in range(len(Uin)):
            if starts[t]:
                u = U0.copy()
            xs = x[S]
            u = np.clip(u + (U0 - u) / tf + U0 * (1 - u) * np.abs(xs), 0, 1)
            x = np.tanh((W * u * xs).sum(1) + D[t])
            X[t] = x
        return X

    return states


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--N", type=int, default=500)
    p.add_argument("--seeds", type=int, default=2)
    p.add_argument("--log", default="")
    a = p.parse_args()
    fh = open(a.log, "a") if a.log else None

    def log(s):
        print(s, flush=True)
        if fh:
            fh.write(s + "\n")
            fh.flush()

    log(f"CONTROL precheck_stf N {a.N} grid rho {RHO} ins {INS}, seeds {a.seeds}, "
        f"episodes {P.N_FIT}/{P.N_VAL}/{P.N_TEST} seed {P.POP_SEED}")
    for L, tmax in ((4, 8.0), (52, 100.0)):
        Uin, Y, M, E, sc = P.auto_stream(L, P.N_FIT + P.N_VAL + P.N_TEST, P.POP_SEED)
        st = P.episode_starts(E)
        for s in range(a.seeds):
            res = {}
            for arm in (False, True):
                best = None
                for rho, ins in itertools.product(RHO, INS):
                    r = P.ridge_acc(net(a.N, rho, ins, s, arm, tmax)(Uin, st), Y, M, E, scale=sc)
                    if best is None or r["acc_val"] > best[0]["acc_val"]:
                        best = (r, rho, ins)
                res[arm] = best
            f = lambda b: (f"acc_test {b[0]['acc_test']:.4f} reward {b[0]['reward_test']:+.4f} "
                           f"(val {b[0]['acc_val']:.4f} rho {b[1]} ins {b[2]})")
            log(f"Autoencode-{L} seed {s}: no-STF {f(res[False])} | random-STF (tau_max {tmax:g}) "
                f"{f(res[True])}")


if __name__ == "__main__":
    main()
