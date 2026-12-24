"""CONTROL baselines for tasks2: random ESN grid search (NARMA-10, MC), linear lag line,
bandit references (random, UCB1, Thompson). Usage:
  OMP_NUM_THREADS=1 python scripts/tasks2_baselines.py --N 100 300 1000 --seeds 5 --procs 4
"""
import argparse
import itertools
import json
import os
import time
from multiprocessing import Pool

import numpy as np

from evo_devo_net.tasks2 import bandit as B
from evo_devo_net.tasks2 import esn as E
from evo_devo_net.tasks2 import reservoir as R

RHO = [0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 1.0, 1.05, 1.1, 1.3, 1.5]
INS = [0.0001, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 0.6, 1.0]
LEAK = [1.0, 0.5, 0.3]
# CONTROL random undeveloped net (G1 neuron model: fan-in 10, random leaks U[0.1,1])
RN_RHO = [0.5, 0.9, 1.0, 1.1, 1.3]
RN_INS = [0.0001, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0]
RN_FRAC = [0.1, 0.5]


def job_rn(args):
    N, seed, rho, ins, frac = args
    f, fl_step = E.make_random_leaky(N, rho, ins, frac, seed)
    a = R.evaluate_narma(f)
    m = R.evaluate_mc(f)
    return dict(N=N, seed=seed, rho=rho, ins=ins, frac=frac, fwd_flops_step=fl_step,
                narma_val=a["nrmse_val"], narma_test=a["nrmse_test"],
                mc_val=m["mc_val"], mc_test=m["mc_test"])


def job(args):
    N, edges, seed, rho, ins, leak = args
    f, fl_step = E.make_esn(N, edges, rho, ins, leak, seed)
    t0 = time.time()
    a = R.evaluate_narma(f)
    t1 = time.time()
    m = R.evaluate_mc(f)
    t2 = time.time()
    return dict(N=N, seed=seed, rho=rho, ins=ins, leak=leak, edges=edges, fwd_flops_step=fl_step,
                narma_val=a["nrmse_val"], narma_test=a["nrmse_test"], narma_ro=a["readout_flops"],
                mc_val=m["mc_val"], mc_test=m["mc_test"], mc_ro=m["readout_flops"],
                t_narma=t1 - t0, t_mc=t2 - t1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--N", type=int, nargs="+", default=[100, 300, 1000])
    p.add_argument("--edges-per-node", type=int, default=10)
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--procs", type=int, default=4)
    p.add_argument("--out", default="runs/tasks2/baselines.json")
    a = p.parse_args()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    out = {"grid": dict(rho=RHO, ins=INS, leak=LEAK), "esn": {}, "lags": {}, "bandit": {}}

    for N in a.N:
        jobs = [(N, a.edges_per_node * N, s, r, i, l)
                for s, r, i, l in itertools.product(range(a.seeds), RHO, INS, LEAK)]
        t0 = time.time()
        with Pool(a.procs) as pool:
            res = pool.map(job, jobs)
        nar, mcs = [], []
        for s in range(a.seeds):
            rs = [r for r in res if r["seed"] == s]
            bn = min(rs, key=lambda r: r["narma_val"])
            bm = max(rs, key=lambda r: r["mc_val"])
            nar.append(bn)
            mcs.append(bm)
            print(f"ESN N={N} E={bn['edges']} seed={s} NARMA test {bn['narma_test']:.4f} "
                  f"(val {bn['narma_val']:.4f} rho {bn['rho']} in {bn['ins']} leak {bn['leak']}) | "
                  f"MC test {bm['mc_test']:.2f} (val {bm['mc_val']:.2f} rho {bm['rho']} "
                  f"in {bm['ins']} leak {bm['leak']})", flush=True)
        tn = np.mean([r["t_narma"] for r in res])
        tm = np.mean([r["t_mc"] for r in res])
        nt = [r["narma_test"] for r in nar]
        mt = [r["mc_test"] for r in mcs]
        print(f"ESN N={N} SUMMARY NARMA test mean {np.mean(nt):.4f} sd {np.std(nt):.4f} "
              f"[{' '.join(f'{x:.3f}' for x in nt)}] | MC test mean {np.mean(mt):.2f} sd "
              f"{np.std(mt):.2f} [{' '.join(f'{x:.1f}' for x in mt)}] | t/eval narma {tn:.2f}s "
              f"mc {tm:.2f}s | readout flops narma {nar[0]['narma_ro']:.2e} mc "
              f"{mcs[0]['mc_ro']:.2e} | fwd flops/step {nar[0]['fwd_flops_step']} | grid "
              f"{len(jobs)} evals in {time.time() - t0:.0f}s", flush=True)
        out["esn"][N] = dict(narma=nar, mc=mcs)

        t0 = time.time()
        ln = R.evaluate_narma(E.make_lags(N))
        lm = R.evaluate_mc(E.make_lags(N))
        print(f"LAGS L={N} NARMA test {ln['nrmse_test']:.4f} | MC test {lm['mc_test']:.2f} "
              f"(max_delay {lm['max_delay']}) | {time.time() - t0:.2f}s", flush=True)
        out["lags"][N] = dict(narma=ln["nrmse_test"], mc=lm["mc_test"])

        jobs = [(N, s_, r, i, f) for s_, r, i, f in
                itertools.product(range(a.seeds), RN_RHO, RN_INS, RN_FRAC)]
        with Pool(a.procs) as pool:
            res = pool.map(job_rn, jobs)
        nt, mt = [], []
        for s_ in range(a.seeds):
            rs = [r for r in res if r["seed"] == s_]
            bn = min(rs, key=lambda r: r["narma_val"])
            bm = max(rs, key=lambda r: r["mc_val"])
            nt.append(bn["narma_test"])
            mt.append(bm["mc_test"])
            print(f"RANDNET N={N} seed={s_} NARMA test {bn['narma_test']:.4f} (val "
                  f"{bn['narma_val']:.4f} rho {bn['rho']} in {bn['ins']} frac {bn['frac']}) | MC "
                  f"test {bm['mc_test']:.2f} (val {bm['mc_val']:.2f} rho {bm['rho']} in "
                  f"{bm['ins']} frac {bm['frac']})", flush=True)
        print(f"RANDNET N={N} SUMMARY NARMA test mean {np.mean(nt):.4f} sd {np.std(nt):.4f} | "
              f"MC test mean {np.mean(mt):.2f} sd {np.std(mt):.2f}", flush=True)
        out["randnet"] = out.get("randnet", {})
        out["randnet"][N] = dict(narma=nt, mc=mt)
    for L in [10, 20]:
        ln = R.evaluate_narma(E.make_lags(L))
        print(f"LAGS L={L} NARMA test {ln['nrmse_test']:.4f}", flush=True)

    for k in [2, 5, 10]:
        for A in [B.Random, B.UCB1, B.Thompson]:
            t0 = time.time()
            r = B.run(A(), n=10000, k=k, T=100)
            print(f"BANDIT k={k} T=100 n=10000 {A.__name__} regret {r['regret_mean']:.3f} "
                  f"+- {r['regret_se']:.3f} | {time.time() - t0:.2f}s", flush=True)
            out["bandit"][f"{k}_{A.__name__}"] = r
    with open(a.out, "w") as fh:
        json.dump(out, fh, default=float, indent=1)


if __name__ == "__main__":
    main()
