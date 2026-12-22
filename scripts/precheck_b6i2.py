"""Batch 6 item 2 pre-check (1), falsifier: the rs-init pool (init_scale * init(seed*1000+j), j < 64, det2,
the same 2 shared episode seeds as --rs-init) under the train_genome config flags given on the command line.
Counts genomes with score > +50 (min over the 2 seeds, and on any seed). Needs >= 3/64 (min) else inert.
Usage: python scripts/precheck_b6i2.py <train_genome flags> --init-scale 3 --rs-init 64 --seed S --workers 2"""
import sys
import multiprocessing as mp
import numpy as np
sys.path.insert(0, ".")
import train_genome as tg
from evo_devo_net.genome.episode import GameConfig

if __name__ == "__main__":
    a, cfg = tg.parse()
    c2 = GameConfig(**{**cfg.dict(), "det": 2})
    spec = c2.spec()
    R = a.rs_init or 64
    ths = [a.init_scale * spec.init(a.seed * 1000 + j) for j in range(R)]
    es2 = [tg.ep_seed(a.seed, 10 ** 6, e) for e in range(2)]
    jobs = [(c2, ths[j], es2[e]) for j in range(R) for e in range(2)]
    with mp.get_context("fork").Pool(a.workers) as p:
        res = p.map(tg._work_cfg, jobs)
    g = lambda k: np.array([r[k] for r in res], float).reshape(R, 2)
    sc, N, ax, fi, fo, sr = g("score"), g("N"), g("axons"), g("fanin"), g("fanout"), g("n_srow")
    print(f"config binary {cfg.binary} pools {cfg.pools} w_max {cfg.w_max} FO {cfg.fo()} FI {cfg.FI} R {cfg.R} P {spec.P} seed {a.seed} init_scale {a.init_scale}")
    for j in range(R):
        print(f"genome {j} score {sc[j, 0]:.1f} {sc[j, 1]:.1f} N {N[j].mean():.0f} axons {ax[j].mean():.0f} "
              f"fanin {fi[j].mean():.2f} fanout {fo[j].mean():.2f} srow {sr[j].mean():.0f} ratio {np.mean([r['learn_fl'] / r['fwd_fl'] for r in res[2 * j:2 * j + 2]]):.3f}")
    print(f"RESULT seed {a.seed}: min>50 {(sc.min(1) > 50).sum()}/{R} any>50 {(sc.max(1) > 50).sum()}/{R} "
          f"max {sc.max():.1f} N p50/max {np.median(N):.0f}/{N.max():.0f} axons p50 {np.median(ax):.0f} "
          f"srow p50/max {np.median(sr):.0f}/{sr.max():.0f} ratio_pool {sum(r['learn_fl'] for r in res) / sum(r['fwd_fl'] for r in res):.3f} "
          f"fanin p50/max {np.median(fi):.2f}/{fi.max():.2f} fanout p50/max {np.median(fo):.2f}/{fo.max():.2f} "
          f"PASS(>=3 min>50) {(sc.min(1) > 50).sum() >= 3}", flush=True)
