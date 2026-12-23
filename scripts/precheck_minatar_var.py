"""Pixel Genome random-genome variance check (no learning): the rs-init pool (init_scale * init(seed*1000+j), j < 64,
det2, the same 2 shared episode seeds as --rs-init) under the train_genome flags given. Per genome: score on the 2 episode
seeds. PASS (this run seed) if >= 8/64 genomes have min-over-the-2-episode-seeds score > 7.0
(random-policy mean 2.88 + 2 sd 4.12, CONTROL random baseline). Run for seeds 0 and 1; overall PASS needs both.
Usage: python scripts/precheck_minatar_var.py --env minatar <genome flags> --init-scale 3 --rs-init 64 --seed S --workers 3"""
import sys
import multiprocessing as mp
import numpy as np
sys.path.insert(0, ".")
import train_genome as tg
from evo_devo_net.genome.episode import GameConfig

THR, NEED = 7.0, 8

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
    sc, ret, N, hid, ax, ws, fi, ln = (g("score"), g("ret"), g("N"), g("n_hidden"), g("axons"), g("n_wired_s"),
                                       g("fanin"), g("len_s"))
    print(f"config env {cfg.env} game {cfg.game} H {cfg.H} W {cfg.W} P {spec.P} seed {a.seed} init_scale {a.init_scale} "
          f"c_axon {cfg.c_axon} c_dec {cfg.c_dec} sched {cfg.sched}")
    for j in range(R):
        print(f"genome {j} score {sc[j, 0]:.2f} {sc[j, 1]:.2f} ret {ret[j, 0]:.0f} {ret[j, 1]:.0f} N {N[j].mean():.0f} "
              f"hidN {hid[j].mean():.0f} axons {ax[j].mean():.0f} wired_s {ws[j].mean():.0f} fanin {fi[j].mean():.2f} "
              f"len {ln[j].mean():.0f} ratio {np.mean([r['learn_fl'] / r['fwd_fl'] for r in res[2 * j:2 * j + 2]]):.3f}")
    k = int((sc.min(1) > THR).sum())
    steps = sum(r["steps"] for r in res)
    print(f"RESULT seed {a.seed}: min>{THR} {k}/{R} mean>{THR} {(sc.mean(1) > THR).sum()}/{R} max {sc.max():.2f} "
          f"pool mean {sc.mean():.2f} N p50/max {np.median(N):.0f}/{N.max():.0f} hidN p50/max {np.median(hid):.0f}/{hid.max():.0f} "
          f"wired_s p50/max {np.median(ws):.0f}/{ws.max():.0f} axons p50/max {np.median(ax):.0f}/{ax.max():.0f} "
          f"ratio_pool {sum(r['learn_fl'] for r in res) / sum(r['fwd_fl'] for r in res):.3f} steps {steps} "
          f"PASS(>={NEED}) {k >= NEED}", flush=True)
