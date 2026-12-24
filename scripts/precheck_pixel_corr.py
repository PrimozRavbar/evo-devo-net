"""Pixel batch 2 pre-check (no learning, CONTROL measurement): does wiring relate to score, and is a K-seed score
replicable? Random-genome pool as --rs-init (init_scale * init(seed*1000+j), j < R, det2) under the train_genome flags
given. Two disjoint episode-seed sets A = ep_seed(seed, 10^6, e), B = ep_seed(seed, 10^6 + 1, e), e < 8 (A[:2] = the
rs-init seeds). Per genome and set: mean score, axons, wired sensors over the first K seeds, K in (2, 8).
Prints Spearman(axons, score) per set and Spearman(score_A, score_B) per K. All episodes counted in steps.
Usage: python scripts/precheck_pixel_corr.py --env minatar <genome flags> --init-scale 3 --rs-init 64 --seed S --workers 2"""
import sys
import multiprocessing as mp
import numpy as np
from scipy.stats import spearmanr
sys.path.insert(0, ".")
import train_genome as tg
from evo_devo_net.genome.episode import GameConfig

KMAX = 8
KS = (2, 8)


def rho(x, y):
    r = spearmanr(x, y).correlation
    return float("nan") if r is None else float(r)


if __name__ == "__main__":
    a, cfg = tg.parse()
    c2 = GameConfig(**{**cfg.dict(), "det": 2})
    spec = c2.spec()
    R = a.rs_init or 64
    ths = [a.init_scale * spec.init(a.seed * 1000 + j) for j in range(R)]
    sets = {"A": [tg.ep_seed(a.seed, 10 ** 6, e) for e in range(KMAX)],
            "B": [tg.ep_seed(a.seed, 10 ** 6 + 1, e) for e in range(KMAX)]}
    assert not set(sets["A"]) & set(sets["B"])
    seeds = sets["A"] + sets["B"]
    jobs = [(c2, ths[j], s) for j in range(R) for s in seeds]
    with mp.get_context("fork").Pool(a.workers) as p:
        res = p.map(tg._work_cfg, jobs)
    g = lambda k: np.array([r[k] for r in res], float).reshape(R, 2, KMAX)   # genome, set (A, B), seed
    sc, ax, ws, N, ret = g("score"), g("axons"), g("n_wired_s"), g("N"), g("ret")
    print(f"config env {cfg.env} game {cfg.game} sensor_code {cfg.sensor_code} H {cfg.H} W {cfg.W} P {spec.P} seed {a.seed} "
          f"init_scale {a.init_scale} c_axon {cfg.c_axon} sched {cfg.sched} R {R} seeds/set {KMAX}")
    for j in range(R):
        print(f"genome {j} scoreA8 {sc[j, 0].mean():.2f} scoreB8 {sc[j, 1].mean():.2f} scoreA2 {sc[j, 0, :2].mean():.2f} "
              f"scoreB2 {sc[j, 1, :2].mean():.2f} axons {ax[j].mean():.1f} wired_s {ws[j].mean():.1f} N {N[j].mean():.0f}")
    steps = sum(r["steps"] for r in res)
    ratio = sum(r["learn_fl"] for r in res) / sum(r["fwd_fl"] for r in res)
    for K in KS:
        sA, sB = sc[:, 0, :K].mean(1), sc[:, 1, :K].mean(1)
        aA, aB = ax[:, 0, :K].mean(1), ax[:, 1, :K].mean(1)
        wA, wB = ws[:, 0, :K].mean(1), ws[:, 1, :K].mean(1)
        print(f"RESULT seed {a.seed} code {cfg.sensor_code} K {K}: spearman(axons,score) A {rho(aA, sA):.3f} B {rho(aB, sB):.3f} "
              f"spearman(wired_s,score) A {rho(wA, sA):.3f} B {rho(wB, sB):.3f} spearman(scoreA,scoreB) {rho(sA, sB):.3f} "
              f"score mean {sc[:, :, :K].mean():.2f} max(A) {sA.max():.2f}", flush=True)
    print(f"POOL seed {a.seed} code {cfg.sensor_code}: axons p50/max {np.median(ax):.0f}/{ax.max():.0f} wired_s p50/max "
          f"{np.median(ws):.0f}/{ws.max():.0f} N p50/max {np.median(N):.0f}/{N.max():.0f} ret mean {ret.mean():.2f} "
          f"ratio_pool {ratio:.3f} steps {steps} episodes {len(res)}", flush=True)
