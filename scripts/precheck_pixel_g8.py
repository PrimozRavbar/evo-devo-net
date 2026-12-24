"""Pixel batch 3 idea 2 (--elig-obs 1) falsifier (no learning). Rs-init pool of 64 random genomes (init_scale * init(seed*1000+j),
det2, the 2 shared episode seeds of --rs-init) under the gate flags given (incl. --elig-obs 1 --tg 2000). Per genome: growth return
in the first vs the last quarter of growth (mean over the 2 episodes). Arms:
  elig1   : the elig-obs 1 genome;
  notrace : the same genome with its 6 trace-input weight rows zeroed (develops exactly as elig-obs 0; tests/test_genome.py);
  elig0   : the elig-obs 0 pool (init(seed*1000+j) at P without traces).
PASS (this run seed) if frac(late > early | elig1) >= frac(late > early | notrace) + 0.10. Run seeds 0 and 1; PASS needs both.
Usage: python scripts/precheck_pixel_g8.py <gate flags> --elig-obs 1 --tg 2000 --init-scale 3 --rs-init 64 --seed S --workers 2"""
import sys
import multiprocessing as mp
import numpy as np
sys.path.insert(0, ".")
import train_genome as tg
from evo_devo_net.genome.episode import GameConfig

MARGIN = 0.10

if __name__ == "__main__":
    a, cfg = tg.parse()
    assert cfg.elig_obs == 1
    c1 = GameConfig(**{**cfg.dict(), "det": 2})
    c0 = GameConfig(**{**c1.dict(), "elig_obs": 0})
    s1, s0 = c1.spec(), c0.spec()
    R = a.rs_init or 64
    th1 = [a.init_scale * s1.init(a.seed * 1000 + j) for j in range(R)]
    thn = []
    for th in th1:
        z = th.copy()
        s1.unpack(z)[0][-6:] = 0.0                                         # trace inputs are the last 6 obs rows of W1
        thn.append(z)
    th0 = [a.init_scale * s0.init(a.seed * 1000 + j) for j in range(R)]
    es2 = [tg.ep_seed(a.seed, 10 ** 6, e) for e in range(2)]
    arms = (("elig1", c1, th1), ("notrace", c1, thn), ("elig0", c0, th0))
    jobs = [(c, ths[j], es2[e]) for _, c, ths in arms for j in range(R) for e in range(2)]
    with mp.get_context("fork").Pool(a.workers) as p:
        res = p.map(tg._work_cfg, jobs)
    print(f"config env {cfg.env} game {cfg.game} P elig1 {s1.P} elig0 {s0.P} T_g {cfg.T_g} seed {a.seed} init_scale {a.init_scale}")
    fr = {}
    for ai, (name, _, _) in enumerate(arms):
        rr = res[ai * 2 * R:(ai + 1) * 2 * R]
        q = np.array([r["grow_q"] for r in rr]).reshape(R, 2, 4).mean(1)
        sc = np.array([r["score"] for r in rr]).reshape(R, 2).mean(1)
        N = np.array([r["N"] for r in rr], float).reshape(R, 2).mean(1)
        ax = np.array([r["axons"] for r in rr], float).reshape(R, 2).mean(1)
        ratio = np.array([r["learn_fl"] / r["fwd_fl"] for r in rr])
        for j in range(R):
            print(f"{name} genome {j} grow_q {' '.join(f'{v:.1f}' for v in q[j])} early {q[j, 0]:.1f} late {q[j, 3]:.1f} "
                  f"score {sc[j]:.2f} N {N[j]:.0f} axons {ax[j]:.0f}")
        fr[name] = float((q[:, 3] > q[:, 0]).mean())
        print(f"ARM {name} seed {a.seed}: late>early {int((q[:, 3] > q[:, 0]).sum())}/{R} ({fr[name]:.3f}) late<early "
              f"{int((q[:, 3] < q[:, 0]).sum())}/{R} mean(late-early) {np.mean(q[:, 3] - q[:, 0]):.2f} score mean {sc.mean():.2f} "
              f"max {sc.max():.2f} N p50 {np.median(N):.0f} axons p50 {np.median(ax):.0f} ratio p50 {np.median(ratio):.3f}")
    ok = fr["elig1"] >= fr["notrace"] + MARGIN
    print(f"RESULT seed {a.seed}: elig1 {fr['elig1']:.3f} notrace {fr['notrace']:.3f} elig0 {fr['elig0']:.3f} "
          f"need elig1 >= notrace + {MARGIN} -> {'PASS' if ok else 'FAIL'}")
