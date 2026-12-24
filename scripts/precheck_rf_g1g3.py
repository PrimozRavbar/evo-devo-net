"""Pre-check (game diagnostic, no learning) for G1 --rf-wire 1 and G1+G3 (--hn-id 8 --lat-sig 1) on MinAtar SI, with the
base game as reference. 64 random genomes per arm: theta = init_scale * spec.init(seed * 1000 + j) under the arm's flags,
2 episode seeds A[:2] = ep_seed(seed, 10^6, e). Per genome (mean over the 2 episodes): wired sensors at growth end,
empirical action entropy over scoring (argmax), score; arm-wide learn_fl / fwd_fl over whole episodes.
G1 PASS (declared): median wired sensors >= 200/600 AND >= 16/64 genomes with action entropy >= 0.7 nats.
Usage: python scripts/precheck_rf_g1g3.py <base genome flags> --init-scale 3 --seed 0 --workers 1"""
import sys
import multiprocessing as mp
import numpy as np
sys.path.insert(0, ".")
import train_genome as tg
from evo_devo_net.genome.episode import GameConfig

R, NE = 64, 2
ARMS = {"base": {}, "G1": {"rf_wire": 1}, "G1G3": {"rf_wire": 1, "hn_id": 8, "lat_sig": 1}}

if __name__ == "__main__":
    a, cfg = tg.parse()
    seeds = [tg.ep_seed(a.seed, 10 ** 6, e) for e in range(NE)]
    for name, fl in ARMS.items():
        c = GameConfig(**{**cfg.dict(), **fl})
        spec = c.spec()
        jobs = [(c, a.init_scale * spec.init(a.seed * 1000 + j), s) for j in range(R) for s in seeds]
        if a.workers > 1:
            with mp.get_context("fork").Pool(a.workers) as p:
                res = p.map(tg._work_cfg, jobs)
        else:
            res = [tg._work_cfg(j) for j in jobs]
        g = lambda k: np.array([r[k] for r in res], float).reshape(R, NE).mean(1)
        ws, ent, sc, ax, N, nrf = g("n_wired_s"), g("act_Hemp"), g("score"), g("axons"), g("N"), g("n_rf")
        ratio = sum(r["learn_fl"] for r in res) / sum(r["fwd_fl"] for r in res)
        n_ent = int((ent >= 0.7).sum())
        print(f"ARM {name} P {spec.P} obs {spec.obs_dim} seed {a.seed}: wired_s p50 {np.median(ws):.0f} p90 {np.percentile(ws, 90):.0f} "
              f"max {ws.max():.0f} | ent>=0.7 {n_ent}/{R} ent p50 {np.median(ent):.2f} max {ent.max():.2f} | score mean {sc.mean():.2f} "
              f"p50 {np.median(sc):.2f} max {sc.max():.2f} | axons p50 {np.median(ax):.0f} N p50 {np.median(N):.0f} n_rf p50 "
              f"{np.median(nrf):.0f} | learn/fwd {ratio:.3f} | steps {sum(r['steps'] for r in res)}", flush=True)
        if name != "base":
            ok = np.median(ws) >= 200 and n_ent >= 16
            print(f"RESULT {name}: {'PASS' if ok else 'FAIL'} (wired_s p50 {np.median(ws):.0f} >= 200, ent>=0.7 {n_ent} >= 16)", flush=True)
