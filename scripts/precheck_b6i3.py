"""Batch 6 item 3 (peripheral-only noise) pre-check A: CONTROL replay (no learning; reported only as CONTROL).

Genome: final top parent es.parents[0] of checkpoints/genome_full_b5i1rs_s1.npz.pkl, config from line 1 of
runs/genome_full_b5i1rs_s1.log. 4 fresh episode seeds (9_100_000 + k). Arms:
  base    : config as logged (pools 0)
  poolsS0 : --pools 1, periph_noise 0 (layout change alone)
  poolsS3 : --pools 1, periph_noise 0.3
Drop if mean ret(poolsS3) < 0.5 * mean ret(poolsS0).
  python scripts/precheck_b6i3.py | tee runs/genome_b6i3_preA.log
"""
import json, os, pickle, sys
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from evo_devo_net.genome.episode import GameConfig, run_episode   # noqa: E402

LOG, CKPT = "runs/genome_full_b5i1rs_s1.log", "checkpoints/genome_full_b5i1rs_s1.npz.pkl"
SEEDS = [9_100_000 + k for k in range(4)]


def work(job):
    name, cfg, th, s = job
    r = run_episode(th, cfg, s)
    return name, s, r["ret"], r["N"], r["axons"], r["n_srow"], r["n_motor"], r["noise_fl"], r["fwd_fl"], r["learn_fl"]


if __name__ == "__main__":
    conf = json.JSONDecoder().raw_decode(open(LOG).readline().split("config ", 1)[1])[0]
    base = GameConfig(**{k: v for k, v in conf.items() if k in GameConfig().dict()})
    th = pickle.load(open(CKPT, "rb"))["es"].parents[0]
    arms = [("base", base), ("poolsS0", GameConfig(**{**base.dict(), "pools": 1})),
            ("poolsS3", GameConfig(**{**base.dict(), "pools": 1, "periph_noise": 0.3}))]
    with Pool(4) as p:
        out = p.map(work, [(n, c, th, s) for n, c in arms for s in SEEDS])
    m = {}
    for n, _ in arms:
        rr = np.array([o[2:] for o in out if o[0] == n], float)
        m[n] = rr[:, 0].mean()
        print(f"CONTROL {n} ret mean {rr[:,0].mean():.1f} min {rr[:,0].min():.1f} max {rr[:,0].max():.1f} "
              f"N {rr[:,1].mean():.1f} axons {rr[:,2].mean():.1f} srow {rr[:,3].mean():.1f} motor {rr[:,4].mean():.1f} "
              f"ratio {rr[:,7].sum() / rr[:,6].sum():.3f} noise/fwd {rr[:,5].sum() / rr[:,6].sum():.2f}", flush=True)
    keep = m["poolsS3"] / m["poolsS0"] if m["poolsS0"] > 0 else float("nan")
    print(f"CONTROL keep S3/S0 {keep:.3f} PASS(>=0.5) {keep >= 0.5}")
