"""CONTROL (pre-check A, batch 8 items 1-2; not the system: no learning, a replay): the top parent
(es.parents[0]) of each given checkpoint, config from its log, scored on 16 fresh episode seeds
(8_200_000 + k, never used in training or held-out) with the rule off (clean: dr 0, push 0) and on
(--dr D or --push K). Same genome, same seeds; with dr the growth phase also runs on the randomized body.
Rule: drop = 1 - mean(on) / mean(clean) per genome, mean drop over genomes; window 15-80%
(< 15%: retry dr 0.5; > 80%: retry dr 0.15).

  python scripts/precheck_b8.py dr 0.3 runs/genome_full_b5i1rs_s1.log checkpoints/genome_full_b5i1rs_s1.npz.pkl \
                                       runs/genome_full_b5i1rs_s3.log checkpoints/genome_full_b5i1rs_s3.npz.pkl
  python scripts/precheck_b8.py push 3 (same genomes)"""
import json, pickle, sys
from multiprocessing import Pool
import numpy as np
from evo_devo_net.genome.episode import GameConfig, run_episode

SEEDS = [8_200_000 + k for k in range(16)]


def work(job):
    cfg, th, s = job
    r = run_episode(th, cfg, s)
    return r["score"], r["ret"], r["N"], r["axons"], r["rule_fl"] / r["steps"], r["sim_wall"]


if __name__ == "__main__":
    rule, val = sys.argv[1], sys.argv[2]
    assert rule in ("dr", "push")
    on = {"dr": float(val)} if rule == "dr" else {"push": int(val)}
    pairs = list(zip(sys.argv[3::2], sys.argv[4::2]))
    fields = GameConfig().dict().keys()
    drops = []
    with Pool(4) as p:
        for log, ckpt in pairs:
            conf = json.JSONDecoder().raw_decode(open(log).readline().split("config ", 1)[1])[0]
            cfg = GameConfig(**{k: v for k, v in conf.items() if k in fields})
            th = pickle.load(open(ckpt, "rb"))["es"].parents[0]
            c0 = GameConfig(**{**cfg.dict(), "syn_fail": 0.0, "hn_fail": 0.0, "dr": 0.0, "push": 0})
            c1 = GameConfig(**{**c0.dict(), **on})
            r0 = np.array(p.map(work, [(c0, th, s) for s in SEEDS]))
            r1 = np.array(p.map(work, [(c1, th, s) for s in SEEDS]))
            m0, m1 = r0[:, 0].mean(), r1[:, 0].mean()
            drop = 1 - m1 / m0 if m0 > 0 else float("nan")
            drops.append(drop)
            print(f"CONTROL replay {ckpt} clean mean {m0:.1f} sd {r0[:, 0].std():.1f} | {rule}{val} mean {m1:.1f} sd {r1[:, 0].std():.1f} "
                  f"min {r1[:, 0].min():.1f} max {r1[:, 0].max():.1f} | drop {drop:.3f} | N {r0[:, 2].mean():.0f}/{r1[:, 2].mean():.0f} "
                  f"axons {r0[:, 3].mean():.0f}/{r1[:, 3].mean():.0f} rule_fl/step {r1[:, 4].mean():.2f} sim_wall/ep {r1[:, 5].mean():.4f}s", flush=True)
    md = float(np.mean(drops))
    verdict = "IN WINDOW" if 0.15 <= md <= 0.8 else ("TOO WEAK (<15%): retry dr 0.5" if md < 0.15 else "TOO HARSH (>80%): retry dr 0.15")
    print(f"CONTROL {rule}{val} mean drop {md:.3f} {verdict}", flush=True)
