"""Batch 4 item 1 (pop: noisy units + block-mean readout) pre-check.

(A) CONTROL replay (no learning; breaks nothing in the system, reported only as CONTROL):
    rs-init genome 20 (seed 1, init_scale 3, det2; the +2215 gait) on 4 episode seeds, arms:
      base   : the original game (pop=0), reference only
      pop S0 : pop layout, pop_noise 0
      pop S.5: pop layout, pop_noise 0.5
      rep16  : CONTROL ideal averaging: pop_noise 0.5, each sensor/motor HN's noise = mean of 16
               independent draws (= 16 hand-scripted replicas per I/O HN); hidden noise unchanged
    Drop if mean ret(S.5) < 0.3 * mean ret(S0), or (rep16 - S.5) / (S0 - S.5) < 0.7.
      python scripts/precheck_pop.py --workers 4 | tee runs/genome_b4i1_preA.log

(B) ES (system), 15 gens, seeds 0 and 1; pass if centre >= +300 in both and N rising:
      python train_genome.py --morph 1 --hidden 11 --es elite_ga --sigma 0.05 --eval-seeds 2 --init-scale 3 \
        --det 2 --H 4 --W 16384 --pop-noise 0.5 --iters 15 --seed 0 --workers 2 --log runs/genome_b4i1_preB_s0.log
      (same with --seed 1 --log runs/genome_b4i1_preB_s1.log; 2 workers each, 4 cores total)
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from evo_devo_net.genome.episode import GameConfig, run_episode   # noqa: E402
from evo_devo_net.genome.es import ep_seed                         # noqa: E402
from evo_devo_net.genome.net import POP_REP_CONTROL                # noqa: E402

LOG = "runs/genome_b2i1_A_s1.log"
SEED, GENOME = 1, 20


def _job(j):
    arm, cfgd, th, e = j
    cfg = GameConfig(**cfgd)
    net = cfg.net()
    if arm == "rep16":
        net.io_rep_CONTROL = POP_REP_CONTROL                               # CONTROL only
    r = run_episode(th, cfg, e, net=net)
    return arm, e, r["ret"], r["N"], r["axons"], r["n_motor"], r["n_srow"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--S", type=float, default=0.5)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cfgd = json.loads(open(os.path.join(root, LOG)).readline().split("config ", 1)[1])
    keys = GameConfig.__dataclass_fields__.keys()
    base = {**GameConfig(**{k: v for k, v in cfgd.items() if k in keys}).dict(), "det": 2}
    th = cfgd["init_scale"] * GameConfig(**base).spec().init(SEED * 1000 + GENOME)
    arms = {"base": {**base}, "popS0": {**base, "pop": 1, "pop_noise": 0.0},
            "popS": {**base, "pop": 1, "pop_noise": a.S}, "rep16": {**base, "pop": 1, "pop_noise": a.S}}
    seeds = [ep_seed(SEED, 10 ** 6, 0), ep_seed(SEED, 10 ** 6, 1), 777, 778]
    jobs = [(n, c, th, e) for n, c in arms.items() for e in seeds]
    with mp.get_context("fork").Pool(a.workers) as pool:
        res = pool.map(_job, jobs)
    print(f"CONTROL replay genome {GENOME} seed {SEED} from {LOG}, S={a.S}, rep={POP_REP_CONTROL}, seeds {seeds}")
    m = {}
    for n in arms:
        rr = [r for r in res if r[0] == n]
        m[n] = float(np.mean([r[2] for r in rr]))
        print(f"{n}: ret " + " ".join(f"{r[2]:+.1f}" for r in rr) + f" mean {m[n]:+.1f} | N "
              + " ".join(str(r[3]) for r in rr) + " | motor HNs " + " ".join(str(r[5]) for r in rr)
              + " | sensor-row HNs " + " ".join(str(r[6]) for r in rr))
    keep = m["popS"] / m["popS0"] if m["popS0"] > 0 else float("nan")
    gap = m["popS0"] - m["popS"]
    rec = (m["rep16"] - m["popS"]) / gap if gap > 0 else float("nan")
    ok = keep >= 0.3 and (gap <= 0 or rec >= 0.7)                       # no gap: nothing to recover
    print(f"CONTROL keep S/S0 {keep:.3f} (drop if < 0.3) | rep16 recovery {rec:.3f} (drop if < 0.7) | "
          f"{'PASS' if ok else 'FAIL'}")


if __name__ == "__main__":
    main()
