"""Seconds of one multi-task ES iteration on 1 process. Not an ES run: the candidates of ONE generation (4 parents, here 4 copies of the
start genome, + 4 antithetic pairs) are evaluated once and discarded; nothing is selected or saved.
Usage: OMP_NUM_THREADS=1 python scripts/iteration_time.py --log runs/multitask/ITERATION_time.log"""
import argparse
import dataclasses
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tryandkeep_speech as S  # noqa: E402
from evo_devo_net.devnet import gamegene as GG  # noqa: E402
from evo_devo_net.devnet import xtask as XE  # noqa: E402
from evo_devo_net.genome.es import EliteGA, ep_seed  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--log", required=True)
p.add_argument("--start", default="runs/trykeep/gsc_best_theta.npy")
p.add_argument("--xtasks", default="cheetah_fb,cheetah_fb_pos,cheetah_fb_body,walker_fb,gsc_g1,gsc_g2,gsc_g3,gsc_g4")
p.add_argument("--loco-seeds", type=int, default=2)
a = p.parse_args()
PLAN = XE.plan(a.xtasks, 2, a.loco_seeds)
base = dataclasses.replace(S.CFG, task="xtask", xtasks=a.xtasks, xt_rank=1, look=1, offer_range=1, sq_fit=600, sq_val=300)
gs, log = GG.GeneSpace(base), S.K.Log(a.log)
g = gs.lift(np.load(a.start))
es = EliteGA(g, gs.sigma_vec(0.05, 0.2), 4, 8, 69_000, gs.active)
es.parents = [g.copy() for _ in range(4)]
res, sec = [], []
for j, x in enumerate(es.ask(0)):
    th, c, sp = gs.resolve(x, base)
    t0, c0 = time.time(), time.process_time()
    r = [XE.episode_xtask(th, sp, c, ep_seed(69_000, 0, 1000 + k), only=m) for k, m in enumerate(PLAN)]
    sec.append((time.time() - t0, time.process_time() - c0))
    res += r
    log.say(f"candidate {j} ({'parent' if j < 4 else 'child'}): {sec[-1][0]:.1f} s wall {sec[-1][1]:.1f} s cpu | worst-task learn/fwd_dev "
            f"{GG.worst_ratio(r):.3f} | {GG.short(c)}")
w, n = np.array(sec), len(sec)
log.say(f"RESULT one iteration, 8 members, 2 seeds ({a.loco_seeds} on locomotion), 4 parents + 4 pairs, 1 process: {w[:, 0].sum():.0f} s wall, {w[:, 1].sum():.0f} s cpu | per "
        f"parent {w[:4, 1].mean():.1f} s cpu, per child {w[4:, 1].mean():.1f} (max {w[4:, 1].max():.1f}) | ineligible children "
        f"{sum(GG.worst_ratio(res[len(PLAN) * j:len(PLAN) * (j + 1)]) >= 2 for j in range(4, n))}/8")
