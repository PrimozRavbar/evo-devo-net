"""Game CHOOSE RANGE (--offer-range 1), diagnosis: 8 random policies with the reach held at 1, 4 or 16 cells through the bias of the
new output (its weights 0), beside the fixed draw (off). No learning, no score, no selection, no TEST. The reach is fixed by
the script only here, to measure its range; in the game the policy sets it.
  gsc         16x16 development, with --look 0 and 1 (look params: declared start, interval 4): learn/fwd_dev, partner distance,
              candidates found per draw. Policies and seeds of scripts/look_cost.py.
  waterworld  the same reaches: motors reached from the input, over NETS developments per policy.
Usage: OMP_NUM_THREADS=1 python scripts/range_cost.py --log runs/trykeep/RANGE_cost.log [--parts gsc,waterworld]"""
import argparse
import dataclasses
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tryandkeep_speech as S  # noqa: E402
import tryandkeep_ww as V  # noqa: E402
from evo_devo_net.devnet import game as G  # noqa: E402
from evo_devo_net.devnet import reach as RG  # noqa: E402
from evo_devo_net.devnet import trykeep as TK  # noqa: E402
from evo_devo_net.genome.es import ep_seed  # noqa: E402
from evo_devo_net.tasks2 import gsc as M  # noqa: E402

BIAS = {1: -20.0, 4: 0.0, 16: 20.0}                         # tanh = -1, 0, 1
POL, NETS, STREAM = 8, 3, 65_000                            # STREAM: net seeds used nowhere else
SEED, N1 = 4242, 4                                          # policies: 4 at init scale 1, 4 at scale 3


def theta(cfg, old, reach):
    th = G.spec_for(cfg).map_theta(old)
    if reach:
        th[-1] = BIAS[reach]
    return th


def unit(net):
    out = S.cost(net)
    if net.rg:
        s = RG.stats(net)
        n = sum(s["draws"])
        out.update(held_d=s["net_d"] / max(s["net_n"], 1), offered_d=s["off_d"] / max(s["off_n"], 1), found=sum(s["cands"]) / n,
                   tries=sum(s["tries"]) / n, rg_fwd=s["rg_fl"] / net.cnt["fwd"], radius=[r for r, x in enumerate(s["draws"]) if x])
    return out


def gsc(p, look, reach):
    c = dataclasses.replace(S.cfg_of("gsc"), look=look, offer_range=int(reach > 0))
    net = G.Net(c, p)
    net.develop(theta(c, S.theta(p, seed=SEED, n1=N1)[0], reach), G.spec_for(c), M.dev_stream(c.T_d, S.DEV_SEED),
                starts=TK.clip_starts(net, M))
    return unit(net)


def waterworld(p, k, reach):
    keep = V.CFG
    old = V.theta(p, SEED, N1)
    V.CFG = dataclasses.replace(V.CFG, offer_range=int(reach > 0))
    try:
        net = V.grow(theta(V.CFG, old, reach), ep_seed(STREAM, 0, k))
        return {**unit(net), **V.paths(net)}
    finally:
        V.CFG = keep


def show(log, name, v):
    g = lambda x: np.array([u[x] for u in v], float)  # noqa: E731
    q = g("learn_fwd_dev")
    log.say(f"RESULT {name}: learn/fwd_dev mean {q.mean():.3f} min {q.min():.3f} max {q.max():.3f}" +
            (f" (new output and table {g('rg_fwd').mean():.4f}) | distance offered {g('offered_d').mean():.2f} held {g('held_d').mean():.2f} | per draw "
             f"candidates {g('found').mean():.2f} tries {g('tries').mean():.1f}" if "found" in v[0] else "") +
            (f" | motors reached {g('reached').sum():.0f}/{g('motors').sum():.0f}, nets with a path {(g('reached') > 0).sum()}/{len(v)}"
             if "reached" in v[0] else "") + f" | N mean {g('N').mean():.0f} E {g('E').mean():.0f} E_in {g('E_in').mean():.0f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", required=True)
    ap.add_argument("--parts", default="gsc,waterworld")
    a = ap.parse_args()
    log = S.K.Log(a.log)
    log.say(f"range_cost parts {a.parts} policies {POL} ({N1} at scale 1) waterworld nets per policy {NETS}")
    name = lambda r: f"reach {r}" if r else "fixed draw (flag off)"  # noqa: E731
    if "gsc" in a.parts:
        for look in (0, 1):
            for r in (0, 1, 4, 16):
                show(log, f"gsc 16x16 look {look} {name(r)}", [log.unit(f"gsc_l{look}_r{r}_p{p}", lambda: gsc(p, look, r))
                                                               for p in range(POL)])
    if "waterworld" in a.parts:
        for r in (0, 1, 4, 16):
            show(log, f"waterworld {name(r)}", [log.unit(f"ww_r{r}_p{p}_k{k}", lambda: waterworld(p, k, r))
                                                for p in range(POL) for k in range(NETS)])


if __name__ == "__main__":
    main()
