"""Cost of game LOOK AGAIN LATER (--look 1) on GSC development: learn/fwd_dev of random policies with every synapse and draw
interval held at 1, 4 or 16 calls, beside TRY-AND-KEEP without the game. No score, no selection, no TEST, no learning.
Policies: scripts/tryandkeep_speech.py theta(p, seed 4242), first half scale 1, second half 3; the --look params random
(m in and out N(0,1)/sqrt(4) x scale), the interval outputs a bias only, so the policy itself picks the interval.
--theta PATH: one given TRY-AND-KEEP genome instead, with the declared look_init (interval 4) and the same fixed intervals.
Usage: OMP_NUM_THREADS=1 python scripts/look_cost.py --log PATH [--size 32] [--policies 2] [--theta PATH]"""
import argparse
import dataclasses
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tryandkeep_speech as S  # noqa: E402
from evo_devo_net.devnet import game as G  # noqa: E402
from evo_devo_net.devnet import look as LK  # noqa: E402
from evo_devo_net.devnet import trykeep as TK  # noqa: E402
from evo_devo_net.tasks2 import gsc as M  # noqa: E402

BIAS = {1: -5.0, 4: 0.0, 16: 5.0}


def one(cfg, old, k, p, sc):
    c = dataclasses.replace(cfg, look=int(k > 0))
    sp = G.spec_for(c)
    th = old
    if k:
        rng, sh, h = np.random.default_rng([4850, p]), c.syn_hidden, c.hidden
        W = np.zeros((sh, 2))
        W[:, 0] = sc * rng.standard_normal(sh) / np.sqrt(sh)
        Vm = sc * rng.standard_normal(sh)
        th = np.r_[old, Vm, W.ravel(), [0.0, BIAS[k]], np.zeros(h), [BIAS[k]]]
    net = G.Net(c, p)
    net.develop(th, sp, M.dev_stream(c.T_d, S.DEV_SEED), starts=TK.clip_starts(net, M))
    q = net.cnt
    out = dict(P=sp.P, **S.cost(net), cand=q["offer_fl"] / q["fwd"], held=(q["obs_syn"] + q["pol_syn"]) / q["fwd"],
               fwd_hn_step=q["fwd"] / max(q["calls"], 1) / c.K)
    if k:
        s = LK.stats(net)
        out.update(book=s["lk_fl"] / q["fwd"], looks_per_syn=s["looks"] / max(s["synapses"], 1), looks_per_check=s["looks"] /
                   max(s["checks"], 1), draws_per_call=s["draws"] / max(s["hn_calls"], 1), iv=s["iv"], oiv=s["oiv"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", required=True)
    ap.add_argument("--size", type=int, default=16)
    ap.add_argument("--policies", type=int, default=8)
    ap.add_argument("--theta", default="")
    a = ap.parse_args()
    f = a.size / 16
    cfg = dataclasses.replace(S.cfg_of("gsc"), H=a.size, W=a.size, in_cols=int(8 * f), T_d=int(4000 * f * f))
    log = S.K.Log(a.log)
    pol = range(1 if a.theta else a.policies)
    log.say(f"look_cost gsc {a.size}x{a.size} T_d {cfg.T_d} K {cfg.K} policies {len(pol)} theta {a.theta or 'random'}")
    res = {}
    for k in (0, 1, 4, 16):
        for p in pol:
            sc = 1.0 if a.theta or p < len(pol) / 2 else 3.0
            old = np.load(a.theta) if a.theta else S.theta(p, seed=4242, n1=(len(pol) + 1) // 2)[0]
            res.setdefault(k, []).append(log.unit(f"s{a.size}_{'g' if a.theta else 'p'}{p}_i{k}", lambda: one(cfg, old, k, p, sc)))
    for k, v in res.items():
        g = lambda x: np.array([u[x] for u in v])  # noqa: E731
        q = g("learn_fwd_dev")
        log.say(f"RESULT {a.size}x{a.size} {'interval ' + str(k) if k else 'TRY-AND-KEEP'} P {v[0]['P']}: learn/fwd_dev mean {q.mean():.3f} "
                f"min {q.min():.3f} max {q.max():.3f} | candidates {g('cand').mean():.3f} held {g('held').mean():.3f} rest "
                f"{(q - g('cand') - g('held')).mean():.3f}" + (f" (bookkeeping {g('book').mean():.3f}) | looks/synapse "
                f"{g('looks_per_syn').mean():.2f} looks/check {g('looks_per_check').mean():.3f} draws/HN-call "
                f"{g('draws_per_call').mean():.3f}" if k else "") + f" | N {' '.join(map(str, g('N')))} | E/N {(g('E') / g('N')).mean():.2f}"
                f" E_in/N {(g('E_in') / g('N')).mean():.2f}")


if __name__ == "__main__":
    main()
