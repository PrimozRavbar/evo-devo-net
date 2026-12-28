"""Diagnosis, no learning, no scores used for any choice: how often does development connect sensors to motors on Waterworld?
The 24 random policies of scripts/tryandkeep_ww.py, each grown --nets times with (local) today's offer rule and (wide) offers
uniform over the whole grid (partner_range_check.wide_grow: one game constant, the policy decides everything else). Logged per
net: motors reached from the input, N, E, learn/fwd_dev.
Usage: OMP_NUM_THREADS=1 python scripts/ww_reach_check.py --out runs/trykeep/RANGE_ww_reach.log"""
import argparse
import json
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import partner_range_check as R  # noqa: E402
import tryandkeep_ww as W  # noqa: E402

STREAM = 64000                                     # net seeds used nowhere else


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--nets", type=int, default=3)
    p.add_argument("--pols", type=int, default=W.N_POL)
    a = p.parse_args()
    f, res = open(a.out, "a"), {"local": [], "wide": []}

    def say(s):
        print(s, flush=True)
        f.write(s + "\n")
        f.flush()
    R.Q.grow = W.grow                              # wide_grow grows through this
    for q in range(a.pols):
        for k in range(a.nets):
            for arm, g in (("local", W.grow), ("wide", R.wide_grow)):
                net = g(W.theta(q), STREAM + k)
                x = W.paths(net)
                c = W.S.cost(net)
                res[arm].append((q, x["reached"], x["motors"], c["N"], c["E"], c["learn_fwd_dev"]))
                say("DATA " + json.dumps(dict(policy=q, net=k, arm=arm, reached=int(x["reached"]), motors=int(x["motors"]),
                                              N=int(c["N"]), E=int(c["E"]), learn_fwd_dev=c["learn_fwd_dev"])))
    for arm, v in res.items():
        v = np.array(v, float)
        some = [bool((v[v[:, 0] == q, 1] > 0).any()) for q in range(a.pols)]
        say(f"RANGE_WW {arm}: motors reached {v[:, 1].sum():.0f}/{v[:, 2].sum():.0f} | nets with a path {(v[:, 1] > 0).sum()}/{len(v)} "
            f"| policies with a path in any net {sum(some)}/{a.pols} | mean N {v[:, 3].mean():.0f} E {v[:, 4].mean():.0f} "
            f"learn/fwd_dev mean {v[:, 5].mean():.2f} max {v[:, 5].max():.2f}")
    say("DONE ww_reach_check")


if __name__ == "__main__":
    main()
