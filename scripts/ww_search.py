"""Wide random search on Waterworld, TRY-AND-KEEP game (docs/ww_tryandkeep_screen.md, WIDE SEARCH). No learning, TEST not read.
1. --pols random policies (half init scale 1, half scale 3; fresh theta seed), each grown SEL[0] times and scored on SEL[1]
   episodes per net. Ranked by mean return, nothing else.
2. The top 8 are grown NEW[0] times on fresh seeds, NEW[1] episodes each, and compared on the same episodes with STILL (the
   undeveloped seed net: zero thrust) and with their own zeroed input. One-sided paired tests over nets, limit 0.05 / 8.
Usage: OMP_NUM_THREADS=1 python scripts/ww_search.py --log runs/trykeep/RANGE_ww_search.log --export runs/trykeep/ww_search_top8.npz"""
import argparse
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tryandkeep_ww as W  # noqa: E402
from tryandkeep_score import ttest  # noqa: E402

SEL, NEW, TOP = (6, 3), (20, 5), 8
SEL_STREAM, NEW_STREAM, THETA_SEED = 990_021, 990_022, 990_023          # used nowhere else


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--log", required=True)
    p.add_argument("--export", required=True)
    p.add_argument("--pols", type=int, default=300)
    p.add_argument("--quick", action="store_true", help="smoke: 1 net, 1 episode")
    a = p.parse_args()
    sel, new = ((1, 1), (2, 1)) if a.quick else (SEL, NEW)
    log, th = W.S.K.Log(a.log), lambda q: W.theta(q, THETA_SEED, a.pols // 2)
    log.say(f"ww_search {a.pols} policies, select {sel}, confirm {new} | TEST not read")

    def one(q):
        u = W.unit(th(q), W.seeds(SEL_STREAM, sel[0]), sel[1], blind=False)
        return dict(m=float(np.mean(u["ret"])), nets=np.mean(u["ret"], 1).tolist(), reached=[int(x) for x in u["reached"]], N=u["N"])
    m = np.array([log.unit(f"p{q}", lambda: one(q))["m"] for q in range(a.pols)])
    top = np.argsort(-m, kind="stable")[:TOP]
    log.say(f"selection: median {np.median(m):+.2f}, best {np.round(m[top], 1).tolist()}, above +21.9: {(m > 21.9).sum()}/{a.pols}")
    np.savez(a.export, parents=np.array([th(q) for q in top]), policy=top, ret=m[top])
    sds = W.seeds(NEW_STREAM, new[0])
    still = np.array(log.unit("still", lambda: dict(r=[float(np.mean(W.play(W.G.Net(W.CFG, s), s, new[1]))) for s in sds]))["r"])
    log.say(f"STILL (undeveloped seed net): {still.mean():+.2f}")
    win, sight, lim = 0, 0, 0.05 / TOP
    for q in top:
        u = log.unit(f"new_p{q}", lambda: W.unit(th(q), sds, new[1]))
        r, z = np.mean(u["ret"], 1), np.mean(u["zeroed"], 1)
        (g, pg), (d, pd) = ttest(r, still), ttest(r, z)
        ok, se = g > 0 and pg <= lim, d > 0 and pd <= lim
        win, sight = win + ok, sight + (ok and se)
        log.say(f"  policy {q}: selection {m[q]:+.2f} | fresh {r.mean():+.2f} - still {g:+.2f} p {pg:.4f} beats still: {ok} | - zeroed "
                f"{d:+.2f} p {pd:.4f} uses input: {se} | motors reached {sum(u['reached'])}/{sum(u['motors'])} learn/fwd_dev max "
                f"{max(u['learn_fwd_dev']):.2f}")
    log.say(f"DONE ww_search: {win}/{TOP} beat holding still, {sight}/{TOP} of them also use their input")


if __name__ == "__main__":
    main()
