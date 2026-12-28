"""CONTROL / diagnosis (validation only, no learning): inswap (random sources + swapped inputs) beat the grown GSC nets by ~0.03
in SCORE_gsc_long.log. Which part does it, and does the game's fixed distance rule for offered partners explain it?
Per final genome and fresh net seed, ridge readout fitted on --fit clips:
  grown    the net as grown
  srconly  random recurrent sources (own weights), inputs untouched
  inonly   input vectors swapped as in inswap, sources untouched
  inswap   both
  wide     same genome, grown again with recurrent candidates offered uniformly from the whole grid (one game constant changed;
           the policy still decides everything). A net of its own: N, E may differ (printed).
  rescale  as grown, recurrent weights scaled to srconly's spectral radius (is it only the radius?)
  samedist random recurrent sources, each at its synapse's original distance (is it only distance?)
READING RULE (written before the run, from the audit): first inswap must beat grown again here. An arm counts as above grown only
if one-sided paired p <= 0.05 / 10 in BOTH genomes. srconly above and samedist, rescale not -> partner distance is the cause.
srconly above and samedist too -> not distance (which partner within a distance). rescale above -> radius. inonly above -> input
placement. 'wide' not above does not clear distance: the genome evolved with local offers and its nets hold other counts.
Usage: OMP_NUM_THREADS=1 python scripts/partner_range_check.py --logs a.log,b.log --out runs/trykeep/RANGE_gsc.log"""
import argparse
import copy
import json
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tryandkeep_score as Q  # noqa: E402
import tryandkeep_speech_ctl as T  # noqa: E402
from evo_devo_net.devnet import game as G  # noqa: E402
from evo_devo_net.tasks2 import gsc as M  # noqa: E402
from evo_devo_net.tasks2 import shd as SH  # noqa: E402

STREAM = 62000                                     # net seeds used nowhere else
ARMS = ("grown", "srconly", "inonly", "inswap", "wide", "rescale", "samedist")


def wide_grow(th, s):
    """Candidates: whole grid instead of the local box, no distance decay. DIVIDE keeps its radius."""
    draw, lam = G.Net._offer_cands, G.OFFER_LAM

    def f(self, i, t):
        R = self.cfg.R
        self.cfg.R = max(self.cfg.H, self.cfg.W)
        try:
            return draw(self, i, t)
        finally:
            self.cfg.R = R
    G.Net._offer_cands, G.OFFER_LAM = f, 1e9
    try:
        return Q.grow(th, s)
    finally:
        G.Net._offer_cands, G.OFFER_LAM = draw, lam


def same_dist(net, k):
    """Every recurrent source replaced by a random other HN at the same Chebyshev distance (kept if there is none)."""
    r, A, kept = np.random.default_rng([4343, k]), np.flatnonzero(net.alive), 0
    for i in A:
        for q in np.flatnonzero(net.src[i] < net.cap):
            d = np.abs(net.pos[A] - net.pos[i]).max(1)
            c = np.setdiff1d(A[d == np.abs(net.pos[net.src[i, q]] - net.pos[i]).max()], np.r_[net.src[i], i])
            if len(c):
                net.src[i, q] = r.choice(c)
            else:
                kept += 1
    return kept


def dist(net):
    A = np.flatnonzero(net.alive)
    d = [np.abs(net.pos[i] - net.pos[j]).max() for i in A for j in net.src[i][net.src[i] < net.cap]]
    return float(np.mean(d)) if d else float("nan")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--logs", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--nets", type=int, default=8)
    p.add_argument("--fit", type=int, default=8000)
    p.add_argument("--n-val", type=int, default=3000)
    a = p.parse_args()
    f, res = open(a.out, "a"), {}

    def say(s):
        print(s, flush=True)
        f.write(s + "\n")
        f.flush()
    say(f"partner_range_check fit {a.fit} n_val {a.n_val} nets {a.nets} | validation only, TEST not read")
    for lg in a.logs.split(","):
        n, th = os.path.basename(lg)[:-4], np.load(lg.replace(".log", "_theta.npy")).astype(np.float64)
        for k in range(a.nets):
            s = STREAM + k
            base = Q.grow(th, s)
            swap = T.arm_net(copy.deepcopy(base), "inswap", k)[0]
            for arm in ARMS:
                net = wide_grow(th, s) if arm == "wide" else copy.deepcopy(base)
                kept = same_dist(net, k) if arm == "samedist" else 0
                if arm == "rescale":
                    x = copy.deepcopy(base)
                    x.src[:] = swap.src
                    net.w *= T.stats(x)["spec_rad"] / T.stats(base)["spec_rad"]
                if arm in ("srconly", "inswap"):
                    net.src[:] = swap.src
                if arm in ("inonly", "inswap"):
                    net.wu[:] = swap.wu
                net.frozen_flag = True
                q, _ = G.shd_query(net)
                v = SH.evaluate_ds(M, q, G.data_seeds(s)[1], False, n_fit=a.fit, n_val=a.n_val)["acc_val"]
                res.setdefault((n, arm), []).append(v)
                say("DATA " + json.dumps(dict(run=n, arm=arm, net=k, acc_val=v, N=net.N, E=net.edges(),
                                              E_in=int((net.wu != 0).sum()), kept=kept, mean_dist=dist(net), rad=T.stats(net)["spec_rad"])))
        g = res[n, "grown"]
        say(f"RANGE {n} grown {np.mean(g):.4f} | " + " | ".join(
            "{} {:.4f} ({:+.4f}, p {:.4f})".format(x, np.mean(res[n, x]), *Q.ttest(res[n, x], g)) for x in ARMS[1:]))
    say("DONE partner_range_check")


if __name__ == "__main__":
    main()
