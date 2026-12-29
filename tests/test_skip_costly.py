"""--skip-costly: genomes over the cost limit stop early, the others give the results of a full evaluation."""
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import train_devnet as T
from evo_devo_net.devnet import game as G
from evo_devo_net.devnet import gamegene as GG

TS = "l96_40_8,l96_40_10,l96_20_8,gsc_g1,gsc_g2"
COST = {0: [9, 9, 9, 9, 9], 1: [1] * 5, 2: [5, 0, 0, 0, 0], 3: [1, 1, 5, 1, 1], 4: [1.99] * 5}


def fake(job):
    j, m = job[0], TS.split(",").index(job[4])
    o = dict(learn=float(COST[j][m]), fwd_dev=2.0, fwd_plain=1.0, N=10 * j + m, E=1, clip_fwd=0.0)
    return (j + m / 10, 0.0, o, None, None), 0


def test_skip(monkeypatch):
    monkeypatch.setattr(T, "_work", fake)
    cfg = G.Cfg(task="xtask", xtasks=TS, xt_rank=1, sq_fit=600, sq_val=300)
    with ProcessPoolExecutor(2) as p:
        jobs = [(j, 0, False, 0) for j in COST]
        a, b = T.run(p, jobs, cfg, 2.0), T.run(p, jobs, cfg)
    n = [len(r["members"]) for r in a]
    assert n[0] == n[1] == n[4] == 5 and n[2] == 1 and 3 <= n[3] <= 5
    for j in (0, 1, 4):
        assert a[j] == b[j]
    assert [GG.worst_ratio([r]) >= 2 for r in a] == [GG.worst_ratio([r]) >= 2 for r in b] == [True, False, True, True, False]


def test_ranks_with_few_eligible_genomes():
    def pop(cost):
        return [dict(learn_by_task={"l96_40_8": (c, 1.0)}, members=["l96_40_8"], raw_l96_40_8=float(j)) for j, c in enumerate(cost)]
    for cost, best in (((9, 1, 9), 1), ((1, 9, 1), 2), ((1, 1, 1), 2)):
        sc = GG.eligible_scores(T.eligible_ranks(pop(cost), 2.0), cost, 2.0)
        assert np.isfinite(sc).all() and np.argsort(-sc, kind="stable")[0] == best
    assert np.isfinite(T.eligible_ranks(pop((9, 9)), 2.0)).all()


def test_fan_out_counts_after_deaths():
    from test_cands_evolve import grown
    net = grown()[0]
    assert net.cnt["ops"][G.DIE] > 0
    assert np.array_equal(net.fo[net.alive], np.bincount(net.src[net.src < net.cap], minlength=net.cap)[net.alive])
