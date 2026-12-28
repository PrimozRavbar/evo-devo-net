"""devnet/paths.py: depth statistics and the LAYERSWAP arm (CONTROL)."""
import dataclasses
import os
import sys

import numpy as np
import pytest

pytest.importorskip("pettingzoo.sisl")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
import tryandkeep_ww_info as W  # noqa: E402
from evo_devo_net.devnet import closed as C  # noqa: E402
from evo_devo_net.devnet import game as G  # noqa: E402
from evo_devo_net.devnet.paths import depths, edges, layerswap, path_stats  # noqa: E402


def random_net(seed, n=90, k=3):
    """A net with n HNs, random in-synapses (sparse, so that depths vary) and input vectors in the input region."""
    net = G.Net(dataclasses.replace(W.CFG), seed)
    rng = np.random.default_rng(seed)
    free = [(y, x) for y in range(16) for x in range(16) if net.occ[y, x] < 0]
    for q in rng.permutation(len(free))[:n - net.N]:
        net._new(*free[q], t=0)
    A = np.flatnonzero(net.alive)
    net.src[:], net.w[:] = net.cap, 0.0
    for i in A:
        m = int(rng.integers(0, k + 1))
        net.src[i, rng.choice(net.cfg.FI, m, replace=False)] = rng.choice(A[A != i], m, replace=False)
    net.w[net.src < net.cap] = rng.standard_normal(int((net.src < net.cap).sum()))
    return net, C.motor_groups(net, 2)[0]


def brute(net, motors):
    """d_in, d_out by Floyd-Warshall."""
    n = net.cap
    D = np.full((n, n), np.inf)
    np.fill_diagonal(D, 0)
    t, _, s = edges(net)
    D[s, t] = np.minimum(D[s, t], 1)
    for q in range(n):
        D = np.minimum(D, D[:, q:q + 1] + D[q:q + 1])
    I = np.flatnonzero(net.alive & (net.wu != 0).any(1))
    return D[I].min(0), D[:, motors].min(1), D, I


@pytest.mark.parametrize("seed", range(4))
def test_depths_and_stats_match_brute_force(seed):
    net, m = random_net(seed)
    di, do = depths(net, m)
    bi, bo, D, I = brute(net, m)
    A = net.alive
    assert np.array_equal(di[A], bi[A]) and np.array_equal(do[A], bo[A])
    p = path_stats(net, m)
    ch = [set(np.nonzero(net.wu[I[np.isfinite(D[I, j])]])[1]) for j in m]
    assert p["reached"] == np.isfinite(bi[m]).sum() and p["ch_per_motor"] == np.mean([len(c) for c in ch])
    assert p["ch_used"] == len(set().union(*ch)) and np.isclose(p["io_depth"], bi[m][np.isfinite(bi[m])].mean())


@pytest.mark.parametrize("seed", range(6))
def test_layerswap_keeps_what_it_claims(seed):
    g, m = random_net(seed)
    n, _ = random_net(seed)
    st = layerswap(n, m, 3)
    di, do = depths(g, m)
    assert all(np.array_equal(a, b) for a, b in zip(depths(n, m), (di, do)))          # both depths of EVERY HN
    a, b = path_stats(g, m), path_stats(n, m)
    assert a["reached"] == b["reached"] and a["io_depth"] == b["io_depth"] or np.isnan(a["io_depth"])
    assert np.array_equal(g.w, n.w) and np.array_equal(g.src < g.cap, n.src < n.cap)  # weights stay on their reader's slot
    t, _, s = edges(g)
    t2, _, s2 = edges(n)
    assert np.array_equal(t, t2) and np.array_equal(np.bincount(s, minlength=g.cap), np.bincount(s2, minlength=g.cap))
    assert np.array_equal(di[s], di[s2])                                               # every source traded at its own depth
    assert (t2 != s2).all() and len(set(zip(t2, s2))) == len(t2) and n.alive[s2].all()
    I = np.flatnonzero((g.wu != 0).any(1) & g.alive)
    assert np.array_equal(I, np.flatnonzero((n.wu != 0).any(1) & n.alive))
    for d in np.unique(do[I]):                                                         # vectors permuted within a depth
        q = I[do[I] == d]
        assert sorted(map(tuple, g.wu[q])) == sorted(map(tuple, n.wu[q]))
    assert st["ls_edges_same"] == (s == s2).sum() < 0.8 * len(s) and st["ls_vec"] == len(I)
    assert st["ls_vec_same"] < len(I)
    n2, _ = random_net(seed)
    layerswap(n2, m, 4)
    assert not np.array_equal(n2.src, n.src)
