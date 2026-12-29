"""--offer-range 2 (candidate kinds, global reach), its genes, and the chaotic tasks."""
import dataclasses

import numpy as np

from evo_devo_net.devnet import game as G
from evo_devo_net.devnet import gamegene as GG
from evo_devo_net.devnet import reach as RG
from evo_devo_net.devnet import xtask as XE

BASE = G.Cfg(task="xtask", xtasks="l96_20_8,gsc_g1", xt_rank=1, sq_fit=600, sq_val=300, H=16, W=16, T_d=1000, K=250, hidden=8, syn_head=1,
             in_vec=1, in_layout="space", in_C=5, in_cols=8, protect_io=1, offer=8, offer_tk=32, tk_every=32, look=1, offer_range=2)


def grown(kind=None, z=0.0, seed=3):
    c = XE.member_cfg(BASE, "l96_20_8")
    sp = G.spec_for(c)
    th = sp.init(1)
    k = th.size - 6 * (c.hidden + 1)
    th[k:] = 0
    th[-6] = z
    if kind is not None:
        th[-5 + kind] = 30.0
    net = G.Net(c, seed)
    from evo_devo_net.tasks2 import chaos as H
    net.develop(th, sp, H.dev_stream(c.task, c.T_d, 5), starts=np.arange(c.T_d) % 100 == 0)
    return net, sp, th


def test_kinds_follow_the_shares():
    net, _, _ = grown()
    k = net.cnt["rg_kind"]
    assert (k[:3] > 0).all()                                # input: only cut or empty channels are offered
    for q in (0, 2):
        k = grown(q)[0].cnt["rg_kind"]
        assert k[q] > 0 and k.sum() == k[q]


def test_candidates_are_valid_and_global_reaches_far():
    net, _, _ = grown()
    far = 0
    for q in range(5):
        for i in np.flatnonzero(net.alive)[:60]:
            c, tries, fl = RG.kinds_draw(net, int(i), 5000 + q, 2.0, np.eye(5)[q] if q != 4 else np.array([0, 0, .5, 0, .5]))
            js = [j for kd, j, _ in c if kd == 0]
            assert len(set(js)) == len(js) and i not in js and net.alive[js].all() and not set(js) & set(net.src[i].tolist())
            assert len(c) <= 8 and tries <= 32 and fl > 0
            d = [d for kd, _, d in c if kd == 0]
            assert q != 0 or not d or max(d) <= 2
            far = max([far] + d) if q == 2 else far
            if q == 3:
                own = net.src[i][net.src[i] < net.cap]
                assert set(js) <= set(net.src[own].ravel().tolist())
    assert far > 6


def test_reach_goes_to_the_whole_grid():
    net = G.Net(XE.member_cfg(dataclasses.replace(BASE, H=64, W=64), "l96_20_8"), 1)
    ln = RG.length(np.array([-9.0, 0.0, 9.0]), net)
    assert np.allclose(ln, [1, 4, 64], atol=1e-3)


def test_genes_start_at_the_base_game_and_change_size():
    gs = GG.GeneSpace(BASE)
    th0 = G.spec_for(dataclasses.replace(BASE, offer_range=1)).init(2)            # a genome of the older game
    g = gs.lift(th0)
    th, c, sp = gs.resolve(g, BASE)
    assert c == BASE and th.size == sp.P and np.array_equal(sp.map_theta(th0), th)
    v = GG.base_values(BASE)
    v.update(size=4, T_d_mult=4.0, offer_tries=16, tk_every=8, M=4)
    th, c, sp = gs.resolve(np.concatenate([g[:gs.Pt], GG.encode(v)]), BASE)
    assert (c.H, c.W, c.T_d, c.offer_tries, c.tk_every, c.offer) == (64, 64, 4000, 16, 8, 4) and c.in_cols == 32
    m = gs.active(g)
    assert m[-gs.Q:].sum() > 60


def test_episode_scores_and_is_reproducible():
    gs = GG.GeneSpace(BASE)
    th, c, sp = gs.resolve(gs.lift(G.spec_for(BASE).init(4)), BASE)
    a, b = (XE.episode_xtask(th, sp, c, 11) for _ in range(2))
    assert a["raw_l96_20_8"] == b["raw_l96_20_8"] > 0 and a["learn"] == b["learn"] and np.isfinite(a["raw_gsc_g1"])


def test_ridge_learns_the_map_with_a_big_random_net():
    from evo_devo_net.tasks2 import chaos as H
    r = np.random.default_rng(0)
    D, N = 20, 600
    site = np.arange(N) * D // N
    B = np.zeros((N, D))
    for q in range(-2, 3):
        B[np.arange(N), (site + q) % D] = r.uniform(-1, 1, N)
    b = r.uniform(-1, 1, N)
    s = H.score(lambda B_: lambda u: np.tanh(u @ B.T + b), N, "l96_20_8", False)
    assert s["val"] > 0.3


def test_dual_and_primal_ridge_agree(monkeypatch):
    from evo_devo_net.tasks2 import chaos as H
    r = np.random.default_rng(0)
    N, B, b = 500, r.uniform(-1, 1, (500, 20)), r.uniform(-1, 1, 500)
    mk = lambda B_: lambda u: np.tanh(u @ B.T + b)  # noqa: E731
    monkeypatch.setattr(H, "ALPHAS", (1e-4,))
    monkeypatch.setattr(H, "HOR_ES", 60)
    out = []
    for T in (501, 500):                                    # N + 1 = 501: primal, then dual with one step less
        monkeypatch.setattr(H, "FIT_ES", T)
        out.append(H.score(mk, N, "l96_20_8", False)["val"])
    assert out[0] > 0 and abs(out[0] - out[1]) <= 0.1 * out[0] + 1e-9
