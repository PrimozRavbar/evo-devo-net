"""--game-gene 1 on a try-and-keep base: switches tk / look / range, iteration-0 identity, costs, several tasks, resume."""
import dataclasses
import json
import os
import sys

import numpy as np
import pytest

from evo_devo_net.devnet import closed as C
from evo_devo_net.devnet import game as G
from evo_devo_net.devnet import gamegene as GG
from evo_devo_net.tasks2 import gsc as GS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.dirname(os.path.abspath(__file__))]
from test_gamegene import _snap  # noqa: E402

DATA = pytest.mark.skipif(not os.path.exists(os.path.join(GS.DIR, "gsc_mel40_test_y.npy")), reason="data missing")


def closed(**kw):
    d = dict(H=12, W=12, T_d=600, K=50, WIN=10, syn_head=1, task="breakout", in_cols=3, in_vec=1, in_layout="group", in_C=1, hidden=8,
             n_seed_out=6, n_val=1, protect_io=1, offer=8, offer_tk=8, tk_every=8)
    return G.Cfg(**{**d, **kw})


def speech(**kw):
    d = dict(H=8, W=8, K=50, T_d=600, hidden=8, syn_head=1, in_vec=1, in_layout="group", in_C=5, in_cols=4, protect_io=1, offer=8,
             offer_tk=8, tk_every=8, task="seqcls", tasks="shd,gsc", sq_fit=60, sq_val=40)
    return G.Cfg(**{**d, **kw})


def genome(gs, seed=1, scale=3.0, **vals):
    """Random try-and-keep policy, genes of the base except vals."""
    th = scale * gs.tk.init(seed)
    q = GG.encode({**GG.base_values(gs.base), **vals})
    return gs.lift(th, q)


def same(a, b):
    assert a.keys() == b.keys()
    for k in a:
        if isinstance(a[k], dict):
            same(a[k], b[k])
        else:
            assert np.array_equal(np.asarray(a[k]), np.asarray(b[k]), equal_nan=isinstance(a[k], float)), k


def play(b, th, gg, seed=77):
    import train_devnet as T
    T._init([b], None, gg)
    try:
        return T._work((th, seed, False, 0))
    finally:
        T._init([b], None, 0)


@pytest.mark.parametrize("look", [0, 1])
@pytest.mark.parametrize("rg", [0, 1])
def test_iteration_0_is_the_base_game_closed_loop(look, rg):
    b = closed(look=look, offer_range=rg)
    gs, sp = GG.GeneSpace(b), G.spec_for(b)
    th = 3 * sp.init(1)
    g = gs.lift(th)
    r_th, c, s = gs.resolve(g, b)
    assert c == b and np.array_equal(r_th, th) and s.P == sp.P and np.array_equal(gs.lift(g), g)
    same(play(b, th, 0), play(b, g, 1))


@DATA
def test_iteration_0_is_the_base_game_seqcls_two_tasks():
    b = speech(look=1, offer_range=1)
    th = 3 * G.spec_for(b).init(1)
    r = play(b, th, 0)
    same(r, play(b, GG.GeneSpace(b).lift(th), 1))
    assert {"acc_val_shd", "acc_val_gsc", "norm_shd"} <= set(r)


def test_other_bases_keep_their_genome():
    b = G.Cfg(H=12, W=12, T_d=250, K=25, WIN=10, syn_head=1, task="iclreg", icl_d=2, icl_k=6, in_cols=3, in_vec=1, gate=1,
              gate_syn=1, in_gate=1, hidden=8)
    gs = GG.GeneSpace(b)
    assert gs.reg is GG.REGISTRY and gs.P == gs.Pt + GG.Q and gs.tk is None and GG.Q == 592
    assert not {"tk", "look", "range"} & {x.name for x in GG.REGISTRY}


@pytest.mark.parametrize("n", [325, 334, 348, 357])
def test_warm_start_sizes(n):
    b = closed(look=1, offer_range=1)
    gs = GG.GeneSpace(b)
    full = 3 * gs.tk.init(4) + 0.01
    th = {325: full[:325], 348: full[:348], 357: full, 334: np.r_[full[:325], full[-9:]]}[n]
    got = gs.resolve(gs.lift(th), b)[0]
    assert len(got) == 357 and np.array_equal(got[:325], full[:325])
    assert np.array_equal(got[325:348], full[325:348] if n in (348, 357) else gs.tk.look_init())
    assert np.array_equal(got[348:], full[-9:] if n in (334, 357) else np.zeros(9))
    with pytest.raises(ValueError):
        gs.lift(full[:-1])


@pytest.mark.parametrize("tk,look,rg", [(1, 1, 1), (1, 1, 0), (1, 0, 1), (1, 0, 0), (0, 1, 1), (0, 0, 0)])
def test_each_switch_plays_exactly_the_game_without_it(tk, look, rg):
    """Switch off = the hand-written Cfg without that game: same result, same cost counters, params of the output are not used."""
    b = closed(look=1, offer_range=1)
    gs = GG.GeneSpace(b)
    g = genome(gs, tk=tk, look=look, range=rg)
    th, c, sp = gs.resolve(g, b)
    want = dataclasses.replace(b, look=look, offer_range=rg) if tk else dataclasses.replace(b, offer=0, offer_tk=0, look=0, offer_range=0)
    assert c == want and sp.P == G.spec_for(want).P == th.size
    r = play(b, g, 1)
    same(r, C.episode_closed(th, G.spec_for(want), want, 77))
    assert ("look" in r) == bool(tk and look) and ("reach" in r) == bool(tk and rg) and ("offer_fl" in r) == bool(tk)
    h = g.copy()                                                         # scramble the params of what is off: nothing changes
    for m, on in (("tk_look", tk and look), ("tk_range", tk and rg), ("tk_offer", tk), ("tk_dop", tk), ("tk_drive", tk), ("offer", 0),
                  ("mi", 0), ("twocomp", 0)):
        if not on:
            h[slice(*gs.off[m])] += 5.0
    same(r, play(b, h, 1))


def test_cost_counts_of_the_switches():
    b = closed(look=1, offer_range=1)
    gs = GG.GeneSpace(b)

    def net(**v):
        th, c, sp = gs.resolve(genome(gs, **v), b)
        n = G.Net(c, 5)
        from evo_devo_net.tasks2 import closedloop as CLP
        C.live(n, CLP.make("breakout", 3), 400, None, 6, th, sp)
        return n, sp
    (a, sa), (n, sn) = net(range=0), net()
    zero = genome(gs)
    zero[slice(*gs.off["tk_range"])] = 0.0
    assert not any(k.startswith("rg_") for k in a.cnt) and n.cnt["rg_fl"] > 0
    th, c, sp = gs.resolve(zero, b)
    from evo_devo_net.tasks2 import closedloop as CLP
    z = G.Net(c, 5)
    C.live(z, CLP.make("breakout", 3), 400, None, 6, th, sp)
    assert z.cnt["pol"] - a.cnt["pol"] == z.cnt["rg_fl"] and z.cnt["obs"] == a.cnt["obs"]     # range at 0 = off, except its cost
    (l0, s0), (p, sp0) = net(look=0, range=0), net(tk=0)
    assert not any(k.startswith("lk_") for k in l0.cnt) and sa.flops - s0.flops == 2 * 8 + 1 + 5
    assert not p.tk and not p.offer and not any(k.startswith(("tk_", "lk_", "rg_", "offer")) for k in p.cnt) and p.cnt["pol"] > 0


@pytest.mark.parametrize("base", [closed, pytest.param(speech, marks=DATA)])
def test_random_games_run_inside_the_framework(base, monkeypatch):
    """Perturbed genes: every decoded game runs, non-game fields stay, and the net changes only inside apply_op / apply_syn."""
    b = base(look=1, offer_range=1, T_d=300)
    gs = GG.GeneSpace(b)
    rng, seen, st = np.random.default_rng(0), set(), {}

    def wrap(name):
        orig = getattr(G.Net, name)

        def f(self, *a, **k):
            if st.get("in"):
                return orig(self, *a, **k)
            if st.get("net") is self:
                old = st["last"]
                assert all(np.array_equal(x, old[key]) for key, x in _snap(self).items()), "changed outside a policy action"
            st["in"] = True
            try:
                return orig(self, *a, **k)
            finally:
                st.update({"in": False, "net": self, "last": _snap(self)})
        monkeypatch.setattr(G.Net, name, f)
    wrap("apply_op"), wrap("apply_syn")
    for j in range(14):
        g = genome(gs, j)
        g[gs.Pt:] += 1.2 * rng.standard_normal(gs.Q)
        c = GG.decode(gs.q(g), b)
        assert c.look <= bool(c.offer_tk) and c.offer_range <= bool(c.offer_tk) and all(getattr(c, k) == getattr(b, k) for k in GG.NOT_GAME)
        if c.offer_tk:
            assert (c.gate, c.gate_syn, c.nm_k, c.signal, c.obs_proj, c.syn_off, c.protect_io) == (0, 0, 0, "none", (), 0, 1)
        r = play(b, g, 1)
        assert np.isfinite(r["score"]) and r["learn"] == r["obs"] + r["pol"] > 0
        seen.add(GG.model_of(c))
    assert len(seen) >= 6 and any(x.startswith("tk") for x in seen) and any(not x.startswith("tk") for x in seen)


@pytest.mark.parametrize("base", [closed, pytest.param(speech, marks=DATA)])
def test_trainer_and_checkpoint_resume(base, tmp_path, monkeypatch):
    """--game-gene 1 --look 1 --offer-range 1 from a P 325 genome: iteration 0 scores the base game; resume = uninterrupted run."""
    import train_devnet as D
    from evo_devo_net.tasks2 import shd as SH
    monkeypatch.setattr(C, "N_TEST", 1)
    monkeypatch.setattr(C, "CLOSED_TEST_SEED", 11)
    monkeypatch.setenv("SEQCLS_ANY_PROTOCOL", "1")
    ev = SH.evaluate_ds                                                  # the real TEST split is not read

    def no_test(ds, q, seed, test=True, n_fit=None, n_val=None, chunk=500):
        r = ev(ds, q, seed, False, 60, 40)
        return dict(r, acc_test=r["acc_val"]) if test else r
    monkeypatch.setattr(SH, "evaluate_ds", no_test)
    b = base(T_d=300, look=1, offer_range=1)
    old = 3 * G.spec_for(dataclasses.replace(b, look=0, offer_range=0)).init(1)
    np.save(tmp_path / "i_theta.npy", old)
    lines = {}

    def go(name, **kw):
        fl = {k: v for k, v in b.dict().items() if v != getattr(G.Cfg(), k)}
        fl.update(iters=2, pairs=2, ga_mu=2, eval_seeds=1, workers=1, seed=0, game_gene=1, init_theta=str(tmp_path / "i_theta.npy"),
                  log=str(tmp_path / f"{name}.log"), save_parents=1, **kw)
        monkeypatch.setattr(sys, "argv", ["x"] + [z for k, v in fl.items() for z in ("--" + k.replace("_", "-"), str(v))])
        D.main()
        lines[name] = open(tmp_path / f"{name}.log").read()
        return np.load(tmp_path / f"{name}_parents/it1.npy"), np.load(tmp_path / f"{name}_theta.npy")
    p, th = go("a")
    conf = json.loads(lines["a"].splitlines()[0][7:])
    assert [x[0] for x in conf["game_gene"]["genes"]][-3:] == ["tk", "look", "range"] and th.size == conf["game_gene"]["P_genome"]
    it0 = [x for x in lines["a"].splitlines() if x.startswith("it 0")][0]
    from evo_devo_net.genome.es import ep_seed
    spec = G.spec_for(b)
    r = play(b, spec.map_theta(old), 0, ep_seed(0, 0, 1000))
    assert f"{r['score']:.4f}" in it0.split("best")[0] and "look intervals" in it0 and "reach mean" in it0
    os.remove(tmp_path / "a_parents/it1.npy")
    p2, th2 = go("a")                                                    # checkpoint after iteration 0: redo iteration 1
    assert "resume from" in lines["a"] and np.array_equal(p, p2) and np.array_equal(th, th2)


# ---------------------------------------------------------------- idle numbers, eligibility
def active_genes(gs, g):
    m, k, out = gs.active(g), gs.Pt, set()
    for x in gs.reg:
        if m[k:k + x.n].any():
            out.add(x.name)
        k += x.n
    return out


ALWAYS_DEAD = {"model", "gate", "gate_syn", "in_gate", "gate_win", "nm_k", "nm_act", "nm_par", "obs_proj_on", "obs_proj", "signal",
               "field_decay", "sel_stab", "wire_lam", "wire_tries", "W_WIRE", "protect_io", "obs_lagL"} | {f"syn_{n}" for n in GG.SYN_NAMES}


def test_idle_numbers_of_the_start_game():
    b = speech(look=1, offer_range=1)
    gs = GG.GeneSpace(b)
    g = genome(gs)
    live = active_genes(gs, g)
    assert {x.name for x in gs.reg} - live == ALWAYS_DEAD | {"lifelong", "motor_temp"}
    p = gs.p_active(g)
    assert p["policy"] == 357 and p["genes"] == sum(x.n for x in gs.reg if x.name in live) and p["total"] < 460
    off = genome(gs, look=0, range=0)
    assert gs.p_active(off)["policy"] == 325 and {"look", "range", "tk"} <= active_genes(gs, off)
    plain = genome(gs, tk=0)
    live = active_genes(gs, plain)
    assert {"model", "gate", "gate_syn", "nm_k", "signal", "sel_stab", "syn_corr", "tk"} <= live and not {"look", "range", "M", "nm_par"} & live
    nm = genome(gs, tk=0, nm_k=2, obs_proj_on=1)
    m = gs.active(nm)[gs.Pt:]
    k = {x.name: sum(y.n for y in gs.reg[:i]) for i, x in enumerate(gs.reg)}
    assert m[k["nm_par"]:k["nm_par"] + G.NM_P].sum() == 2 + 4 * 4 + 2 + 2 and m[k["obs_proj"]:].sum() >= 16 * 25


@pytest.mark.parametrize("vals", [{}, dict(look=0), dict(tk=0), dict(tk=0, gate=1, model="mi"), dict(tk=0, nm_k=1)])
def test_scrambling_idle_numbers_changes_nothing(vals):
    b = closed(look=1, offer_range=1)
    gs = GG.GeneSpace(b)
    g = genome(gs, **vals)
    m = gs.active(g)
    r = play(b, g, 1)
    for s in range(3):
        h = g.copy()
        h[~m] += 2.0 * np.random.default_rng(s).standard_normal((~m).sum())
        got = play(b, h, 1)
        same(r, got)


def test_children_differ_only_in_active_numbers():
    from evo_devo_net.genome.es import EliteGA
    b = closed(look=1, offer_range=1)
    gs = GG.GeneSpace(b)
    a, c = genome(gs), genome(gs, tk=0)
    es, old = [EliteGA(a, gs.sigma_vec(0.05, 0.3), 2, 4, 0, f) for f in (gs.active, None)]
    es.parents = old.parents = [a, c]
    x, y = es.ask(0), old.ask(0)
    for j, p in ((2, a), (3, a), (4, c), (5, c)):
        m = gs.active(p)
        assert np.array_equal(x[j][m], y[j][m]) and np.array_equal(x[j][~m], p[~m]) and (x[j][m] != p[m]).all()
    assert es.flops() < old.flops() and es.n_active == max(gs.active(p).sum() for p in (a, c))


def test_eligibility_ranks_below_and_is_per_task():
    sc = np.array([0.5, 0.9, 0.1, 0.7])
    s = GG.eligible_scores(sc, [1.0, 2.0, 1.99, 5.0], 2.0)
    assert np.argsort(-s).tolist() == [0, 2, 1, 3] and GG.eligible_scores(sc, [9] * 4, 0.0) is sc
    r = [dict(learn=3.0, fwd_dev=4.0, learn_by_task=dict(a=(1.0, 3.5), b=(2.0, 0.5))), dict(learn=1.0, fwd_dev=4.0, learn_by_task=dict(a=(1.0, 3.0), b=(0.0, 1.0)))]
    assert GG.worst_ratio(r) == pytest.approx(2.0 / 1.5) and GG.worst_ratio([dict(learn=3.0, fwd_dev=4.0), dict(learn=1.0, fwd_dev=4.0)]) == 0.5


def test_trainer_applies_the_limit(tmp_path, monkeypatch):
    """Limit between the ratios of the genomes: the best score is not selected if its cost is above it."""
    import train_devnet as D
    monkeypatch.setattr(C, "N_TEST", 1)
    monkeypatch.setattr(C, "CLOSED_TEST_SEED", 11)
    b = closed(T_d=300, look=1, offer_range=1)
    np.save(tmp_path / "i_theta.npy", 3 * G.spec_for(b).init(1))
    real = GG.worst_ratio
    calls = []

    def ratio(rs):                                                       # children cost 3, parents 1
        calls.append(real(rs))
        return 1.0 if len(calls) == 1 else 3.0
    monkeypatch.setattr(D.GGM, "worst_ratio", ratio)
    fl = {k: v for k, v in b.dict().items() if v != getattr(G.Cfg(), k)}
    fl.update(iters=1, pairs=2, ga_mu=1, eval_seeds=1, workers=1, seed=0, game_gene=1, init_theta=str(tmp_path / "i_theta.npy"),
              log=str(tmp_path / "a.log"))
    monkeypatch.setattr(sys, "argv", ["x"] + [z for k, v in fl.items() for z in ("--" + k.replace("_", "-"), str(v))])
    D.main()
    t = open(tmp_path / "a.log").read()
    assert json.loads(t.splitlines()[0][7:])["max_learn"] == 2.0 and "ineligible (learn/fwd_dev >= 2 on a task) 4/5 genomes, parents 0/1" in t
    gs = GG.GeneSpace(b)
    assert np.array_equal(np.load(tmp_path / "a_theta.npy"), gs.lift(np.load(tmp_path / "i_theta.npy"))) and all(0 < x < 50 for x in calls)
