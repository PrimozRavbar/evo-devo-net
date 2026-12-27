"""--game-gene: registry decode, superset theta extraction, it-0 identity with the base game (CLGRP
on charlm), decoded games play the unchanged game code, framework (writes only via policy actions),
game-rule masks (obs / syn features, ops)."""
import os
import sys

import numpy as np
import pytest

from evo_devo_net.devnet import game as G
from evo_devo_net.devnet import gamegene as GG
from evo_devo_net.devnet.policy import DIVIDE, EDIT_W, WIRE

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLGRP_TH = os.path.join(ROOT, "runs/devnet/CLGRP_charlm_screen_s0_theta.npy")
CLGRP = dict(H=16, W=16, R=4, FI=16, K=100, T_d=2000, WIN=10, in_cols=16, IN0=0.5, W_WIRE=1.0, DW=0.5,
             WMAX=2.0, hidden=8, syn_head=1, syn_hidden=4, gate=1, gate_syn=1, in_vec=1, in_gate=1,
             in_layout="group", in_C=5, task="charlm")
KEYS = ("alive", "pos", "occ", "a", "b", "wu", "src", "w", "fo", "birth", "gt", "gtu", "tg", "tgu", "gm",
        "tct", "rr")


def icl_base(**kw):
    d = dict(H=12, W=12, T_d=250, K=25, WIN=10, syn_head=1, task="iclreg", icl_d=2, icl_k=6, in_cols=3,
             in_vec=1, gate=1, gate_syn=1, in_gate=1, hidden=8)
    d.update(kw)
    return G.Cfg(**d)


def rand_genome(gs, seed, scale=1.0):
    rng = np.random.default_rng(seed)
    th = gs.lift(3 * gs.sb.init(seed))
    th[gs.Pt:] = gs.q0 + scale * rng.standard_normal(GG.Q)
    return th


def test_q0_decodes_to_clgrp():
    b = G.Cfg(**CLGRP)
    gs = GG.GeneSpace(b)
    c = GG.decode(gs.q0, b)
    assert c == b
    for k, v in dict(FI=16, R=4, K=100, WIN=10, WMAX=2.0, IN0=0.5, gate_syn=1, in_gate=1, mi=0,
                     twocomp=0, offer=0, obs_off=0, syn_off=0, op_off=0).items():
        assert getattr(c, k) == v, k
    assert gs.Pb == 321                                      # CLGRP s0 theta size
    th = np.load(CLGRP_TH)
    g = gs.lift(th)
    assert g.size == gs.P and np.array_equal(gs.extract(g, c)[0], th)


@pytest.mark.parametrize("q_scale", [1.0, 3.0])
def test_decode_never_touches_non_game_fields(q_scale):
    b = G.Cfg(**CLGRP)
    gs = GG.GeneSpace(b)
    rng = np.random.default_rng(1)
    seen = set()
    for _ in range(400):
        c = GG.decode(gs.q0 + q_scale * rng.standard_normal(GG.Q), b)
        assert all(getattr(c, k) == getattr(b, k) for k in GG.NOT_GAME)
        assert not (c.op_off & 1)                            # NOOP never disabled
        assert c.in_gate <= c.gate_syn and (c.offer in (0, 8, 16, 32))
        seen.add((GG.model_of(c)[:5], c.FI, c.R))
    assert {"plain", "mi", "twoco", "offer"} <= {m for m, _, _ in seen}
    assert {8, 128} <= {f for _, f, _ in seen} and 16 in {r for _, _, r in seen}   # R full = 16


def test_extract_all_heads():
    """Every model x gate x gate_syn x in_gate: the extracted theta has the decoded game's P and is
    an index selection of the genome (no new values)."""
    b = icl_base()
    gs = GG.GeneSpace(b)
    g = rand_genome(gs, 3)
    for model in ("plain", "mi", "twocomp", "offer"):
        for gate in (0, 1):
            for gsy in (0, 1):
                for ig in (0, gsy):
                    v = GG.base_values(b)
                    v.update(model=model, gate=gate, gate_syn=gsy, in_gate=ig)
                    c = GG.decode(GG.encode(v), b)
                    th, sp = gs.extract(g, c)
                    assert th.size == sp.P == G.spec_for(c).P
                    assert np.isin(th, g).all()


def test_it0_identity_charlm():
    """The q0 genome (lifted CLGRP s0 theta) plays exactly the CLGRP game: identical results to the plain
    path on charlm (T_d reduced for speed; the identity is exact for any T_d)."""
    sys.path.insert(0, ROOT)
    import train_devnet as T
    b = G.Cfg(**{**CLGRP, "T_d": 400})
    th = np.load(CLGRP_TH)
    T._init([b], None, 0)
    r0 = T._work((th, 12345, False, 0))
    T._init([b], None, 1)
    r1 = T._work((T._C["gg"].lift(th), 12345, False, 0))
    T._init([b], None, 0)
    assert r0.keys() == r1.keys()
    for k in r0:
        assert r0[k] == r1[k] or (isinstance(r0[k], float) and np.isnan(r0[k]) and np.isnan(r1[k])), k


def test_decoded_games_play_unchanged_game_code():
    """Random decoded games run, and the gene path equals playing the decoded Cfg with the extracted
    theta directly (the gene only picks the game; counters / flops are the game code's own)."""
    sys.path.insert(0, ROOT)
    import train_devnet as T
    b = icl_base()
    T._init([b], None, 1)
    gs = T._C["gg"]
    for seed in range(6):
        g = rand_genome(gs, 10 + seed, scale=1.5)
        r1 = T._work((g, 777, False, 0))
        th, c, sp = gs.resolve(g, b)
        r0 = G.episode_icl(th, sp, c, 777)
        for k in ("score", "N", "E", "fwd_dev", "obs", "pol", "learn", "calls", "fwd", "readout"):
            assert r0[k] == r1[k], (seed, k)
    T._init([b], None, 0)


def _snap(n):
    return {k: getattr(n, k).copy() for k in KEYS if hasattr(n, k)}


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_framework_writes_only_inside_policy_actions(seed):
    """In decoded games every change of the net happens inside apply_op / apply_syn (policy actions)."""
    b = icl_base()
    gs = GG.GeneSpace(b)
    th, c, sp = gs.resolve(rand_genome(gs, 20 + seed, scale=1.5), b)
    n = G.Net(c, 5)
    st = {"in": None, "last": _snap(n)}

    def same(a, bb):
        return all(np.array_equal(a[k], bb[k]) for k in a)

    for name in ("apply_op", "apply_syn"):
        orig = getattr(n, name)

        def f(*a, _o=orig, _n=name, **k):
            if st["in"] is not None:
                return _o(*a, **k)
            assert same(st["last"], _snap(n)), f"changed outside writers before {_n}"
            st["in"] = _n
            try:
                return _o(*a, **k)
            finally:
                st["in"] = None
                st["last"] = _snap(n)
        setattr(n, name, f)

    def hook(net, t, ncall):
        assert same(st["last"], _snap(net)), f"changed outside writers at t={t}"

    from evo_devo_net.tasks2 import icl as I
    n.develop(th, sp, I.dev_stream(c.T_d, 5, b.icl_d, b.icl_k), hook=hook)


def test_masks():
    b = icl_base(T_d=400)
    gs = GG.GeneSpace(b)
    g = rand_genome(gs, 1, scale=0.0)
    v = GG.base_values(b)
    v.update(op_DIVIDE=0, op_EDIT_W=0, op_CUT=0, **{f"obs_{x}": 0 for x in GG.OBS_NAMES[:4]})
    c = GG.decode(GG.encode(v), b)
    assert c.op_off == (1 << DIVIDE) | (1 << EDIT_W) | (1 << 3) and c.obs_off == 0xF
    th, sp = gs.extract(g, c)
    seen = []
    orig = sp.act

    def act(theta, obs, *a, **k):
        seen.append(obs.copy())
        return orig(theta, obs, *a, **k)
    sp.act = act
    from evo_devo_net.tasks2 import icl as I
    n = G.Net(c, 5)
    n.develop(th, sp, I.dev_stream(c.T_d, 5, b.icl_d, b.icl_k))
    ops = n.cnt["ops"]
    assert ops[DIVIDE] == 0 and ops[8] == 0 and ops[3] == 0 and n.cnt["syn_ops"][1] == 0
    assert ops[WIRE] > 0
    o = np.concatenate(seen)
    assert np.all(o[:, :4] == 0) and np.any(o[:, 8:] != 0)


def test_genome_sigma_and_lift(tmp_path):
    b = G.Cfg(**CLGRP)
    gs = GG.GeneSpace(b)
    s = gs.sigma_vec(0.15, 0.3)
    vec = np.concatenate([np.full(x.n, x.kind == "vec") for x in GG.REGISTRY])
    assert s.size == gs.P and np.all(s[:gs.Pt] == 0.15)
    assert np.all(s[gs.Pt:][vec] == 0.15) and np.all(s[gs.Pt:][~vec] == 0.3) and vec.sum() == G.NM_P + G.OBS_DIM * (G.OBS_DIM + G.BANK_X)
    th = np.load(CLGRP_TH)
    p = str(tmp_path / "g_theta.npy")
    np.save(p, gs.lift(th))
    assert np.array_equal(GG.load_genome(p, gs), gs.lift(th))
    with pytest.raises(ValueError):
        gs.lift(th[:-1])


def _charlm_base(**kw):
    return G.Cfg(**{**CLGRP, "T_d": 300, **kw})


def _with(gs, b, g, **vals):
    v = GG.base_values(b)
    v.update(vals)
    g = g.copy()
    g[gs.Pt:] = GG.encode(v)
    return g


def test_evolved_neuron_k1_init_equals_plain_neuron():
    """nm_k = 1 with nm_init() (plain leaky tanh) plays the same game as the twocomp-headed plain
    neuron at init (tc_init: no c tags), up to float round-off."""
    sys.path.insert(0, ROOT)
    import train_devnet as T
    b = _charlm_base()
    T._init([b], None, 1)
    gs = T._C["gg"]
    g = gs.lift(np.load(CLGRP_TH))
    r_tc = T._work((_with(gs, b, g, model="twocomp"), 99, False, 0))
    r_nm = T._work((_with(gs, b, g, nm_k=1), 99, False, 0))
    T._init([b], None, 0)
    assert r_tc["N"] == r_nm["N"] and r_tc["E"] == r_nm["E"]
    assert abs(r_tc["score"] - r_nm["score"]) < 1e-6


def test_obs_proj_identity_init():
    sys.path.insert(0, ROOT)
    import train_devnet as T
    b = _charlm_base()
    T._init([b], None, 1)
    gs = T._C["gg"]
    g = gs.lift(np.load(CLGRP_TH))
    r0 = T._work((g, 99, False, 0))
    r1 = T._work((_with(gs, b, g, obs_proj_on=1), 99, False, 0))
    T._init([b], None, 0)
    assert r0["N"] == r1["N"] and r0["E"] == r1["E"] and abs(r0["score"] - r1["score"]) < 1e-9
    assert r1["obs"] > r0["obs"]                             # projection counted as observation cost


@pytest.mark.parametrize("k", [2, 4])
def test_evolved_neuron_framework_and_readout(k):
    """Random evolved neuron / message / obs functions: development writes the net only inside
    apply_op / apply_syn; the frozen net returns all k state channels."""
    b = _charlm_base()
    gs = GG.GeneSpace(b)
    rng = np.random.default_rng(k)
    g = _with(gs, b, gs.lift(np.load(CLGRP_TH)), nm_k=k, obs_proj_on=1,
              nm_par=G.nm_init() + 0.3 * rng.standard_normal(G.NM_P),
              obs_proj=GG.REGISTRY[[x.name for x in GG.REGISTRY].index("obs_proj")].choices
              + 0.1 * rng.standard_normal(G.OBS_DIM * (G.OBS_DIM + G.BANK_X)))
    th, c, sp = gs.resolve(g, b)
    assert c.nm_k == k and c.twocomp == 1 and len(c.obs_proj) > 0
    n = G.Net(c, 5)
    st = {"in": None, "last": _snap(n)}

    def same(a, bb):
        return all(np.array_equal(a[x], bb[x]) for x in a)

    for name in ("apply_op", "apply_syn"):
        orig = getattr(n, name)

        def f(*a, _o=orig, _n=name, **kw):
            if st["in"] is not None:
                return _o(*a, **kw)
            assert same(st["last"], _snap(n)), f"changed outside writers before {_n}"
            st["in"] = _n
            try:
                return _o(*a, **kw)
            finally:
                st["in"] = None
                st["last"] = _snap(n)
        setattr(n, name, f)

    def hook(net, t, ncall):
        assert same(st["last"], _snap(net)), f"changed outside writers at t={t}"

    from evo_devo_net.tasks2 import charlm as CL
    n.develop(th, sp, CL.dev_stream(c.T_d, 3), hook=hook)
    assert n.cnt["calls"] > 0
    sf, fs = n.frozen()
    X = sf(CL.dev_stream(20, 4))
    assert X.shape == (20, n.N * k) and np.isfinite(X).all() and fs > 0


PRESETS = [dict(signal="nbr"), dict(signal="field", field_decay=0.8), dict(birth="near"), dict(birth="far"),
           dict(birth="amount"), dict(obs_set="minimal"), dict(obs_set="structural"), dict(obs_set="activity"),
           dict(model="mi"), dict(model="offer", M=16), dict(model="offer", M=32), dict(sel_stab=1, wire_lam=8.0),
           dict(FI=128, R=0), dict(gate=0, gate_syn=0, in_gate=0), dict(in_layout="full"), dict(cheap_hash=1),
           dict(aspect=2, T_d_mult=0.5)] + \
          [dict(nm_k=4, nm_act=a, signal="field") for a in G.NM_ACTS] + \
          [dict(nm_k=2, nm_act="spike", birth="amount", signal="nbr", obs_proj_on=1)]


@pytest.mark.parametrize("pre", PRESETS, ids=[str(i) for i in range(len(PRESETS))])
def test_presets_run_within_framework(pre):
    """Every preset game develops (charlm, small) with net writes only inside apply_op / apply_syn, and
    its frozen net runs."""
    b = _charlm_base(T_d=300)
    gs = GG.GeneSpace(b)
    th, c, sp = gs.resolve(_with(gs, b, gs.lift(np.load(CLGRP_TH)), **pre), b)
    for k, v in pre.items():
        if hasattr(c, k) and k not in ("R",):
            assert getattr(c, k) == v, (k, getattr(c, k), v)
    n = G.Net(c, 7)
    st = {"last": _snap(n), "in": None}

    def same(a, bb):
        return all(np.array_equal(a[x], bb[x]) for x in a)

    for name in ("apply_op", "apply_syn"):
        orig = getattr(n, name)

        def f(*a, _o=orig, **kw):
            if st["in"] is not None:
                return _o(*a, **kw)
            assert same(st["last"], _snap(n))
            st["in"] = 1
            try:
                return _o(*a, **kw)
            finally:
                st["in"] = None
                st["last"] = _snap(n)
        setattr(n, name, f)
    from evo_devo_net.tasks2 import charlm as CL
    n.develop(th, sp, CL.dev_stream(c.T_d, 3), hook=lambda net, t, m: None if same(st["last"], _snap(net))
              else pytest.fail(f"write outside policy actions at t={t}"))
    sf, fs = n.frozen()
    X = sf(CL.dev_stream(10, 4))
    assert np.isfinite(X).all() and fs > 0 and n.cnt["calls"] > 0
