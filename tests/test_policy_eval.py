"""--staged-heads (op head first, then only the chosen op's argument heads) and --icdf-sample (one uniform per
categorical, inverse CDF): same function as the current policy evaluation, flops counted as executed."""
import numpy as np
import pytest

import evo_devo_net.genome.episode as epmod
from evo_devo_net.genome.episode import GameConfig, episode_uniforms, run_episode, uniform_cols
from evo_devo_net.genome.policy import hash_uniform

HUM = dict(H=13, W=2048, R=2, hidden=11, T_g=150, T_s=40, det=2, run_seed=0, norm=1, morph=1, multi_divide=1,
           sched="birth2", t2=100, bundle=24, sensor_passive=1, wire_recv=1, obs_lazy=1, env="humanoid", io_fold=1, wire_R=8)
CHE = dict(H=4, W=1024, R=2, hidden=11, T_g=120, T_s=60, det=0, norm=1, multi_divide=0, sched="k", K=20)
CASES = [HUM, dict(HUM, det=0), dict(HUM, op_set="divwire"), CHE, dict(CHE, morph=1, multi_divide=1, bundle=24),
         dict(CHE, wire_recv=1)]


def _used(cfg, spec, out, op, n):
    """Outputs the chosen op consumes (per row), as a list of arrays."""
    g = {"slot": out[1], "dy": out[2], "dx": out[3], "amt": out[4]}
    if cfg.morph:
        g["m"], g["key"] = out[5], out[6]
    if spec.n_count:
        g["cnt"] = out[-1]
    nd = cfg.arg_needs(spec.n_ops)
    return [g[k][nd[k][op]] for k in nd]


@pytest.mark.parametrize("case", range(len(CASES)))
def test_staged_heads_bit_identical_act(case):
    base = GameConfig(**CASES[case])
    st = GameConfig(**dict(CASES[case], staged_heads=1))
    s0, s1 = base.spec(), st.spec()
    assert s1.staged and s0.P == s1.P
    rng = np.random.default_rng(case)
    for j in range(8):
        th = 3.0 * s0.init(j)
        for n in (1, 2, 7, 64):
            obs = rng.standard_normal((n, s0.obs_dim))
            dec = rng.choice(10000, n, replace=False)
            u = episode_uniforms(base, 5, 33, dec, s0.n_u)
            a = s0.act(th, obs, u, extra=bool(base.morph))
            b, fl = s1.act_staged(th, obs, lambda r, c: uniform_cols(st, 5, 33, dec[r], s1.n_u, c), extra=bool(st.morph))
            assert np.array_equal(a[0], b[0])                              # op
            for x, y in zip(_used(base, s0, a, a[0], n), _used(st, s1, b, b[0], n)):
                assert np.array_equal(x, y)                                # every consumed head, bit for bit
            assert 0 < fl <= n * s0.flops + n * 7


def test_uniform_cols_equal_full_columns():
    for det in (0, 1, 2):
        cfg = GameConfig(**dict(HUM, det=det))
        n_u = cfg.spec().n_u
        dec = np.array([3, 70, 4000])
        full = episode_uniforms(cfg, 9, 12, dec, n_u)
        cols = np.array([0, 4, n_u - 2, n_u - 1])
        u, nh = uniform_cols(cfg, 9, 12, dec, n_u, cols)
        assert np.array_equal(u, full[:, cols])
        assert nh == {0: 12, 1: 0, 2: 6}[det]


@pytest.mark.parametrize("case", [0, 3, 4])
def test_staged_episode_identical_and_cheaper(case):
    base = GameConfig(**CASES[case])
    st = GameConfig(**dict(CASES[case], staged_heads=1))
    spec = base.spec()
    for j in range(3):
        th = 3.0 * spec.init(j)
        t0, t1 = {}, {}
        a, b = run_episode(th, base, 7, trace=t0), run_episode(th, st, 7, trace=t1)
        for k in ("score", "ret", "N", "axons", "n_dec", "fwd_fl", "obs_fl", "len_s", "steps"):
            assert a[k] == b[k], k
        assert len(t0["dec"]) == len(t1["dec"])
        for (ta, da, oa, _), (tb, db, ob, _) in zip(t0["dec"], t1["dec"]):
            assert ta == tb and np.array_equal(da, db) and np.array_equal(oa, ob)
        assert b["pol_fl"] < a["pol_fl"] and b["learn_fl"] - b["pol_fl"] == a["learn_fl"] - a["pol_fl"]


def test_staged_noop_only_costs_hidden_and_op_head():
    cfg = GameConfig(**dict(HUM, staged_heads=1))
    sp = cfg.spec()
    th = np.zeros(sp.P)
    W1, b1, W2, b2 = sp.unpack(th)[:4]
    b2[:sp.n_ops] = -50.0
    b2[6] = 50.0                                                           # NOOP always
    obs = np.zeros((5, sp.obs_dim))
    dec = np.arange(5)
    out, fl = sp.act_staged(th, obs, lambda r, c: uniform_cols(cfg, 1, 0, dec[r], sp.n_u, c), extra=True)
    assert (out[0] == 6).all()
    hd = sp.hidden
    per = 2 * sp.obs_dim * hd + 2 * hd + sp.n_ops * (2 * hd + 1) + 3 * sp.n_ops + 12 * sp.n_ops + len(sp.needs)
    assert fl == 5 * per


def test_icdf_matches_softmax_chi_square():
    from scipy.stats import chi2
    cfg = GameConfig(**dict(HUM, det=0, icdf_sample=1, staged_heads=1))
    sp = cfg.spec()
    th = 3.0 * sp.init(4)
    n = 40000
    obs = np.tile(np.random.default_rng(0).standard_normal(sp.obs_dim), (n, 1))
    dec = np.arange(n)
    out, _ = sp.act_staged(th, obs, lambda r, c: uniform_cols(cfg, 11, 3, dec[r], sp.n_u, c), extra=True)
    W1, b1, W2, b2 = sp.unpack(th)[:4]
    z = np.tanh(obs[0] @ W1 + b1) @ W2 + b2
    zc = sp._cols()
    for g, x in (("op", out[0]), ("slot", out[1][np.isin(out[0], np.flatnonzero(sp.needs["slot"]))])):
        p = np.exp(z[zc[g]] - z[zc[g]].max())
        p /= p.sum()
        k = np.bincount(x, minlength=p.size)
        e = p * x.size
        m = e > 5
        stat = (((k - e) ** 2 / np.maximum(e, 1e-12))[m]).sum()
        assert k[~m].sum() <= max(20, 3 * e[~m].sum() + 20)
        assert stat < chi2.ppf(0.999, m.sum() - 1), (g, stat)


def test_icdf_one_uniform_per_categorical_shared_by_pair(monkeypatch):
    cfg = GameConfig(**dict(CHE, det=0, icdf_sample=1))
    sp = cfg.spec()
    rec = []

    def spy(seed, t, ids, n, cols=None):
        u = hash_uniform(seed, t, ids, n, cols)
        rec.append((seed, t, ids.copy(), None if cols is None else np.array(cols), u))
        return u
    monkeypatch.setattr(epmod, "hash_uniform", spy)
    th = 3.0 * sp.init(2)
    eps = np.random.default_rng(1).standard_normal(sp.P)
    run_episode(th + 0.05 * eps, cfg, 21)
    rp = list(rec)
    rec.clear()
    run_episode(th - 0.05 * eps, cfg, 21)
    rm = list(rec)
    o, nd = sp.n_ops, sp.nd
    first = {0, o, o + 3, o + 3 + nd, sp.n_u - 2, sp.n_u - 1}             # group first columns + amount normal pair
    for r in rp + rm:
        assert r[3] is not None and set(r[3].tolist()) <= first
    # t = 0: the same seed deciders in both members -> identical uniforms (all draws keyed on the episode seed)
    a0 = [r for r in rp if r[1] == 0]
    b0 = [r for r in rm if r[1] == 0]
    assert a0 and a0[0][0] == b0[0][0] == 21
    assert np.array_equal(a0[0][2], b0[0][2]) and np.array_equal(a0[0][4], b0[0][4])
