"""--sf-wire 1 (signed-field WIRE): zero heads == wire_recv bit for bit; heads zero at init; per-axon field weights; cost counted."""
import numpy as np

from evo_devo_net.genome.episode import GameConfig, run_episode
from evo_devo_net.genome.es import EliteGA
from evo_devo_net.genome.net import HIDDEN, N_OPS_ALL, SENSOR, SF_AXON_FL, SF_HEADS, WIRE, apply_ops

BASE = dict(R=2, hidden=11, det=2, run_seed=0, norm=1, morph=1, multi_divide=1, sched="birth2", bundle=24,
            sensor_passive=1, wire_recv=1, obs_lazy=1, T_g=150, T_s=60)
HUM = dict(BASE, env="humanoid", H=4, W=1024)
HUM_FOLD = dict(BASE, env="humanoid", H=13, W=2048, io_fold=1, wire_R=8)
CHE = dict(BASE, env="cheetah", H=4, W=1024)
KEYS = ("score", "ret", "N", "axons", "steps", "n_dec", "fwd_fl")
NET = ("role", "bias", "in_src", "in_w", "in_cnt", "out_dst", "out_cnt")


def _pair(base, seed, **kw):
    c0, c1 = GameConfig(**dict(base, **kw)), GameConfig(**dict(base, sf_wire=1, **kw))
    s0, s1 = c0.spec(), c1.spec()
    th0, th1 = 3.0 * s0.init(seed), 3.0 * s1.init(seed)
    return c0, c1, s0, s1, th0, th1


def test_init_zero_heads_and_same_other_params():
    for base in (HUM, CHE):
        _, _, s0, s1, th0, th1 = _pair(base, 4)
        assert s1.P == s0.P + s1.hidden * SF_HEADS + SF_HEADS
        assert np.array_equal(th1[:s0.P], th0) and (th1[s0.P:] == 0).all()
        for j in range(5):                                                 # rs-init pool: init_scale * init(seed * 1000 + j)
            assert (3.0 * s1.init(4000 + j))[s0.P:].max() == 0 and np.array_equal(s1.init(4000 + j)[:s0.P], s0.init(4000 + j))
        ga = EliteGA(th1, 0.05, 4, 8, 0)                                   # elite_ga start: parents = [theta0] (copy)
        assert (ga.parents[0][s0.P:] == 0).all()


def _check_identical(base, seed, **kw):
    c0, c1, s0, s1, th0, th1 = _pair(base, seed, **kw)
    t0, t1 = {}, {}
    a, b = run_episode(th0, c0, 7, trace=t0), run_episode(th1, c1, 7, trace=t1)
    for k in KEYS:
        assert a[k] == b[k], k
    for k in NET:
        assert np.array_equal(getattr(t0["net"], k), getattr(t1["net"], k)), k
    return a, b


def test_zero_heads_bit_identical_humanoid_cheetah():
    tot = 0
    for base in (HUM, HUM_FOLD, CHE):
        for seed in (0, 1, 2):
            a, b = _check_identical(base, seed)
            tot += a["axons"]
            assert b["pol_fl"] - a["pol_fl"] == b["n_dec"] * GameConfig(**dict(base, sf_wire=1)).spec().sf_flops
            assert b["learn_fl"] >= a["learn_fl"] + (b["pol_fl"] - a["pol_fl"])   # axon field ops counted on top
    assert tot > 0                                                         # some WIRE made axons
    _check_identical(CHE, 1, staged_heads=1)                               # staged heads: sf only on WIRE rows


def test_nonzero_heads_change_weights():
    changed = 0
    for base in (HUM, CHE):
        for seed in (0, 1, 2):
            c0, c1, s0, s1, th0, th1 = _pair(base, seed)
            th1 = th1.copy()
            th1[-SF_HEADS:] = 2.0                                          # bsf: b = c = d = tanh(2)
            t0, t1 = {}, {}
            a, b = run_episode(th0, c0, 7, trace=t0), run_episode(th1, c1, 7, trace=t1)
            if a["axons"]:
                changed += not np.array_equal(t0["net"].in_w, t1["net"].in_w)
    assert changed > 0


def test_field_formula_and_cost():
    net = GameConfig(**CHE).net()
    W, i = net.W, 2 * net.W + 300
    net.role[i] = HIDDEN
    srcs = np.array([1 * W + 299, 2 * W + 302, 3 * W + 300])               # offsets (-1,-1), (0,2), (1,0)
    net.role[srcs] = HIDDEN
    net.role[1 * W + 300] = SENSOR                                         # a sensor source: same rule
    srcs = np.append(srcs, 1 * W + 300)
    net.x[srcs] = [0.5, -0.25, 0.75, -1.0]

    def run(sfw, sf):
        n2 = GameConfig(**CHE).net()
        for k in ("role", "x"):
            getattr(n2, k)[:] = getattr(net, k)
        done = np.zeros(N_OPS_ALL, np.int64)
        no = np.zeros(0, np.int64)
        fl = apply_ops(np.array([i]), np.array([WIRE]), np.zeros(1, np.int64), np.zeros(1, np.int64), np.zeros(1, np.int64),
                       np.array([0.3]), n2.x, n2.ema_m, n2.ema_v, n2.bias, n2.born, n2.role, n2.in_src, n2.in_w, n2.in_cnt,
                       n2.out_dst, n2.out_cnt, n2.H, W, 2, 32, 32, 0, 0, done, n2.quiet, n2.birth_role, 0, n2.FI_m, 1,
                       n2.m, n2.chem, np.zeros((1, 4)), np.zeros((1, 6)), no, no, np.zeros(1, np.int64),
                       np.array([24]), 3.0, 1, 0, sfw, sf)
        return n2, fl
    sf = np.array([[0.4, -0.6, 0.8]])
    n0, f0 = run(0, sf)
    n1, f1 = run(1, sf)
    nz, fz = run(1, np.zeros((1, 3)))
    k = n1.in_cnt[i]
    assert k == 4 == n0.in_cnt[i]
    assert np.array_equal(n0.in_w, nz.in_w) and (n0.in_w[i, :k] == 0.3).all()
    for q in range(k):
        j = n1.in_src[i, q]
        ey, ex = j // W - i // W, j % W - i % W
        w = np.clip(0.3 + 0.4 * net.x[j] - 0.6 * ey / 2 + 0.8 * ex / 2, -3, 3)
        assert np.isclose(n1.in_w[i, q], w)
    assert f1 - f0 == fz - f0 == k * SF_AXON_FL


def test_sf_init_heads_nonzero_other_params_unchanged():
    for base in (HUM, CHE):
        s0 = GameConfig(**dict(base, sf_wire=1)).spec()
        s1 = GameConfig(**dict(base, sf_wire=1, sf_init=1)).spec()
        assert s1.P == s0.P
        k = s0.P - s0.hidden * SF_HEADS - SF_HEADS
        for seed in (4, 4000, 4001):
            a, b = s0.init(seed), s1.init(seed)
            assert np.array_equal(a[:k], b[:k]) and (a[k:] == 0).all()
            Ws = b[k:k + s1.hidden * SF_HEADS]
            assert (Ws != 0).all() and (b[-SF_HEADS:] == 0).all()           # Wsf drawn, bsf 0 (as b2)
            assert 0.5 < Ws.std() * np.sqrt(s1.hidden) < 2.0                # N(0,1)/sqrt(hidden), like W2
        assert not np.array_equal(s1.init(4000), s1.init(4001))            # per rs-init candidate
    c = GameConfig(**dict(CHE, sf_wire=1, sf_init=1))
    r = run_episode(3.0 * c.spec().init(1), c, 7)
    assert np.isfinite(r["score"])


SEND = dict(R=2, hidden=11, det=2, run_seed=0, norm=1, morph=1, multi_divide=1, sched="birth2", bundle=24, T_g=150, T_s=60,
            env="cheetah", H=4, W=1024)


def test_sender_wire_R_equal_R_is_bit_identical():
    for kw in (dict(), dict(obs_lazy=1)):
        for seed in (0, 1):
            c0, c1 = GameConfig(**dict(SEND, **kw)), GameConfig(**dict(SEND, wire_R=2, **kw))
            th = 3.0 * c0.spec().init(seed)
            t0, t1 = {}, {}
            a, b = run_episode(th, c0, 7, trace=t0), run_episode(th, c1, 7, trace=t1)
            for k in KEYS + ("learn_fl",):
                assert a[k] == b[k], k
            for k in NET:
                assert np.array_equal(getattr(t0["net"], k), getattr(t1["net"], k)), k


def test_sender_wire_R_reaches_farther():
    def wire(wR, morph):
        net = GameConfig(**SEND).net()
        W, i = net.W, 1 * net.W + 300
        net.role[i] = HIDDEN
        tg = np.array([1 * W + 303, 2 * W + 304])                          # dx 3, 4: outside R = 2
        net.role[tg] = HIDDEN
        done = np.zeros(N_OPS_ALL, np.int64)
        no = np.zeros(0, np.int64)
        apply_ops(np.array([i]), np.array([WIRE]), np.zeros(1, np.int64), np.zeros(1, np.int64), np.ones(1, np.int64),
                  np.array([0.5]), net.x, net.ema_m, net.ema_v, net.bias, net.born, net.role, net.in_src, net.in_w, net.in_cnt,
                  net.out_dst, net.out_cnt, net.H, W, 2, 32, 32, 0, 0, done, net.quiet, net.birth_role, 0, net.FI_m, morph,
                  net.m, net.chem, np.zeros((1, 4)), np.zeros((1, 6)), no, no, np.zeros(1, np.int64),
                  np.array([24]), 3.0, 0, wR)
        return int(net.out_cnt[i])
    for morph in (0, 1):
        assert wire(0, morph) == 0 and wire(4, morph) == 2


SEND_HUM_FOLD = dict(SEND, env="humanoid", H=13, W=2048, io_fold=1, wire_R=8)


def test_sender_sf_zero_heads_bit_identical():
    tot = 0
    for base in (SEND, dict(SEND, obs_lazy=1), dict(SEND, wire_R=4), dict(SEND, morph=0), SEND_HUM_FOLD):
        for seed in (0, 1, 2):
            a, b = _check_identical(base, seed)
            tot += a["axons"]
            assert b["pol_fl"] - a["pol_fl"] == b["n_dec"] * GameConfig(**dict(base, sf_wire=1)).spec().sf_flops
            assert b["learn_fl"] >= a["learn_fl"] + (b["pol_fl"] - a["pol_fl"])
    assert tot > 0


def test_sender_sf_nonzero_heads_change_weights():
    changed = 0
    for base in (SEND, dict(SEND, morph=0), SEND_HUM_FOLD):
        for seed in (0, 1, 2):
            c0, c1, s0, s1, th0, th1 = _pair(base, seed)
            th1 = th1.copy()
            th1[-SF_HEADS:] = 2.0
            t0, t1 = {}, {}
            a, b = run_episode(th0, c0, 7, trace=t0), run_episode(th1, c1, 7, trace=t1)
            if a["axons"]:
                changed += not np.array_equal(t0["net"].in_w, t1["net"].in_w)
    assert changed > 0
    c = GameConfig(**dict(SEND, sf_wire=1, sf_init=1, obs_lazy=1))
    assert np.isfinite(run_episode(3.0 * c.spec().init(1), c, 7)["score"])


def test_sender_field_formula_and_cost():
    for morph in (1, 0):
        net = GameConfig(**SEND).net()
        W, i = net.W, 2 * net.W + 300
        net.role[i] = SENSOR                                               # sender of any role: same rule
        tgs = np.array([1 * W + 299, 2 * W + 302, 3 * W + 300, 3 * W + 301])  # offsets (-1,-1), (0,2), (1,0), (1,1)
        net.role[tgs] = HIDDEN
        net.x[tgs] = [0.5, -0.25, 0.75, -1.0]

        def run(sfw, sf):
            n2 = GameConfig(**SEND).net()
            for k in ("role", "x"):
                getattr(n2, k)[:] = getattr(net, k)
            done = np.zeros(N_OPS_ALL, np.int64)
            no = np.zeros(0, np.int64)
            fl = apply_ops(np.array([i]), np.array([WIRE]), np.zeros(1, np.int64), np.ones(1, np.int64), np.ones(1, np.int64),
                           np.array([0.3]), n2.x, n2.ema_m, n2.ema_v, n2.bias, n2.born, n2.role, n2.in_src, n2.in_w, n2.in_cnt,
                           n2.out_dst, n2.out_cnt, n2.H, W, 2, 32, 32, 0, 0, done, n2.quiet, n2.birth_role, 0, n2.FI_m, morph,
                           n2.m, n2.chem, np.zeros((1, 4)), np.zeros((1, 6)), no, no, np.zeros(1, np.int64),
                           np.array([24]), 3.0, 0, 0, sfw, sf)
            return n2, fl
        sf = np.array([[0.4, -0.6, 0.8]])
        n0, f0 = run(0, sf)
        n1, f1 = run(1, sf)
        nz, fz = run(1, np.zeros((1, 3)))
        k = n1.out_cnt[i]
        assert k == n0.out_cnt[i] and k == (4 if morph else 3)             # sector (1,1): positive dot only
        assert np.array_equal(n0.in_w, nz.in_w)
        for q in range(k):
            j = n1.out_dst[i, q]
            assert n1.in_cnt[j] == 1 and n0.in_w[j, 0] == 0.3
            ey, ex = j // W - i // W, j % W - i % W
            assert np.isclose(n1.in_w[j, 0], np.clip(0.3 + 0.4 * net.x[j] - 0.6 * ey / 2 + 0.8 * ex / 2, -3, 3))
        assert f1 - f0 == fz - f0 == k * SF_AXON_FL


def _same_net(c0, c1, th, ep=7):
    t0, t1 = {}, {}
    a, b = run_episode(th, c0, ep, trace=t0), run_episode(th, c1, ep, trace=t1)
    for k in KEYS:
        assert a[k] == b[k], k
    for k in NET:
        assert np.array_equal(getattr(t0["net"], k), getattr(t1["net"], k)), k
    return a, b


def test_staged_heads_exact_with_sf_wire():
    tot = 0
    for base in (dict(SEND, obs_lazy=1), dict(SEND, morph=0), SEND_HUM_FOLD, CHE, HUM_FOLD):
        c0 = GameConfig(**dict(base, sf_wire=1, sf_init=1))
        c1 = GameConfig(**dict(base, sf_wire=1, sf_init=1, staged_heads=1))
        for seed in (0, 1, 2):
            th = 3.0 * c0.spec().init(seed)
            a, b = _same_net(c0, c1, th)
            tot += a["axons"]
            assert b["pol_fl"] < a["pol_fl"] and b["learn_fl"] - b["pol_fl"] == a["learn_fl"] - a["pol_fl"]
    assert tot > 0


def test_sensor_once():
    for base in (dict(SEND, obs_lazy=1), dict(SEND, obs_lazy=1, sf_wire=1, sf_init=1), SEND_HUM_FOLD):
        c0 = GameConfig(**base)
        th = 3.0 * c0.spec().init(1)
        a, b = _same_net(c0, GameConfig(**dict(base, sensor_once=0)), th)
        assert a["learn_fl"] == b["learn_fl"]                              # flag off: bit identical
        c1 = GameConfig(**dict(base, sensor_once=1))
        t0, t1 = {}, {}
        a, b = run_episode(th, c0, 7, trace=t0), run_episode(th, c1, 7, trace=t1)
        net0 = t0["net"]
        sens = set(np.flatnonzero(net0.role == SENSOR).tolist())
        def calls(tr, keep):
            out = {}
            for t, d, _, _ in tr["dec"]:
                for i in d.tolist():
                    if keep(i):
                        out.setdefault(i, []).append(t)
            return out
        s0, s1 = calls(t0, lambda i: i in sens), calls(t1, lambda i: i in sens)
        assert s1 and all(len(v) == 1 for v in s1.values())              # sensors: one call only
        assert any(len(v) == 2 for v in s0.values())
        assert all(s1[i][0] == s0[i][0] for i in s1)                       # same first call
        assert b["n_dec"] < a["n_dec"] and b["pol_fl"] < a["pol_fl"]
