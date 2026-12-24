"""--io-tag D: fixed public I/O tags. Off == before (bit identical); tags only on seed I/O; staged heads exact;
ranking / field formulas; costs counted."""
import numpy as np

from evo_devo_net.genome.episode import GameConfig, run_episode
from evo_devo_net.genome.iotag import tag_table
from evo_devo_net.genome.net import HIDDEN, MOTOR, N_OPS_ALL, SENSOR, SF_AXON_FL, WIRE, apply_ops

SEND = dict(R=2, hidden=11, det=2, run_seed=0, norm=1, morph=1, multi_divide=1, sched="birth2", bundle=24, T_g=150, T_s=60,
            env="cheetah", H=4, W=1024)
COMBO = dict(SEND, obs_lazy=1, sf_wire=1, sf_init=1, sensor_once=1)
HUM_COMBO = dict(COMBO, env="humanoid", H=13, W=2048, io_fold=1, wire_R=8, t2=100)
KEYS = ("score", "ret", "N", "axons", "steps", "n_dec", "fwd_fl", "learn_fl", "pol_fl")
NET = ("role", "bias", "in_src", "in_w", "in_cnt", "out_dst", "out_cnt")


def _same(c0, c1, th0, th1, ep=7):
    t0, t1 = {}, {}
    a, b = run_episode(th0, c0, ep, trace=t0), run_episode(th1, c1, ep, trace=t1)
    for k in KEYS:
        assert a[k] == b[k], k
    for k in NET:
        assert np.array_equal(getattr(t0["net"], k), getattr(t1["net"], k)), k
    return a, b, t0, t1


def test_off_is_default():
    for base in (COMBO, dict(COMBO, staged_heads=1), HUM_COMBO):
        c0, c1 = GameConfig(**base), GameConfig(**dict(base, io_tag=0))
        assert c0.spec().P == c1.spec().P and c0.spec().obs_dim == c1.spec().obs_dim
        th = 3.0 * c0.spec().init(1)
        _same(c0, c1, th, th)
        assert not hasattr(c0.net(), "iotag")


def test_tag_table():
    for env, D in (("cheetah", 8), ("humanoid", 16)):
        st, mt, s = tag_table(env, D)
        allt = np.vstack([st, mt])
        assert np.allclose(np.linalg.norm(allt, axis=1), 1.0)              # equal norms: no sensor singled out
        nt = s["n_types"]
        assert (allt[:, :nt].sum(1) * np.sqrt(2) > 0.999).all()            # one-hot type
        assert (mt[:, nt - 1] > 0).all() and (st[:, nt - 1] == 0).all()    # motor = own type
        st2, _, _ = tag_table(env, D)
        assert np.array_equal(st, st2)
        net = GameConfig(**dict(COMBO if env == "cheetah" else HUM_COMBO, io_tag=D)).net()
        nz = np.flatnonzero(np.abs(net.iotag).sum(1) > 0)
        assert set(nz.tolist()) == set(net.sensors.tolist()) | set(net.motors.tolist())
        assert not net.iotag[net.role == HIDDEN].any()


def _theta_map(c0, c1, th0, kt=0.0, e=0.0):
    """theta of the io_tag config equal to th0 on every shared param, tag obs rows of W1 zero, tag heads = kt / e."""
    s0, s1 = c0.spec(), c1.spec()
    p0, p1 = s0.unpack(th0), s1.unpack(np.zeros(s1.P))
    out = []
    for q, sh in enumerate(s1.shapes):
        if q == 0:
            w = np.zeros(sh)
            w[: s0.obs_dim] = p0[0]
            out.append(w.ravel())
        elif q < len(s0.shapes):
            out.append(p0[q].ravel())
        elif q == s1.tag_k:
            out.append(np.full(sh, kt).ravel())
        elif q == s1.tag_k + 2:
            out.append(np.full(sh, e).ravel())
        else:
            out.append(np.zeros(sh).ravel())
    return np.concatenate(out)


def test_zero_tag_params_same_net_and_cost_counted():
    tot = 0
    for base, D in ((COMBO, 8), (dict(COMBO, staged_heads=1), 8), (HUM_COMBO, 16)):
        c0, c1 = GameConfig(**base), GameConfig(**dict(base, io_tag=D))
        s0, s1 = c0.spec(), c1.spec()
        assert s1.obs_dim == s0.obs_dim + D and s1.P == s0.P + 3 * s0.hidden * D + 2 * D
        for seed in (0, 1, 2):
            th0 = 3.0 * s0.init(seed)
            th1 = _theta_map(c0, c1, th0)
            t0, t1 = {}, {}
            a, b = run_episode(th0, c0, 7, trace=t0), run_episode(th1, c1, 7, trace=t1)
            for k in ("score", "ret", "N", "axons", "n_dec"):
                assert a[k] == b[k], k
            for k in NET:
                assert np.array_equal(getattr(t0["net"], k), getattr(t1["net"], k)), k
            tot += a["axons"]
            assert b["learn_fl"] > a["learn_fl"] and b["pol_fl"] > a["pol_fl"]     # obs copies, heads, dots counted
            assert b["learn_fl"] - a["learn_fl"] >= b["n_dec"] * (D + 1)
    assert tot > 0


def test_tag_heads_change_net():
    changed = 0
    for base, D in ((COMBO, 8), (HUM_COMBO, 16)):
        c0, c1 = GameConfig(**base), GameConfig(**dict(base, io_tag=D))
        for seed in (0, 1, 2):
            th0 = 3.0 * c0.spec().init(seed)
            t0, t1 = {}, {}
            a = run_episode(th0, c0, 7, trace=t0)
            b = run_episode(_theta_map(c0, c1, th0, kt=0.0, e=0.7), c1, 7, trace=t1)
            if a["axons"]:
                changed += not np.array_equal(t0["net"].in_w, t1["net"].in_w)
    assert changed > 0


def test_init_streams():
    c1 = GameConfig(**dict(COMBO, io_tag=8))
    s1 = c1.spec()
    th = s1.init(5)
    ps = s1.unpack(th)
    assert np.abs(ps[s1.tag_k]).max() > 0 and np.abs(ps[s1.tag_k + 2]).max() > 0   # sf_init: e random
    s2 = GameConfig(**dict(COMBO, io_tag=8, sf_init=0)).spec()
    p2 = s2.unpack(s2.init(5))
    assert (p2[s2.tag_k + 2] == 0).all() and np.array_equal(p2[s2.tag_k], ps[s1.tag_k])
    s3 = GameConfig(**dict(SEND, io_tag=8)).spec()                         # no sf_wire: no e head
    assert not s3.tag_e and s3.P == GameConfig(**SEND).spec().P + 2 * 11 * 8 + 8


def test_staged_heads_exact_with_io_tag():
    tot = 0
    for base, D in ((COMBO, 8), (HUM_COMBO, 16), (dict(SEND, obs_lazy=1), 8)):
        c0 = GameConfig(**dict(base, io_tag=D))
        c1 = GameConfig(**dict(base, io_tag=D, staged_heads=1))
        for seed in (0, 1, 2):
            th = 3.0 * c0.spec().init(seed)
            t0, t1 = {}, {}
            a, b = run_episode(th, c0, 7, trace=t0), run_episode(th, c1, 7, trace=t1)
            for k in ("score", "ret", "N", "axons", "n_dec", "fwd_fl"):
                assert a[k] == b[k], k
            for k in NET:
                assert np.array_equal(getattr(t0["net"], k), getattr(t1["net"], k)), k
            tot += a["axons"]
            assert b["pol_fl"] < a["pol_fl"] and b["learn_fl"] - b["pol_fl"] == a["learn_fl"] - a["pol_fl"]
    assert tot > 0


def test_ranking_and_field_formula():
    D = 8
    net = GameConfig(**dict(SEND, io_tag=D)).net()
    W, i = net.W, 1 * net.W + 300
    net.role[i] = HIDDEN
    tgs = np.array([1 * W + 301, 2 * W + 300, 2 * W + 301])                # scan order: first, second, third
    net.role[tgs] = HIDDEN
    net.role[tgs[2]] = MOTOR
    net.iotag[:] = 0.0
    net.iotag[tgs[2], 0] = 1.0                                             # only the third target has a tag

    def run(tagD, tk, te, sf, n=1):
        n2 = GameConfig(**SEND).net()
        for k in ("role", "x"):
            getattr(n2, k)[:] = getattr(net, k)
        done = np.zeros(N_OPS_ALL, np.int64)
        no = np.zeros(0, np.int64)
        extra = (tagD, net.iotag, tk, te) if tagD else ()
        fl = apply_ops(np.array([i]), np.array([WIRE]), np.zeros(1, np.int64), np.ones(1, np.int64), np.ones(1, np.int64),
                       np.array([0.3]), n2.x, n2.ema_m, n2.ema_v, n2.bias, n2.born, n2.role, n2.in_src, n2.in_w, n2.in_cnt,
                       n2.out_dst, n2.out_cnt, n2.H, W, 2, 32, 32, 0, 0, done, n2.quiet, n2.birth_role, 0, n2.FI_m, 1,
                       n2.m, n2.chem, np.zeros((1, 4)), np.zeros((1, 6)), no, no, np.zeros(1, np.int64),
                       np.array([n]), 3.0, 0, 0, 1, sf, *extra)
        return n2, fl
    sf = np.zeros((1, 3))
    n0, f0 = run(0, None, None, sf)
    assert n0.out_dst[i, 0] == tgs[0]                                      # ties: scan order
    tk = np.zeros((1, D))
    tk[0, 0] = 1.0
    te = np.zeros((1, D))
    te[0, 0] = 0.5
    n1, f1 = run(D, tk, te, sf)
    assert n1.out_dst[i, 0] == tgs[2]                                      # tag-key head picks the tagged target
    assert np.isclose(n1.in_w[tgs[2], 0], 0.3 + 0.5)                       # field + e . tag
    nz, fz = run(D, np.zeros((1, D)), np.zeros((1, D)), sf)
    assert nz.out_dst[i, 0] == tgs[0] and np.array_equal(nz.in_w, n0.in_w)
    n_cand = 3                                                             # 2 D per candidate, 2 D per made axon
    assert fz - f0 == 2 * D * n_cand + 2 * D
