import numpy as np

from evo_devo_net.devnet import game as G
from evo_devo_net.devnet.policy import DIVIDE, N_OPS, NOOP, WIRE
from evo_devo_net.tasks2 import reservoir as R

STRUCT = ("alive", "pos", "occ", "a", "b", "wu", "src", "w", "fo", "birth")


def snap(net):
    return {k: getattr(net, k).copy() for k in STRUCT}


def same(s1, s2):
    return all(np.array_equal(s1[k], s2[k]) for k in STRUCT)


def small():
    return G.Cfg(H=16, W=16, T_d=600, K=50, WIN=10)


def test_no_writes_outside_policy_ops():
    cfg = small()
    spec = G.spec_for(cfg)
    th = 3 * spec.init(1)
    net = G.Net(cfg, 11)
    calls = {"n": 0}
    orig = net.apply_op

    def counted(*a, **k):
        calls["n"] += 1
        return orig(*a, **k)

    net.apply_op = counted
    prev = [snap(net)]

    def hook(n, t, ncall):
        cur = snap(n)
        if ncall == 0:
            assert same(prev[0], cur), f"structure changed without a policy call at t={t}"
        prev[0] = cur

    u, _ = R.narma10(cfg.T_d, seed=5)
    net.develop(th, spec, u, hook=hook)
    assert calls["n"] == net.cnt["calls"] > 0


def test_noop_policy_leaves_seed_net():
    cfg = small()
    spec = G.spec_for(cfg)
    net = G.Net(cfg, 3)
    s0 = snap(net)
    m = np.zeros(N_OPS, bool)
    m[NOOP] = True
    u, _ = R.narma10(cfg.T_d, seed=5)
    net.develop(spec.init(0), spec, u, op_mask=m)
    assert same(s0, snap(net)) and net.cnt["calls"] > 0


def test_calls_per_hn_and_determinism():
    cfg = small()
    spec = G.spec_for(cfg)
    th = 2 * spec.init(4)
    r1 = G.episode(th, spec, cfg, 99)
    r2 = G.episode(th, spec, cfg, 99)
    assert r1 == r2
    m = np.zeros(N_OPS, bool)
    m[NOOP] = True
    r = G.episode(th, spec, cfg, 99, op_mask=m)
    n_seed = cfg.n_seed_in + cfg.n_seed_hid
    # each seed HN calls about (T_d - WIN) / K times
    assert abs(r["calls"] / n_seed - (cfg.T_d - cfg.WIN) / cfg.K) <= 1.0


def test_divide_child_fixed_cell_and_wire_local():
    cfg = small()
    spec = G.spec_for(cfg)
    net = G.Net(cfg, 7)
    i = int(np.flatnonzero(net.alive)[0])
    n0 = net.N
    net.apply_op(i, DIVIDE, 0, 0.9, 0.0, t=5)
    j = int(np.flatnonzero(net.birth == 5)[0])
    assert net.N == n0 + 1
    assert np.all(net.src[j] == net.cap) and net.b[j] == 0.0 and net.fo[j] == 0
    assert np.max(np.abs(net.pos[j] - net.pos[i])) <= cfg.R
    net.apply_op(j, WIRE, 0, 0.5, 1.0, t=6)
    srcs = net.src[j][net.src[j] < net.cap]
    assert 1 <= len(srcs) <= 8
    assert np.all(np.max(np.abs(net.pos[srcs] - net.pos[j]), 1) <= cfg.R)
    assert np.allclose(net.w[j][net.src[j] < net.cap], cfg.W_WIRE * 0.5)


def test_die_clears_references():
    cfg = small()
    net = G.Net(cfg, 7)
    ids = np.flatnonzero(net.alive)
    net.apply_op(int(ids[1]), WIRE, 0, 0.5, 1.0, t=1)
    s = net.src[ids[1]][net.src[ids[1]] < net.cap]
    victim = int(s[0])
    net.apply_op(victim, 7, 0, 0.0, 0.0, t=2)   # DIE
    assert not net.alive[victim] and not np.any(net.src == victim)
    assert net.fo.min() >= 0
