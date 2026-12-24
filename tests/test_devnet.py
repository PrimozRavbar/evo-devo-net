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


# ------------------------------------------------------------------ --syn-head
def syn_cfg():
    return G.Cfg(H=16, W=16, T_d=600, K=50, WIN=10, syn_head=1)


def test_syn_no_writes_outside_policy_calls():
    cfg = syn_cfg()
    spec = G.spec_for(cfg)
    th = 3 * spec.init(1)
    net = G.Net(cfg, 11)
    prev = [snap(net)]

    def hook(n, t, ncall):
        cur = snap(n)
        if ncall == 0:
            assert same(prev[0], cur), f"structure changed without a policy call at t={t}"
        prev[0] = cur

    u, _ = R.narma10(cfg.T_d, seed=5)
    net.develop(th, spec, u, hook=hook)
    assert net.cnt["n_syn"] > 0 and net.cnt["syn_ops"][1:].sum() > 0
    assert net.cnt["ops"][3] == 0 and net.cnt["ops"][4] == 0       # no CUT / EDIT_W HN ops


def test_syn_head_touches_only_callers_in_synapses():
    cfg = syn_cfg()
    spec = G.spec_for(cfg)
    net = G.Net(cfg, 7)
    ids = np.flatnonzero(net.alive)
    for i in ids:
        net.apply_op(int(i), WIRE, 0, 0.5, 1.0, t=1)
    u, _ = R.narma10(40, seed=3)
    for t in range(40):
        net.step(u[t])
    m = np.zeros(N_OPS, bool)
    m[NOOP] = True                                   # HN head NOOP: only the synapse head acts
    for seed in range(5):
        th = 5 * spec.init(seed)
        th[-3:] = [0.0, 3.0, 1.0]                    # bias toward edit/cut
        i = int(ids[seed % len(ids)])
        s0 = snap(net)
        fo0 = net.fo.copy()
        net.policy_call(np.array([i]), th, spec, 40 + seed, op_mask=m)
        s1 = snap(net)
        for k in ("w", "src"):
            d = np.any(s0[k] != s1[k], axis=1)
            assert not np.any(np.delete(d, i)), k
        dwu = s0["wu"] != s1["wu"]
        assert not np.any(np.delete(dwu, i))
        for k in ("alive", "pos", "occ", "a", "b", "birth"):
            assert np.array_equal(s0[k], s1[k])
        cut = s0["src"][i][(s0["src"][i] != s1["src"][i])]
        exp = fo0.copy()
        np.add.at(exp, cut, -1)
        assert np.array_equal(net.fo, exp)
        assert not same(s0, s1)


def test_syn_noop_reachable_and_P():
    cfg = syn_cfg()
    spec = G.spec_for(cfg)
    h, sh = cfg.hidden, cfg.syn_hidden
    n_out = 6 + 2
    assert spec.P == (G.OBS_DIM * h + h + h * n_out + n_out) + (h * sh + 7 * sh + sh + sh * 3 + 3)
    th = spec.init(0)
    th[-2:] = -50.0                                  # edit/cut logits very low -> keep all
    net = G.Net(cfg, 7)
    for i in np.flatnonzero(net.alive):
        net.apply_op(int(i), WIRE, 0, 0.5, 1.0, t=1)
    m = np.zeros(N_OPS, bool)
    m[NOOP] = True
    s0 = snap(net)
    u, _ = R.narma10(cfg.T_d, seed=5)
    net.develop(th, spec, u, op_mask=m)
    assert same(s0, snap(net)) and net.cnt["n_syn"] > 0
    # flag off: P unchanged from G1
    assert G.spec_for(small()).P == G.OBS_DIM * 16 + 16 + 16 * (8 + 17 + 2) + 8 + 17 + 2


# ------------------------------------------------------------------ --w-budget
def test_budget_never_exceeded_and_no_auto_change():
    for syn in (0, 1):
        cfg = G.Cfg(H=16, W=16, T_d=600, K=50, WIN=10, syn_head=syn, w_budget=1.2)
        spec = G.spec_for(cfg)
        assert spec.obs_dim == G.OBS_DIM + 1
        for s in range(3):
            th = 3 * spec.init(s)
            net = G.Net(cfg, 20 + s)
            prev = [snap(net)]

            def hook(n, t, ncall):
                A = np.flatnonzero(n.alive)
                tot = np.abs(n.w[A]).sum(1) + np.abs(n.wu[A])
                assert tot.max() <= cfg.w_budget + 1e-9, (t, tot.max())
                cur = snap(n)
                if ncall == 0:
                    assert same(prev[0], cur)
                prev[0] = cur

            u, _ = R.narma10(cfg.T_d, seed=5)
            net.develop(th, spec, u, hook=hook)


def test_budget_clips_increase_allows_decrease_never_rescales():
    cfg = G.Cfg(H=16, W=16, WIN=10, w_budget=1.0)
    net = G.Net(cfg, 7)
    i = int(np.flatnonzero(net.alive)[-1])           # hidden seed HN (wu = 0)
    assert net.wu[i] == 0.0
    net.apply_op(i, WIRE, 0, 0.3, 1.0, t=1)           # 8 axons at 0.3 -> clipped to total 1.0
    w = net.w[i][net.src[i] < net.cap]
    assert len(w) >= 4 and abs(np.abs(w).sum() - 1.0) < 1e-9
    assert np.allclose(w[:4], [0.3, 0.3, 0.3, 0.1]) and np.all(w[4:] == 0.0)
    before = net.w.copy()
    slot = 0
    assert not net.apply_op(i, 4, slot, 0.5, 0.0, t=2)      # EDIT_W up: budget full -> fail
    assert np.array_equal(net.w, before)
    assert net.apply_op(i, 4, slot, -0.4, 0.0, t=3)          # decrease: always allowed
    assert np.isclose(net.w[i, slot], 0.3 - 0.2)
    others = np.ones(cfg.FI, bool)
    others[slot] = False
    assert np.array_equal(net.w[i, others], before[i, others])   # nothing rescaled
    assert net.apply_op(i, 4, slot, 1.0, 0.0, t=4)           # +0.5 clipped to the 0.2 room
    assert np.isclose(np.abs(net.w[i]).sum(), 1.0) and np.isclose(net.w[i, slot], 0.3)


def test_no_writes_after_freeze():
    cfg = syn_cfg()
    spec = G.spec_for(cfg)
    net = G.Net(cfg, 3)
    net.frozen_flag = True
    try:
        net.apply_op(int(np.flatnonzero(net.alive)[0]), DIVIDE, 0, 0.0, 0.0, t=1)
        raise RuntimeError("no assert")
    except AssertionError:
        pass
