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


# ---- A-MG: --task mg, --delay ----
import copy  # noqa: E402

from evo_devo_net.tasks2 import freerun as F  # noqa: E402


def test_g1_reproduces_golden():
    # values recorded before the --delay / --task mg change (commit 4d991da)
    gold = [(dict(), 0.48805818090059033, 47, 99, 751087.0, 2595358.0),
            (dict(syn_head=1), 0.5701933184181989, 58, 23, 451945.0, 2267148.0),
            (dict(syn_head=1, w_budget=1.0), 0.5684708640448962, 44, 6, 444577.0, 1649612.0)]
    for kw, nv, N, E, learn, fwd in gold:
        cfg = G.Cfg(H=16, W=16, T_d=600, K=50, WIN=10, **kw)
        spec = G.spec_for(cfg)
        r = G.episode(3 * spec.init(1), spec, cfg, 11)
        assert (r["nrmse_val"], r["N"], r["E"], r["learn"], r["fwd"]) == (nv, N, E, learn, fwd)


def dly_cfg(**kw):
    return G.Cfg(H=16, W=16, T_d=600, K=50, WIN=10, syn_head=1, delay=8, task="mg", **kw)


def test_delay_edited_only_by_syn_head_of_caller():
    cfg = dly_cfg()
    spec = G.spec_for(cfg)
    net = G.Net(cfg, 11)
    orig = net.apply_syn
    log = []

    def spy(i, slots, srcs, dz, act, dd=None):
        before = net.d.copy()
        orig(i, slots, srcs, dz, act, dd)
        ch = np.argwhere(before != net.d)
        assert (ch[:, 0] == i).all()                                 # only own in-synapses
        for r_, sl in ch:
            k = np.flatnonzero(slots == sl)[0]
            # changed by the head's +-1, or reset to 1 by a head cut
            assert net.d[i, sl] - before[i, sl] == dd[k] or (act[k] == 2 and net.d[i, sl] == 1)
        log.append(len(ch))

    net.apply_syn = spy
    prev = [net.d.copy()]

    def hook(n, t, ncall):
        if ncall == 0:
            assert np.array_equal(prev[0], n.d)
        prev[0] = n.d.copy()

    u, _ = G.mg_dev_segment(cfg.T_d, 5)
    net.develop(3 * spec.init(3), spec, u, hook=hook)
    assert sum(log) > 0 and net.cnt["d_ops"][[0, 2]].sum() > 0
    filled = net.src < net.cap
    assert net.d[filled].max() > 1 and net.d.min() >= 1 and net.d.max() <= cfg.delay


def test_delay_keep_forced_leaves_all_d_one_and_new_synapse_d1():
    cfg = dly_cfg()
    spec = G.spec_for(cfg)
    th = 3 * spec.init(1)
    V2, c2 = spec.unpack(th)[-2:]
    V2[:, 3:] = 0.0
    c2[3:] = -1e9                                                    # delay head: always keep
    net = G.Net(cfg, 11)
    u, _ = G.mg_dev_segment(cfg.T_d, 5)
    net.develop(th, spec, u)
    assert (net.d == 1).all() and net.cnt["d_ops"][1] > 0 and net.edges() > 0
    net2 = G.Net(cfg, 7)
    i = int(np.flatnonzero(net2.alive)[0])
    net2.d[i] = 5
    net2.apply_op(i, WIRE, 0, 0.5, 1.0, t=1)
    assert (net2.d[i][net2.src[i] < net2.cap] == 1).all()


def test_frozen_stepper_matches_step_with_delays():
    cfg = dly_cfg()
    spec = G.spec_for(cfg)
    net = G.Net(cfg, 11)
    u, _ = G.mg_dev_segment(cfg.T_d, 5)
    net.develop(3 * spec.init(3), spec, u)
    net.frozen_flag = True
    assert net.d[net.src < net.cap].max() > 1
    mk, _ = net.frozen_stepper()
    ref = copy.deepcopy(net)
    ref.x[:] = 0
    ref.xbuf[:] = 0
    ref.t = 0
    step = mk(2)
    A = np.flatnonzero(net.alive)
    for v in u[:50]:
        ref.step(v)
        X = step(np.array([v, v]))
        assert np.allclose(X[0], ref.x[A]) and np.allclose(X[1], ref.x[A])


def test_mg_no_writes_after_freeze_and_episode():
    cfg = dly_cfg(mg_horizon=200, mg_nval=2)
    spec = G.spec_for(cfg)
    th = 3 * spec.init(1)
    net = G.Net(cfg, 3)
    net.frozen_flag = True
    for f in (lambda: net.apply_op(int(np.flatnonzero(net.alive)[0]), DIVIDE, 0, 0.0, 0.0, t=1),
              lambda: net.apply_syn(0, np.array([0]), np.array([0]), np.array([0.5]),
                                    np.array([1]), np.array([1]))):
        try:
            f()
            raise RuntimeError("no assert")
        except AssertionError:
            pass
    r1 = G.episode_mg(th, spec, cfg, 99)
    r2 = G.episode_mg(th, spec, cfg, 99)
    r1.pop("t_eval"), r2.pop("t_eval")
    assert r1 == r2 and 0 <= r1["score"] <= 200


def test_mg_dev_segment_disjoint_from_freerun_splits():
    used = set(range(0, F.T_TOTAL))                       # train + val + test windows (+gaps)
    for s in (None, 1, 2, 3, 12345):
        seg, p = G.mg_dev_segment(3000, s)
        assert p >= F.T_TOTAL and len(seg) == 3000 and not (set(range(p, p + 3000)) & used)
    y = F.series()
    seg, p = G.mg_dev_segment(100, None)
    from evo_devo_net.tasks2.mackey_glass import mackey_glass
    assert np.array_equal(seg, mackey_glass(p + 100)[p:])
    assert np.array_equal(y, mackey_glass(p + 100)[:F.T_TOTAL])  # same trajectory prefix


# ------------------------------------------------------------------ --obs-ema / --cheap-hash
def test_obs_ema_no_writes_outside_policy_and_deterministic():
    for kw in (dict(obs_ema=1), dict(obs_ema=1, syn_head=1), dict(obs_ema=1, syn_head=1,
               w_budget=1.0, cheap_hash=1), dict(obs_ema=1, ema_stride=1, syn_head=1)):
        cfg = G.Cfg(H=16, W=16, T_d=600, K=50, WIN=10, **kw)
        spec = G.spec_for(cfg)
        th = 3 * spec.init(1)
        net = G.Net(cfg, 11)
        prev = [snap(net)]

        def hook(n, t, ncall):
            cur = snap(n)
            if ncall == 0:
                assert same(prev[0], cur)
            prev[0] = cur

        u, _ = R.narma10(cfg.T_d, seed=5)
        net.develop(th, spec, u, hook=hook)
        assert net.cnt["calls"] > 0 and np.all(np.isfinite(net.x))
        r1 = G.episode(th, spec, cfg, 9)
        assert r1 == G.episode(th, spec, cfg, 9)


def test_obs_ema_obs_bounded_and_counted():
    cfg = G.Cfg(H=16, W=16, T_d=400, K=50, WIN=10, obs_ema=1, syn_head=1, ema_stride=4)
    net = G.Net(cfg, 3)
    ids = np.flatnonzero(net.alive)
    for i in ids:
        net.apply_op(int(i), WIRE, 0, 0.5, 1.0, t=1)
    u, _ = R.narma10(200, seed=1)
    o0 = net.cnt["obs"]
    for t in range(200):
        net.step(u[t])
    assert net.cnt["obs"] - o0 == 50 * (12 * len(ids) + 8 * int((net.wu[ids] != 0).sum()) + 7)
    o, fl = net.observe(ids)
    assert fl > 0 and np.all(np.isfinite(o)) and np.all(np.abs(o[:, 2]) <= 1)
    S, sfl = net._syn
    assert S is not None and np.all(np.abs(S[3][:, 1]) <= 1) and sfl > 0


def test_cheap_hash_crn_and_cost():
    from evo_devo_net.devnet.policy import hash_cost, hash_uniform16
    ids = np.arange(1000)
    a = hash_uniform16(7, 3, ids, 8)
    assert np.array_equal(a, hash_uniform16(7, 3, ids, 8))              # pure function
    assert np.array_equal(a[5:9], hash_uniform16(7, 3, ids[5:9], 8))     # per-id, batch-free
    assert not np.array_equal(a, hash_uniform16(7, 4, ids, 8))
    assert a.min() > 0 and a.max() < 1
    assert hash_cost(8, True) < hash_cost(8, False)


# ------------------------------------------------------------------ --gate
def test_gate_no_writes_outside_policy_and_counts():
    from evo_devo_net.devnet.policy import EDIT_SYN
    for kw in (dict(), dict(obs_ema=1), dict(w_budget=1.0), dict(delay=8, task="mg")):
        cfg = G.Cfg(H=16, W=16, T_d=600, K=25, WIN=10, syn_head=1, gate=1, **kw)
        spec = G.spec_for(cfg)
        th = 3 * spec.init(2)
        th[-1] = -1.0                                   # gate bias: fire ~27%
        net = G.Net(cfg, 11)
        prev = [snap(net)]

        def hook(n, t, ncall):
            cur = snap(n)
            if ncall == 0:
                assert same(prev[0], cur)
            prev[0] = cur

        u, _ = R.narma10(cfg.T_d, seed=5)
        net.develop(th, spec, u, hook=hook)
        c = net.cnt
        assert c["gate_evals"] > 0 and 0 < c["gate_fires"] < c["gate_evals"]
        assert c["calls"] < c["gate_evals"] + (cfg.n_seed_in + cfg.n_seed_hid) + c["ops"][1] + 1
        assert c["gate_fl"] > 0 and c["obs"] > 0
        # synapse head ran only for EDIT_SYN calls: n_syn > 0 iff EDIT_SYN was chosen
        assert (c["n_syn"] > 0) == (c["ops"][EDIT_SYN] > 0)


def test_gate_closed_means_no_full_calls_after_first():
    cfg = G.Cfg(H=16, W=16, T_d=600, K=25, WIN=10, syn_head=1, gate=1)
    spec = G.spec_for(cfg)
    th = spec.init(0)
    th[-1] = -60.0                                      # gate never fires
    net = G.Net(cfg, 4)
    u, _ = R.narma10(cfg.T_d, seed=5)
    net.develop(th, spec, u)
    births = int(net.cnt["ops"][1])                      # DIVIDE attempts bound newborn calls
    assert net.cnt["gate_fires"] == 0
    assert net.cnt["calls"] <= cfg.n_seed_in + cfg.n_seed_hid + births
    r1 = G.episode(th, spec, cfg, 3)
    assert r1 == G.episode(th, spec, cfg, 3) and r1["gate_evals"] > 0


# ---- POPGym tasks: --task popauto / popcount ----
def test_pop_streams_match_env_oracle():
    from evo_devo_net.tasks2 import popgym_tasks as P
    for task, d, L, na in (("popauto", 6, 104, 52), ("popcount", 4, 52, 51)):
        U, Y, M, E, sc = P.episode_stream(task, 3, 7)
        assert U.shape == (3 * L, d) and (U.sum(1) == 2).all()
        assert all(M[E == e].sum() == na for e in range(3)) and abs(sc * na - 1) < 1e-12
        U2, Y2, M2, _, _ = P.episode_stream(task, 3, 7)
        assert np.array_equal(U, U2) and np.array_equal(Y, Y2)
    U, Y, M, E, _ = P.episode_stream("popauto", 1, 3)       # play answers = watched suits reversed
    seen = U[:52, 2:].argmax(1)
    assert np.array_equal(Y[M], seen[::-1])


def test_pop_no_writes_outside_policy_and_after_freeze_channels():
    from evo_devo_net.tasks2 import popgym_tasks as P
    for task in ("popauto", "popcount"):
        cfg = G.Cfg(H=16, W=16, T_d=400, K=25, WIN=10, syn_head=1, gate=1, task=task)
        spec = G.spec_for(cfg)
        th = 3 * spec.init(2)
        net = G.Net(cfg, 11)
        prev = [snap(net)]

        def hook(n, t, ncall):
            cur = snap(n)
            if ncall == 0:
                assert same(prev[0], cur)
            prev[0] = cur

        net.develop(th, spec, P.dev_stream(task, cfg.T_d, 5), hook=hook)
        A = np.flatnonzero(net.alive)
        assert np.array_equal(net.ch[A], net.pos[A, 0] % P.input_dim(task))
        net.frozen_flag = True
        f, _ = net.frozen()
        U = P.dev_stream(task, 50, 9)
        X = f(U)
        n2 = copy.deepcopy(net)                          # frozen states == live step()
        n2.x[:] = 0.0
        for t in range(50):
            n2.step(U[t])
        assert np.allclose(X[-1], n2.x[A])
        r = G.episode_pop(th, spec, cfg, 3)
        assert r == G.episode_pop(th, spec, cfg, 3) and 0 <= r["score"] <= 1


# ---- --stf: per-synapse facilitation ----
def test_stf_params_written_only_in_policy_calls_and_frozen_matches_step():
    from evo_devo_net.tasks2 import popgym_tasks as P
    cfg = G.Cfg(H=16, W=16, T_d=400, K=25, WIN=10, syn_head=1, gate=1, stf=1, task="popauto")
    spec = G.spec_for(cfg)
    th = 3 * spec.init(2)
    th[-1] = 2.0                                        # gate mostly open
    net = G.Net(cfg, 11)
    keys = STRUCT + ("Uf", "tf")
    prev = [{k: getattr(net, k).copy() for k in keys}]

    def hook(n, t, ncall):
        cur = {k: getattr(n, k).copy() for k in keys}
        if ncall == 0:
            assert all(np.array_equal(prev[0][k], cur[k]) for k in keys)
        prev[0] = cur

    U, st = P.dev_stream("popauto", cfg.T_d, 5, with_starts=True)
    net.develop(th, spec, U, hook=hook, starts=st)
    A = np.flatnonzero(net.alive)
    fill = net.src[A] < net.cap
    assert (net.Uf[A][fill] != 1.0).any() and (net.tf[A][fill] >= 1).all()
    assert (net.tf[A][fill] <= cfg.stf_tau_max).all()
    net.frozen_flag = True
    f, fl = net.frozen()
    U2, st2 = P.dev_stream("popauto", 120, 9, with_starts=True)
    X = f(U2, st2)
    n2 = copy.deepcopy(net)
    n2.x[:] = 0.0
    n2.uf[:] = n2.Uf
    for t in range(120):
        n2.step(U2[t], reset=bool(st2[t]))
    assert np.allclose(X[-1], n2.x[A])
    assert fl == 2 * net.edges() + 8 * len(A) + 10 * net.edges()


def test_stf_identity_params_equal_plain_net():
    from evo_devo_net.tasks2 import popgym_tasks as P
    base = dict(H=16, W=16, T_d=300, K=25, WIN=10, syn_head=1, task="popauto")
    cfg0, cfg1 = G.Cfg(**base), G.Cfg(stf=1, **base)
    s0 = G.spec_for(cfg0)
    th = 3 * s0.init(1)
    net0 = G.Net(cfg0, 4)
    net0.develop(th, s0, P.dev_stream("popauto", 300, 5))
    net1 = G.Net(cfg1, 4)                               # same structure, U = tau_f = 1
    for k in STRUCT + ("ch",):
        setattr(net1, k, getattr(net0, k).copy())
    f0, _ = net0.frozen()
    f1, _ = net1.frozen()
    U = P.dev_stream("popauto", 200, 8)
    assert np.allclose(f0(U), f1(U))


# ---- --gate-syn: driving / gating synapse types ----
def test_gate_syn_types_only_in_policy_calls_and_frozen_matches_step():
    from evo_devo_net.tasks2 import popgym_tasks as P
    cfg = G.Cfg(H=16, W=16, T_d=400, K=25, WIN=10, syn_head=1, gate=1, gate_syn=1, task="popauto")
    spec = G.spec_for(cfg)
    th = 3 * spec.init(2)
    net = G.Net(cfg, 11)
    keys = STRUCT + ("gt",)
    prev = [{k: getattr(net, k).copy() for k in keys}]

    def hook(n, t, ncall):
        cur = {k: getattr(n, k).copy() for k in keys}
        if ncall == 0:
            assert all(np.array_equal(prev[0][k], cur[k]) for k in keys)
        prev[0] = cur

    net.develop(th, spec, P.dev_stream("popauto", cfg.T_d, 5), hook=hook)
    A = np.flatnonzero(net.alive)
    assert (net.gt[A][net.src[A] == net.cap] == 0).all()   # empty slots are never gating
    assert net.cnt["n_gate_syn_wired"] > 0
    net.frozen_flag = True
    f, fl = net.frozen()
    U = P.dev_stream("popauto", 80, 9)
    X = f(U)
    n2 = copy.deepcopy(net)
    n2.x[:] = 0.0
    for t in range(80):
        n2.step(U[t])
    assert np.allclose(X[-1], n2.x[A])
    Eg = int(((net.gt[A] == 1) & (net.src[A] < net.cap)).sum())
    assert fl == 2 * net.edges() + 8 * len(A) + 5 * Eg


def test_gate_syn_all_driving_equals_plain_net():
    from evo_devo_net.tasks2 import popgym_tasks as P
    base = dict(H=16, W=16, T_d=300, K=25, WIN=10, syn_head=1, task="popauto")
    cfg0, cfg1 = G.Cfg(**base), G.Cfg(gate_syn=1, **base)
    s0 = G.spec_for(cfg0)
    net0 = G.Net(cfg0, 4)
    net0.develop(3 * s0.init(1), s0, P.dev_stream("popauto", 300, 5))
    net1 = G.Net(cfg1, 4)
    for k in STRUCT + ("ch",):
        setattr(net1, k, getattr(net0, k).copy())
    U = P.dev_stream("popauto", 200, 8)
    assert np.allclose(net0.frozen()[0](U), net1.frozen()[0](U))
    G1 = copy.deepcopy(net1)                              # a gating synapse changes the states
    A = np.flatnonzero(G1.alive)
    i = A[np.flatnonzero((G1.src[A] < G1.cap).any(1))[0]]
    G1.gt[i, np.flatnonzero(G1.src[i] < G1.cap)[0]] = 1
    assert not np.allclose(net1.frozen()[0](U), G1.frozen()[0](U))


# ---- learner options: --n-val, --auto-L ----
def test_pop_n_val_and_auto_L_streams():
    from evo_devo_net.tasks2 import popgym_tasks as P
    U, st = P.dev_stream("popauto", 100, 3, with_starts=True, L=8)
    assert U.shape == (100, 6) and np.flatnonzero(st)[:3].tolist() == [0, 17, 34]
    assert np.array_equal(P.dev_stream("popauto", 50, 3), P.dev_stream("popauto", 50, 3, L=52))
    f = lambda X: np.tanh(np.cumsum(X, 0) @ np.random.default_rng(0).normal(size=(6, 40)))
    r = P.evaluate_pop(f, "popauto", seed=5, test=False, n_val=7, L=8)
    assert r["T"] == (P.N_FIT + 7) * 17 and 0 <= r["acc_val"] <= 1
    cfg = G.Cfg(H=16, W=16, T_d=200, K=25, WIN=10, syn_head=1, gate=1, task="popauto", auto_L=4,
                n_val=5)
    spec = G.spec_for(cfg)
    r = G.episode_pop(3 * spec.init(1), spec, cfg, 2)
    assert 0 <= r["score"] <= 1


# ---- --birth-order ----
def test_birth_order_depth_obs_only_and_no_wiring_at_divide():
    from evo_devo_net.tasks2 import popgym_tasks as P
    cfg = G.Cfg(H=16, W=16, T_d=500, K=25, WIN=10, syn_head=1, gate=1, birth_order=1,
                task="popauto", auto_L=8)
    spec = G.spec_for(cfg)
    assert spec.obs_dim == G.OBS_DIM + 4
    th = 3 * spec.init(2)
    net = G.Net(cfg, 3)
    prev = [snap(net)]
    orig = net._new

    def new(y, xx, t):                                   # newborn: no axons, nothing copied
        i = orig(y, xx, t)
        assert (net.src[i] == net.cap).all() and not net.w[i].any()
        return i

    net._new = new

    def hook(n, t, ncall):
        cur = snap(n)
        if ncall == 0:
            assert same(prev[0], cur)
        prev[0] = cur

    net.develop(th, spec, P.dev_stream("popauto", cfg.T_d, 5, L=8), hook=hook)
    A = np.flatnonzero(net.alive)
    kids = A[net.parent[A] >= 0]
    assert len(kids) and (net.depth[kids] == net.depth[net.parent[kids]] + 1).all()
    o, _ = net.observe(A[:5], want_syn=False)
    assert np.allclose(o[:, -4:], G.depth_code(net.depth[A[:5]]))


# ---- evolve small, deploy big: small grid, --fit-alpha, scripts/deploy_genome.py ----
def test_ridge_fixed_matches_eigen_fit_at_same_alpha():
    from evo_devo_net.tasks2 import popgym_tasks as P
    rng = np.random.default_rng(0)
    U, Y, M, E, _ = P.task_stream("popauto", P.N_FIT + 7, 5, 8)
    for N in (30, 900):                                   # primal (N <= T) and dual (N > T)
        X = np.tanh(np.cumsum(U, 0) @ rng.normal(size=(6, N)) * 0.1)
        X = X + 0.1 * rng.normal(size=X.shape)
        k = 4
        Xf, Yf, _ = P._rows(X, Y, M, E, 0, P.N_FIT)
        Xv, Yv, _ = P._rows(X, Y, M, E, P.N_FIT, P.N_FIT + 7)
        e, proj, coef, lam0 = R._basis(Xf, R.Flops())
        T = P._onehot(Yf, k)
        pred = proj(Xv) @ (coef(T - T.mean(0)) / (e + 1e-2 * lam0)[:, None]) + T.mean(0)
        acc = float((pred.argmax(1) == Yv).mean())
        r = P.ridge_acc(X, Y, M, E, n_val=7, n_test=0, fit_alpha=1e-2)
        assert r["acc_val"] == acc and r["alpha"] == 1e-2 and r["flops"] > 0


def test_fit_alpha_changes_fitness_only_not_test():
    cfg0 = G.Cfg(H=16, W=16, in_cols=2, T_d=400, K=50, WIN=10, syn_head=1, gate=1,
                 task="popauto", auto_L=8, n_val=5)
    cfg1 = G.Cfg(**{**cfg0.dict(), "fit_alpha": 1e-2})
    spec = G.spec_for(cfg0)
    th = 3 * spec.init(1)
    t0, t1 = (G.episode_pop(th, spec, c, 0, test=True) for c in (cfg0, cfg1))
    for k in ("acc_test", "acc_val", "alpha", "N", "E", "learn", "readout", "step0_acc_test"):
        assert t0[k] == t1[k], k
    r0, r1 = (G.episode_pop(th, spec, c, 3) for c in (cfg0, cfg1))
    assert (r0["N"], r0["E"], r0["learn"], r0["fwd_dev"]) == (r1["N"], r1["E"], r1["learn"],
                                                                r1["fwd_dev"])
    assert r1["alpha"] == 1e-2 and 0 <= r1["score"] <= 1
    assert r1["readout"] < r0["readout"]


def test_small_grid_train_and_deploy_reproduces_test(tmp_path):
    import os
    import subprocess
    import sys
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    log = str(tmp_path / "sm.log")
    subprocess.run([sys.executable, os.path.join(root, "train_devnet.py"), "--task", "popauto",
                    "--H", "16", "--W", "16", "--in-cols", "2", "--K", "100", "--T-d", "600",
                    "--WIN", "10", "--hidden", "8", "--syn-head", "1", "--gate", "1",
                    "--auto-L", "8", "--n-val", "5", "--fit-alpha", "1e-2", "--iters", "2",
                    "--rs-init", "2", "--pairs", "2", "--eval-seeds", "1", "--workers", "1",
                    "--log", log], check=True, cwd=root, capture_output=True)
    lines = open(log).read().splitlines()
    test = [s for s in lines if s.startswith("TEST")][0]
    assert os.path.exists(log.replace(".log", "_ckpt.npz"))
    sys.path.insert(0, os.path.join(root, "scripts"))
    import deploy_genome as D
    cfg, spec, r, path = D.deploy(log)
    assert (cfg.H, cfg.W, cfg.in_cols, cfg.fit_alpha) == (16, 16, 2, 0.0)
    assert path.endswith("_theta.npy")
    assert f"acc_test {r['acc_test']:.4f}" in test and f"acc_val {r['acc_val']:.4f}" in test
    assert f"| N {r['N']} E {r['E']} " in test
    cfg2, _, r2, _ = D.deploy(log, theta=log.replace(".log", "_ckpt.npz"), H=32, W=32, in_cols=4)
    assert (cfg2.H, cfg2.W, cfg2.in_cols, cfg2.K) == (32, 32, 4, 100) and 0 <= r2["acc_test"] <= 1


# ---- in-context regression: --task iclreg ----
def test_icl_stream_shapes_and_masking():
    from evo_devo_net.tasks2 import icl as I
    U, Y = I.episodes(7, 3, d=4, k=6)
    assert U.shape == (7, 7, 6) and Y.shape == (7,)
    X, y, m = U[..., :4], U[..., 4], U[..., 5]
    assert (m[:, :-1] == 1).all() and (m[:, -1] == 0).all() and (y[:, -1] == 0).all()
    w = np.linalg.lstsq(X[0, :-1], y[0, :-1], rcond=None)[0]     # pairs are y = w.x
    assert np.allclose(X[0, :-1] @ w, y[0, :-1]) and np.isclose(X[0, -1] @ w, Y[0])
    assert np.array_equal(I.episodes(7, 3, 4, 6)[0], U) and not np.array_equal(I.episodes(7, 4, 4, 6)[0], U)
    u, st = I.dev_stream(50, 5, d=4, k=6, with_starts=True)
    assert u.shape == (50, 6) and st.sum() == 8 and st[0] and st[7] and (u[st.nonzero()[0][1:] - 1, 5] == 0).all()
    assert G.input_dim_for(G.Cfg(task="iclreg", icl_d=4)) == 6


def test_icl_nmse_perfect_zero_and_mean_one():
    from evo_devo_net.tasks2 import icl as I
    U, Y = I.episodes(I.N_FIT + I.N_VAL + I.N_TEST, 1)
    assert I.nmse(Y, Y) == 0.0
    assert abs(I.nmse(np.full_like(Y, Y.mean()), Y) - 1.0) < 1e-9
    lsq = np.array([np.linalg.lstsq(u[:-1, :-2], u[:-1, -2], rcond=None)[0] @ u[-1, :-2] for u in U])
    r = I.ridge_nmse(lsq[:, None], Y)                        # readout of a perfect feature
    assert r["nmse_val"] < 1e-6 and r["nmse_test"] < 1e-6
    r = I.ridge_nmse(np.random.default_rng(0).normal(size=(len(Y), 5)), Y)  # noise features
    assert 0.98 < r["nmse_test"] < 1.05
    r = I.evaluate_icl(lambda u: u[:, -1, :-2], seed=2, test=False, fit_alpha=1e-3)
    assert 0.9 < r["nmse_val"] < 1.1 and r["T"] == (I.N_FIT + I.N_VAL) * 21


def test_icl_frozen_query_matches_frozen_stream():
    from evo_devo_net.tasks2 import icl as I
    for kw in ({}, dict(syn_head=1, gate=1, gate_syn=1), dict(syn_head=1, stf=1)):
        cfg = G.Cfg(H=16, W=16, T_d=300, K=25, WIN=10, task="iclreg", icl_d=4, icl_k=6, **kw)
        spec = G.spec_for(cfg)
        net = G.Net(cfg, 3)
        st = I.dev_stream(cfg.T_d, 5, 4, 6, with_starts=True)
        net.develop(3 * spec.init(1), spec, st[0], starts=st[1] if cfg.stf else None)
        assert net.edges() > 0
        U, _ = I.episodes(5, 9, 4, 6)
        q, fs = net.frozen_query(chunk=2)
        f, fs2 = net.frozen()
        assert fs == fs2
        ref = np.stack([f(u)[-1] for u in U])
        assert np.allclose(q(U), ref)


def test_icl_no_writes_after_freeze_and_episode():
    cfg = G.Cfg(H=16, W=16, in_cols=2, T_d=300, K=50, WIN=10, syn_head=1, gate=1, task="iclreg",
                icl_d=4, icl_k=6, fit_alpha=1e-2)
    spec = G.spec_for(cfg)
    th = 3 * spec.init(1)
    r = G.episode_icl(th, spec, cfg, 3)
    assert r["score"] == -r["nmse_val"] and r["alpha"] == 1e-2 and r["readout"] > 0
    assert r["fwd"] > r["fwd_dev"] > 0 and r["learn"] > 0
    t = G.episode_icl(th, spec, cfg, 0, test=True)
    assert t["alpha"] in list(__import__("evo_devo_net.tasks2.icl", fromlist=["x"]).ALPHAS)
    assert np.isfinite(t["nmse_test"]) and np.isfinite(t["step0_nmse_test"])
    assert t == G.episode_icl(th, spec, cfg, 0, test=True)    # deterministic


def test_icl_small_grid_train_and_deploy_reproduces_test(tmp_path):
    import os
    import subprocess
    import sys
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    log = str(tmp_path / "icl.log")
    subprocess.run([sys.executable, os.path.join(root, "train_devnet.py"), "--task", "iclreg",
                    "--H", "16", "--W", "16", "--in-cols", "2", "--K", "100", "--T-d", "600",
                    "--WIN", "10", "--hidden", "8", "--syn-head", "1", "--gate", "1",
                    "--fit-alpha", "1e-2", "--iters", "2", "--rs-init", "2", "--pairs", "2",
                    "--eval-seeds", "1", "--workers", "1", "--log", log],
                   check=True, cwd=root, capture_output=True)
    lines = open(log).read().splitlines()
    assert sum(s.startswith("it ") for s in lines) == 2
    test = [s for s in lines if s.startswith("TEST")][0]
    sys.path.insert(0, os.path.join(root, "scripts"))
    import deploy_genome as D
    cfg, spec, r, path = D.deploy(log)
    assert cfg.task == "iclreg" and cfg.fit_alpha == 0.0 and path.endswith("_theta.npy")
    assert f"nmse_test {r['nmse_test']:.4f} nmse_val {r['nmse_val']:.4f}" in test
    assert f"step0 (seed net, readout only) nmse_test {r['step0_nmse_test']:.4f}" in test
    assert f"| N {r['N']} E {r['E']} " in test


# ---- --in-vec: one input synapse per channel ----
def vec_cfg(**kw):
    base = dict(H=16, W=16, T_d=300, K=25, WIN=10, syn_head=1, task="iclreg", icl_d=2, icl_k=6,
                in_cols=2, in_vec=1)
    base.update(kw)
    return G.Cfg(**base)


def test_invec_default_off_and_init():
    assert G.Cfg().in_vec == 0 and G.Net(G.Cfg(task="iclreg", icl_d=2, H=16, W=16), 1).wu.ndim == 1
    cfg = vec_cfg()
    net = G.Net(cfg, 3)
    A = np.flatnonzero(net.alive)
    inr = net.pos[A, 1] < cfg.in_cols
    assert net.wu.shape == (net.cap, 4)
    assert (net.wu[A[inr]] != 0).all() and (net.wu[A[~inr]] == 0).all()
    assert np.abs(net.wu).max() <= cfg.IN0 / 2 + 1e-12                  # IN0 / sqrt(din)
    nb = G.Net(vec_cfg(w_budget=0.3), 3)
    assert (np.abs(nb.wu).sum(1) <= 0.3 + 1e-12).all()


def test_invec_equals_scalar_when_one_channel():
    from evo_devo_net.tasks2 import icl as I
    for kw in ({}, dict(gate_syn=1), dict(stf=1)):
        c0, c1 = vec_cfg(in_vec=0, **kw), vec_cfg(**kw)
        s0 = G.spec_for(c0)
        n0 = G.Net(c0, 4)
        st = I.dev_stream(300, 5, 2, 6, with_starts=True)
        n0.develop(3 * s0.init(1), s0, st[0], starts=st[1] if c0.stf else None)
        n1 = G.Net(c1, 4)
        for k in STRUCT + ("ch",) + (("gt",) if c0.gate_syn else ()) + (("Uf", "tf") if c0.stf else ()):
            if k != "wu":
                setattr(n1, k, getattr(n0, k).copy())
        n1.wu[:] = 0.0
        A = np.flatnonzero(n0.alive)
        n1.wu[A, n0.ch[A]] = n0.wu[A]
        U, _ = I.episodes(5, 9, 2, 6)
        assert np.allclose(n0.frozen_query()[0](U), n1.frozen_query()[0](U))
        assert np.allclose(n0.frozen()[0](U[0]), n1.frozen()[0](U[0]))


def test_invec_step_forward_matches_manual_and_counts():
    cfg = vec_cfg()
    net = G.Net(cfg, 3)
    A = np.flatnonzero(net.alive)
    rng = np.random.default_rng(0)
    for i in A:                                       # some recurrent synapses
        net.src[i, :2] = rng.choice(A[A != i], 2, replace=False)
        net.w[i, :2] = rng.normal(size=2)
    net.x[A] = rng.normal(size=len(A)) * 0.5
    u = rng.normal(size=4)
    x0, f0 = net.x.copy(), net.cnt["fwd"]
    pre = (net.w[A] * x0[net.src[A]]).sum(1) + net.b[A] + net.wu[A] @ u
    exp = (1 - net.a[A]) * x0[A] + net.a[A] * np.tanh(pre)
    net.step(u)
    assert np.allclose(net.x[A], exp)
    nin = int((net.wu[A] != 0).sum())
    assert nin > 0 and net.cnt["fwd"] - f0 == 2 * net.edges() + 8 * len(A) + 2 * nin


def test_invec_frozen_query_matches_step_loop_and_flops():
    import copy
    from evo_devo_net.tasks2 import icl as I
    for kw in ({}, dict(gate=1, gate_syn=1), dict(stf=1)):
        cfg = vec_cfg(**kw)
        spec = G.spec_for(cfg)
        net = G.Net(cfg, 3)
        st = I.dev_stream(cfg.T_d, 5, 2, 6, with_starts=True)
        net.develop(3 * spec.init(1), spec, st[0], starts=st[1] if cfg.stf else None)
        net.frozen_flag = True
        A = np.flatnonzero(net.alive)
        U, _ = I.episodes(5, 9, 2, 6)
        q, fs = net.frozen_query(chunk=2)
        f, fs2 = net.frozen()
        nin = int((net.wu[A] != 0).sum())
        exp = 2 * net.edges() + 8 * len(A) + 2 * nin
        if cfg.gate_syn:
            exp += 5 * int(((net.gt[A] == 1) & (net.src[A] < net.cap)).sum())
        if cfg.stf:
            exp += 10 * net.edges()
        assert nin > 0 and fs == fs2 == exp
        X = q(U)
        assert np.allclose(X, np.stack([f(u)[-1] for u in U]))
        n2 = copy.deepcopy(net)                       # step loop (dev forward) on episode 0
        n2.x[:] = 0.0
        if cfg.stf:
            n2.uf[:] = n2.Uf
        for t in range(U.shape[1]):
            n2.step(U[0, t])
        assert np.allclose(X[0], n2.x[A])


def test_invec_syn_head_per_input_synapse_only_in_policy_calls():
    from evo_devo_net.tasks2 import icl as I
    cfg = vec_cfg(w_budget=2.0)
    spec = G.spec_for(cfg)
    th = 3 * spec.init(2)
    th[-3:] = [0.0, 2.0, 0.5]                         # edit / cut likely
    net = G.Net(cfg, 11)
    prev = [snap(net)]
    seen = {"n_in_syn": 0}
    orig = net.apply_syn

    def wrapped(i, slots, *a, **k):
        seen["n_in_syn"] += int((np.asarray(slots) >= cfg.FI).sum())
        return orig(i, slots, *a, **k)

    net.apply_syn = wrapped

    def hook(n, t, ncall):
        cur = snap(n)
        if ncall == 0:
            assert same(prev[0], cur), f"changed without a policy call at t={t}"
        A = np.flatnonzero(n.alive)
        assert (np.abs(n.w[A]).sum(1) + np.abs(n.wu[A]).sum(1) <= cfg.w_budget + 1e-9).all()
        assert (np.abs(n.wu) <= cfg.WMAX).all()
        prev[0] = cur

    w0 = net.wu.copy()
    net.develop(th, spec, I.dev_stream(cfg.T_d, 5, 2, 6), hook=hook)
    assert seen["n_in_syn"] > 0
    A = np.flatnonzero(net.alive)
    assert (net.wu[A] != w0[A]).any()
    assert net.cnt["syn_ops"][1:].sum() > 0
    # cost: syn feature flops for one input HN = per own nonzero channel (fresh net)
    net = G.Net(cfg, 11)
    u = I.dev_stream(40, 5, 2, 6)
    for t in range(40):
        net.step(u[t])
    A = np.flatnonzero(net.alive)
    i = int(A[net.inp(A)][0])
    nc = int((net.wu[i] != 0).sum())
    net.frozen_flag = False
    _, fl1 = net.observe(np.array([i]))
    sfl1 = net._syn[1]
    saved = net.wu[i].copy()
    net.wu[i] = 0.0
    _, fl0 = net.observe(np.array([i]))
    sfl0 = net._syn[1]
    net.wu[i] = saved
    W = cfg.WIN
    assert fl1 - fl0 == nc * (8 * W + 2) + 4 * nc + 1
    assert sfl1 - sfl0 == nc * (2 * (W - 1) + 1 + 1)
    # n_syn counts input synapses: one non-gated call on HN i
    n_syn0 = net.cnt["n_syn"]
    nf = int((net.src[i] < net.cap).sum())
    m = np.zeros(N_OPS, bool)
    m[NOOP] = True
    net.policy_call(np.array([i]), th, spec, net.t, op_mask=m)
    assert net.cnt["n_syn"] - n_syn0 == nf + nc


def test_invec_cut_and_edit_one_input_synapse():
    cfg = vec_cfg()
    net = G.Net(cfg, 3)
    A = np.flatnonzero(net.alive)
    i = int(A[net.inp(A)][0])
    w0 = net.wu[i].copy()
    net.apply_syn(i, np.array([cfg.FI + 1, cfg.FI + 2]), np.array([-1, -1]), np.array([0.5, 0.0]),
                  np.array([1, 2]))
    assert np.isclose(net.wu[i, 1], w0[1] + cfg.DW * 0.5) and net.wu[i, 2] == 0.0
    assert net.wu[i, 0] == w0[0] and net.wu[i, 3] == w0[3]
    net.apply_syn(i, np.array([cfg.FI + 2]), np.array([-1]), np.array([0.5]), np.array([1]))
    assert net.wu[i, 2] == 0.0                         # cut synapse is never re-created


# ---- bounded Dyck: --task dyck ----
def test_dyck_generator_depth_bound_and_target_by_stack():
    from evo_devo_net.tasks2 import dyck as D
    for k, m, T in ((4, 8, 40), (2, 4, 30), (3, 2, 7)):
        U, Y, Dp = D.episodes(300, 11, k, m, T, with_depth=True)
        assert U.shape == (300, T, 2 * k) and (U.sum(-1) == 1).all()
        assert Dp.min() >= 0 and Dp.max() <= m and (Dp[:, -1] >= 1).all()
        for u, y, dp in zip(U, Y, Dp):                     # replay with an explicit stack
            st = []
            for t, c in enumerate(u.argmax(-1)):
                if c < k:
                    st.append(c)
                else:
                    assert st and st.pop() == c - k          # close matches the top
                assert len(st) == dp[t] <= m
            assert st and st[-1] == y
        assert Dp.max() == m                               # bound is reached
        assert set(np.unique(Y)) == set(range(k))
    assert np.array_equal(D.episodes(5, 3)[0], D.episodes(5, 3)[0])
    assert not np.array_equal(D.episodes(5, 3)[0], D.episodes(5, 4)[0])
    u, st = D.dev_stream(100, 5, 2, 4, 30, with_starts=True)
    assert u.shape == (100, 4) and st.sum() == 4 and st[0] and st[30]
    assert G.input_dim_for(G.Cfg(task="dyck", dyck_k=3)) == 6


def test_dyck_readout_perfect_feature_and_noise():
    from evo_devo_net.tasks2 import dyck as D
    n = D.N_FIT + D.N_VAL + D.N_TEST
    U, Y = D.episodes(n, 1)
    r = D.ridge_acc(np.eye(4)[Y], Y, 4)
    assert r["acc_val"] == 1.0 and r["acc_test"] == 1.0
    r = D.ridge_acc(np.random.default_rng(0).normal(size=(n, 5)), Y, 4)
    assert r["acc_test"] < 0.35
    r = D.evaluate_dyck(lambda u: u[:, -1], seed=2, test=False, fit_alpha=1e-3)
    assert 0 <= r["acc_val"] <= 1 and r["T"] == (D.N_FIT + D.N_VAL) * 40 and r["readout_flops"] > 0


def test_dyck_frozen_query_matches_frozen_stream_and_episode():
    from evo_devo_net.tasks2 import dyck as D
    cfg = G.Cfg(H=16, W=16, in_cols=2, T_d=300, K=25, WIN=10, syn_head=1, gate=1, gate_syn=1,
                in_vec=1, task="dyck", dyck_k=2, dyck_m=4, dyck_T=12, fit_alpha=1e-2)
    spec = G.spec_for(cfg)
    net = G.Net(cfg, 3)
    net.develop(3 * spec.init(1), spec, D.dev_stream(cfg.T_d, 5, 2, 4, 12))
    assert net.edges() > 0
    U, _ = D.episodes(5, 9, 2, 4, 12)
    q, fs = net.frozen_query(chunk=2)
    f, fs2 = net.frozen()
    assert fs == fs2 and np.allclose(q(U), np.stack([f(u)[-1] for u in U]))
    th = 3 * spec.init(1)
    r = G.episode_dyck(th, spec, cfg, 3)
    assert r["score"] == r["acc_val"] and r["alpha"] == 1e-2 and r["readout"] > 0
    assert r["fwd"] > r["fwd_dev"] > 0 and r["learn"] > 0
    t = G.episode_dyck(th, spec, cfg, 0, test=True)
    assert 0 <= t["acc_test"] <= 1 and 0 <= t["step0_acc_test"] <= 1 and t["alpha"] in list(D.ALPHAS)
    assert t == G.episode_dyck(th, spec, cfg, 0, test=True)


def test_dyck_train_and_deploy_config_roundtrip(tmp_path):
    import os
    import subprocess
    import sys
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    log = str(tmp_path / "dyck.log")
    subprocess.run([sys.executable, os.path.join(root, "train_devnet.py"), "--task", "dyck",
                    "--dyck-k", "3", "--dyck-m", "5", "--dyck-T", "20",
                    "--H", "16", "--W", "16", "--in-cols", "2", "--K", "100", "--T-d", "600",
                    "--WIN", "10", "--hidden", "8", "--syn-head", "1", "--gate", "1",
                    "--fit-alpha", "1e-2", "--iters", "2", "--rs-init", "2", "--pairs", "2",
                    "--eval-seeds", "1", "--workers", "1", "--log", log],
                   check=True, cwd=root, capture_output=True)
    lines = open(log).read().splitlines()
    assert '"game": "DYCK-G1syn+gate"' in lines[0]
    assert sum(s.startswith("it ") for s in lines) == 2
    test = [s for s in lines if s.startswith("TEST")][0]
    sys.path.insert(0, os.path.join(root, "scripts"))
    import deploy_genome as Dp
    cfg, spec, r, path = Dp.deploy(log)
    assert cfg.task == "dyck" and (cfg.dyck_k, cfg.dyck_m, cfg.dyck_T) == (3, 5, 20)
    assert cfg.fit_alpha == 0.0 and G.input_dim_for(cfg) == 6
    assert f"acc_test {r['acc_test']:.4f} acc_val {r['acc_val']:.4f}" in test
    assert f"step0 (seed net, readout only) acc_test {r['step0_acc_test']:.4f}" in test
    assert f"| N {r['N']} E {r['E']} " in test


# ---- --in-gate: drive / gate type bit on input synapses ----
def ig_cfg(**kw):
    return vec_cfg(gate=1, gate_syn=1, in_gate=1, **kw)


def _ig_net(seed=3, T=300):
    from evo_devo_net.tasks2 import icl as I
    cfg = ig_cfg(T_d=T)
    spec = G.spec_for(cfg)
    th = 3 * spec.init(1)
    th[-8] = 3.0                                      # flip logit bias (c2[-1]; gate params last)
    net = G.Net(cfg, seed)
    net.develop(th, spec, I.dev_stream(T, 5, 2, 6))
    return cfg, spec, th, net


def test_ingate_off_identical_and_P():
    c0 = vec_cfg(gate=1, gate_syn=1)
    c1 = ig_cfg()
    s0, s1 = G.spec_for(c0), G.spec_for(c1)
    assert s1.P == s0.P + c0.syn_hidden + 1
    assert not hasattr(G.Net(c0, 1), "gtu")
    n1 = G.Net(c1, 1)
    assert (n1.gtu == 0).all()                         # birth: all drive


def test_ingate_types_only_in_policy_calls_and_flip_happens():
    from evo_devo_net.tasks2 import icl as I
    cfg = ig_cfg()
    spec = G.spec_for(cfg)
    th = 3 * spec.init(1)
    th[-8] = 3.0
    net = G.Net(cfg, 3)
    keys = STRUCT + ("gt", "gtu")
    prev = [{k: getattr(net, k).copy() for k in keys}]

    def hook(n, t, ncall):
        cur = {k: getattr(n, k).copy() for k in keys}
        if ncall == 0:
            assert all(np.array_equal(prev[0][k], cur[k]) for k in keys)
        assert (n.gtu[n.wu == 0] == 0).all()          # no type on absent synapses
        prev[0] = cur

    net.develop(th, spec, I.dev_stream(cfg.T_d, 5, 2, 6), hook=hook)
    assert net.cnt_in_flip > 0 and (net.gtu == 1).any()


def test_ingate_step_matches_manual_and_counts():
    cfg, spec, th, net = _ig_net()
    A = np.flatnonzero(net.alive)
    gi = (net.gtu[A] == 1) & (net.wu[A] != 0)
    assert gi.any()
    rng = np.random.default_rng(1)
    net.x[A] = rng.normal(size=len(A)) * 0.5
    u = rng.normal(size=4)
    x0, f0 = net.x.copy(), net.cnt["fwd"]
    wx = net.w[A] * x0[net.src[A]]
    g = net.gt[A] == 1
    wuu = net.wu[A] * u
    pre = ((np.where(g, 0, wx).sum(1) + np.where(gi, 0, wuu).sum(1))
           * np.prod(np.where(g, 1 / (1 + np.exp(-wx)), 1), 1)
           * np.prod(np.where(gi, 1 / (1 + np.exp(-wuu)), 1), 1) + net.b[A])
    net.step(u)
    assert np.allclose(net.x[A], (1 - net.a[A]) * x0[A] + net.a[A] * np.tanh(pre))
    Eg = int((g & (net.src[A] < net.cap)).sum())
    nin = int((net.wu[A] != 0).sum())
    assert net.cnt["fwd"] - f0 == 2 * net.edges() + 8 * len(A) + 5 * Eg + 2 * nin + 5 * int(gi.sum())


def test_ingate_frozen_query_matches_step_loop_and_flops():
    import copy
    from evo_devo_net.tasks2 import icl as I
    cfg, spec, th, net = _ig_net()
    net.frozen_flag = True
    A = np.flatnonzero(net.alive)
    gi = (net.gtu[A] == 1) & (net.wu[A] != 0)
    U, _ = I.episodes(5, 9, 2, 6)
    q, fs = net.frozen_query(chunk=2)
    f, fs2 = net.frozen()
    Eg = int(((net.gt[A] == 1) & (net.src[A] < net.cap)).sum())
    assert fs == fs2 == (2 * net.edges() + 8 * len(A) + 5 * Eg + 2 * int((net.wu[A] != 0).sum())
                         + 5 * int(gi.sum()))
    X = q(U)
    assert np.allclose(X, np.stack([f(u)[-1] for u in U]))
    n2 = copy.deepcopy(net)
    n2.x[:] = 0.0
    for t in range(U.shape[1]):
        n2.step(U[0, t])
    assert np.allclose(X[0], n2.x[A])
    n3 = copy.deepcopy(net)                           # the gate types matter
    n3.gtu[:] = 0
    assert not np.allclose(n3.frozen_query()[0](U), X)


def test_ingate_feature_and_head_cost_counted():
    cfg, spec, th, net = _ig_net()
    s0 = G.spec_for(vec_cfg(gate=1, gate_syn=1))
    assert spec.syn_flops == s0.syn_flops + 2 * cfg.syn_hidden + 1 + 12 + 5
    A = np.flatnonzero(net.alive)
    i = int(A[net.inp(A)][0])
    nc = int((net.wu[i] != 0).sum())
    net.frozen_flag = False
    net.observe(np.array([i]))
    f = net._syn[0][3]
    sl = net._syn[0][1]
    assert np.array_equal(f[sl >= cfg.FI, -1], net.gtu[i, net.wu[i] != 0])
    sfl1 = net._syn[1]
    c0 = vec_cfg(gate=1, gate_syn=1)
    n0 = __import__("copy").deepcopy(net)
    n0.cfg, n0.ig = c0, False
    n0.observe(np.array([i]))
    assert sfl1 - n0._syn[1] == nc


# ---- --task parity and --task suite ----
def test_parity_generator_target_and_stream():
    from evo_devo_net.tasks2 import parity as Q
    U, Y = Q.episodes(200, 3, n=3, tau=4, T=12)
    assert U.shape == (200, 12, 1) and set(np.unique(U)) <= {-1.0, 1.0}
    b = (U[..., 0] > 0).astype(int)
    assert np.array_equal(Y, b[:, 5:8].sum(1) % 2)
    assert 0.35 < Y.mean() < 0.65
    u, st = Q.dev_stream(50, 1, 3, 4, 12, with_starts=True)
    assert u.shape == (50, 1) and st.sum() == 5 and st[0] and st[12]
    r = Q.evaluate_parity(lambda V: np.eye(2)[((V[:, 5:8, 0] > 0).sum(1) % 2)], seed=2, n=3, tau=4,
                          T=12)
    assert r["acc_test"] == 1.0 and r["acc_val"] == 1.0
    r = Q.evaluate_parity(lambda V: V[:, -1], seed=2, n=3, tau=4, T=12)
    assert r["acc_test"] < 0.6 and r["T"] == (Q.N_FIT + Q.N_VAL + Q.N_TEST) * 12


def test_parity_episode_runs_and_test_deterministic():
    cfg = G.Cfg(H=16, W=16, in_cols=2, T_d=200, K=25, WIN=10, syn_head=1, gate=1, task="parity",
                par_n=2, par_tau=2, par_T=8, fit_alpha=1e-2)
    spec = G.spec_for(cfg)
    assert G.input_dim_for(cfg) == 1
    th = 3 * spec.init(1)
    r = G.episode_parity(th, spec, cfg, 3)
    assert r["score"] == r["acc_val"] and r["fwd"] > r["fwd_dev"] > 0 and r["readout"] > 0
    t = G.episode_parity(th, spec, cfg, 0, test=True)
    assert 0 <= t["acc_test"] <= 1 and 0 <= t["step0_acc_test"] <= 1
    assert t == G.episode_parity(th, spec, cfg, 0, test=True)


def _suite_cfg(**kw):
    base = dict(H=16, W=16, in_cols=4, T_d=200, K=25, WIN=10, syn_head=1, gate=1, gate_syn=1,
                in_vec=1, in_gate=1, task="suite", suite="iclreg,dyck,parity", icl_d=2, icl_k=4,
                dyck_k=2, dyck_m=3, dyck_T=6, par_n=2, par_tau=1, par_T=5, fit_alpha=1e-2)
    base.update(kw)
    return G.Cfg(**base)


def _patch_ref(monkeypatch, cfg):
    from evo_devo_net.tasks2 import suite_ref as SR
    for t, lr, lg in (("iclreg", 1.0, 0.1), ("dyck", 0.5, 0.0), ("parity", 0.5, 0.0)):
        monkeypatch.setitem(SR.L_RAND, SR.task_key(cfg, t), [lr, lr - 0.05, lr - 0.1, lr - 0.15, lr - 0.2])
        monkeypatch.setitem(SR.L_REF, SR.task_key(cfg, t), lg)


def test_suite_ref_interp_and_s():
    from evo_devo_net.tasks2 import suite_ref as SR
    k = "parity n9 tau9 T99"
    SR.L_RAND[k] = [0.5, 0.4, 0.3, 0.2, 0.1]
    SR.L_REF[k] = 0.0
    try:
        assert np.isclose(SR.l_rand(k, 64), 0.4) and np.isclose(SR.l_rand(k, 8), 0.5)
        assert np.isclose(SR.l_rand(k, 4096), 0.1) and np.isclose(SR.l_rand(k, 32 * 2 ** 0.5), 0.45)
        assert np.isclose(SR.s_norm(k, 64, 0.4), 0.0) and np.isclose(SR.s_norm(k, 64, 0.0), 1.0)
    finally:
        del SR.L_RAND[k], SR.L_REF[k]
    for key in SR.L_REF:                         # every shipped entry has a table row
        assert len(SR.L_RAND[key]) == len(SR.REF_N)


def test_suite_dev_stream_union_channels_round_robin():
    cfg = _suite_cfg()
    assert G.suite_dims(cfg) == [4, 4, 1] and G.input_dim_for(cfg) == 9
    U, st = G.suite_dev_stream(cfg, 200, 7, with_starts=True)
    assert U.shape == (200, 9) and st.dtype == bool
    lens, off = [5, 6, 5], [(0, 4), (4, 8), (8, 9)]
    t, j = 0, 0
    while t < 200:                               # episodes in order iclreg, dyck, parity, ...
        assert st[t]
        blk = U[t:t + lens[j]]
        a, b = off[j]
        assert not np.any(np.delete(blk, np.arange(a, b), 1)) and np.any(blk[:, a:b])
        t += lens[j]
        j = (j + 1) % 3
    assert st.sum() == len(np.flatnonzero(st)) and np.array_equal(U, G.suite_dev_stream(cfg, 200, 7))


def test_suite_episode_score_is_mean_s_and_frozen(monkeypatch):
    cfg = _suite_cfg()
    _patch_ref(monkeypatch, cfg)
    spec = G.spec_for(cfg)
    th = 3 * spec.init(1)
    calls = []
    orig = G.Net.develop

    def dev(self, *a, **k):
        calls.append(1)
        return orig(self, *a, **k)
    monkeypatch.setattr(G.Net, "develop", dev)
    r = G.episode_suite(th, spec, cfg, 3)
    assert len(calls) == 1                        # ONE development per evaluation
    assert set(r["per"]) == {"iclreg", "dyck", "parity"}
    assert np.isclose(r["score"], np.mean([r["per"][t]["s_val"] for t in r["per"]]))
    from evo_devo_net.tasks2 import suite_ref as SR
    for t, d in r["per"].items():
        assert np.isclose(d["s_val"], SR.s_norm(SR.task_key(cfg, t), r["N"], d["L_val"]))
    assert r["fwd"] > r["fwd_dev"] > 0 and r["readout"] > 0 and r["learn"] > 0
    t1 = G.episode_suite(th, spec, cfg, 0, test=True)
    assert set(t1["step0_per"]) == set(r["per"]) and "s_test" in t1
    assert np.isclose(t1["s_test"], np.mean([t1["per"][t]["s_test"] for t in t1["per"]]))
    assert t1 == G.episode_suite(th, spec, cfg, 0, test=True)


def test_suite_member_scoring_sees_only_own_channels(monkeypatch):
    cfg = _suite_cfg(suite="dyck,parity")
    _patch_ref(monkeypatch, cfg)
    seen = []

    def q(U):
        seen.append(U.copy())
        return U[:, -1]
    G._suite_score(q, cfg, 50, [1, 2], False, 1e-2)
    assert seen[0].shape[-1] == 5 and not seen[0][..., 4:].any() and seen[0][..., :4].any()
    assert not seen[1][..., :4].any() and seen[1][..., 4:].any()


def test_parity_invec_one_channel_runs():
    cfg = G.Cfg(H=16, W=16, in_cols=2, T_d=200, K=25, WIN=10, syn_head=1, gate=1, gate_syn=1,
                in_vec=1, in_gate=1, task="parity", par_n=2, par_tau=2, par_T=8, fit_alpha=1e-2)
    spec = G.spec_for(cfg)
    r = G.episode_parity(3 * spec.init(1), spec, cfg, 3)
    assert 0 <= r["acc_val"] <= 1 and r["E_in"] >= 0


def test_suite_train_logs_per_task_and_test(tmp_path):
    import os
    import subprocess
    import sys
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    log = str(tmp_path / "suite.log")
    subprocess.run([sys.executable, os.path.join(root, "train_devnet.py"), "--task", "suite",
                    "--suite", "iclreg,parity", "--icl-d", "2", "--icl-k", "10", "--H", "8", "--W", "8",
                    "--in-cols", "2", "--K", "50", "--T-d", "200", "--WIN", "10", "--hidden", "4",
                    "--syn-head", "1", "--gate", "1", "--fit-alpha", "1e-2", "--iters", "1",
                    "--rs-init", "2", "--pairs", "1", "--ga-mu", "1", "--eval-seeds", "1",
                    "--workers", "1", "--log", log], check=True, cwd=root, capture_output=True)
    lines = open(log).read().splitlines()
    assert '"game": "SUITE[iclreg,parity]-G1syn+gate"' in lines[0]
    it = [s for s in lines if s.startswith("it 0 ")][0]
    assert "iclreg L " in it and "parity L " in it and "s_val" in it
    test = [s for s in lines if s.startswith("TEST")][0]
    assert "iclreg L_test" in test and "parity L_test" in test and "step0 s_test" in test


# ---------------------------------------------------------------- --sel-stab (game D1 SEL-STAB)
def ss_cfg(**kw):
    return vec_cfg(gate=1, gate_syn=1, in_gate=1, sel_stab=1, **kw)


def test_selstab_default_off_identical():
    from evo_devo_net.tasks2 import icl as I
    assert G.Cfg().sel_stab == 0
    c0, c1 = ig_cfg(), ig_cfg(wire_lam=9.0, wire_tries=3)   # lam/tries unused without sel_stab
    spec = G.spec_for(c0)
    assert G.spec_for(c1).P == spec.P == G.spec_for(ss_cfg()).P
    th = 3 * spec.init(1)
    nets = [G.Net(c, 3) for c in (c0, c1)]
    for n in nets:
        n.develop(th, spec, I.dev_stream(300, 5, 2, 6))
    assert same(snap(nets[0]), snap(nets[1])) and "wire_fl" not in nets[0].cnt


def _wire_net(H=16, W=16, lam=4.0, seed=1):
    cfg = G.Cfg(H=H, W=W, task="iclreg", icl_d=2, icl_k=6, in_cols=2, sel_stab=1, wire_lam=lam,
                FI=16, R=2)
    net = G.Net(cfg, seed)
    for y in range(H):                                       # fill the grid (DIVIDE path)
        for x in range(W):
            if net.occ[y, x] < 0:
                net._new(y, x, 0)
    return cfg, net


def test_selstab_weights_random_signmixed_and_far_sources():
    cfg, net = _wire_net()
    i = int(net.occ[8, 8])
    ws, far = [], 0
    for t in range(1, 40):
        net.src[i] = net.cap
        net.w[i] = 0.0
        ok = net.apply_op(i, WIRE, 0, 0.0, 1.0, t)          # g = 1, n = 8
        assert ok
        f = net.src[i] < net.cap
        assert f.sum() == 8 and len(set(net.src[i, f])) == 8 and i not in net.src[i, f]
        d = np.abs(net.pos[net.src[i, f]] - net.pos[i]).max(1)
        far += int((d > cfg.R).sum())
        ws += net.w[i, f].tolist()
    ws = np.array(ws)
    assert (ws > 0).mean() > 0.3 and (ws < 0).mean() > 0.3
    assert len(np.unique(np.round(ws, 9))) == len(ws)
    assert abs(ws.std() * np.sqrt(cfg.FI) - 1.0) < 0.2       # w = g N(0,1)/sqrt(FI), g = 1
    assert far > 0
    # scale g = 1 + amt
    net.src[i] = net.cap
    net.w[i] = 0.0
    net.apply_op(i, WIRE, 0, -0.5, 1.0, 5)
    w05 = net.w[i, net.src[i] < net.cap].copy()
    net.src[i] = net.cap
    net.w[i] = 0.0
    net.apply_op(i, WIRE, 0, 0.0, 1.0, 5)
    assert np.allclose(w05, 0.5 * net.w[i, net.src[i] < net.cap])


def test_selstab_distance_law():
    cfg, net = _wire_net(H=32, W=32, lam=3.0)
    i = int(net.occ[16, 16])
    ds = []
    for t in range(1, 300):
        net.src[i] = net.cap
        net.apply_op(i, WIRE, 0, 0.0, -1.0, t)               # n = 1
        ds.append(np.abs(net.pos[net.src[i, 0]] - net.pos[i]).max())
    ds = np.array(ds)
    # full grid: P(d) ~ 8d exp(-d/3), mean ~ 5.5 for d <= 15
    dd = np.arange(1, 16)
    p = 8 * dd * np.exp(-dd / 3.0)
    assert abs(ds.mean() - (dd * p).sum() / p.sum()) < 0.6


def test_selstab_cost_counted_and_only_in_policy_calls():
    from evo_devo_net.tasks2 import icl as I
    cfg = ss_cfg()
    spec = G.spec_for(cfg)
    th = 3 * spec.init(1)
    net = G.Net(cfg, 3)
    keys = STRUCT + ("gt",)
    prev = [{k: getattr(net, k).copy() for k in keys}]

    def hook(n, t, ncall):
        cur = {k: getattr(n, k).copy() for k in keys}
        if ncall == 0:
            assert all(np.array_equal(prev[0][k], cur[k]) for k in keys)
        prev[0] = cur

    net.develop(th, spec, I.dev_stream(cfg.T_d, 5, 2, 6), hook=hook)
    assert net.cnt["ops"][WIRE] > 0 and net.cnt["wire_made"] > 0
    assert net.cnt["wire_fl"] >= net.cnt["wire_try"] * (24 + cfg.FI)
    # wire_fl is part of pol (learn): pol - wire_fl == policy flops counted per call
    assert net.cnt["pol"] > net.cnt["wire_fl"] > 0
    # no WIRE allowed -> no recurrent synapse ever created
    m = np.ones(N_OPS, bool)
    m[WIRE] = False
    n2 = G.Net(cfg, 3)
    n2.develop(th, spec, I.dev_stream(cfg.T_d, 5, 2, 6), op_mask=m)
    assert (n2.src[n2.alive] == n2.cap).all() and n2.cnt["wire_fl"] == 0


# ---- food/poison foraging: --task forage ----
def test_forage_world_sensors_teacher_and_reference_controllers():
    from evo_devo_net.tasks2 import forage as FO
    assert FO.DIN == 38 and G.input_dim_for(G.Cfg(task="forage")) == 38
    tr = FO.Trials(400, 3, 0)
    u = tr.sense()
    assert u.shape == (400, 38) and np.abs(u).max() <= 1.0 and set(np.unique(u[:, -2:])) <= {-1.0, 1.0}
    assert 0.35 < (tr.w > 0).mean() < 0.65                       # about half food
    t2 = FO.Trials(400, 3, 0)
    t2.cue = -t2.cue                                             # worth_odd: flipping cue flips worth
    w2 = FO.teacher().worth(t2.f, np.broadcast_to(t2.cue[:, None, :], t2.f.shape[:2] + (FO.C,)))
    assert (np.sign(w2) == -np.sign(tr.w)).mean() > 0.95 and np.corrcoef(w2.ravel(), tr.w.ravel())[0, 1] < -0.99
    g = tr.ghat()                                                # finite-difference check of direction
    h = 1e-5
    fd = np.stack([(tr.value(tr.a + [h, 0]) - tr.value(tr.a - [h, 0])) / (2 * h),
                   (tr.value(tr.a + [0, h]) - tr.value(tr.a - [0, h])) / (2 * h)], -1)
    big = np.linalg.norm(fd, axis=1) > 0.5
    assert np.allclose(g[big] / np.linalg.norm(g[big], axis=1, keepdims=True),
                       fd[big] / np.linalg.norm(fd[big], axis=1, keepdims=True), atol=1e-4)
    assert (np.linalg.norm(g, axis=1) < 1).all()
    a0 = tr.a.copy()
    tr.move(np.full((400, 2), 10.0))                             # speed clipped to STEP
    assert np.allclose(np.linalg.norm(tr.a - a0, axis=1)[(a0 < 0.9).all(1)], FO.STEP)
    te, bl = FO.run_policy(200, 1, 4, "teacher").mean(), FO.run_policy(200, 1, 4, "blind").mean()
    assert te > 0.3 and abs(bl) < 0.15 and te > 3 * bl
    u, st = FO.dev_stream(250, 5, with_starts=True)
    assert u.shape == (250, 38) and st.sum() == 3 and st[0] and st[100] and st[200]


def test_forage_pipeline_teacher_readout_and_closed_loop():
    from evo_devo_net.tasks2 import forage as FO
    r = FO.evaluate_forage(lambda B: (lambda u: u), seed=2, test=False, fit_alpha=1e-3)
    assert r["alpha"] == 1e-3 and "score_test" not in r and r["T"] == (FO.N_FIT + FO.N_VALX + FO.N_VAL) * 100
    assert abs(r["r2_val"]) < 0.1 and abs(r["score_val"]) < 0.1    # cue-blind linear sensors: no steering


def test_forage_frozen_batch_matches_frozen_query_and_episode():
    from evo_devo_net.tasks2 import forage as FO
    for extra in (dict(gate_syn=1, in_vec=1), dict(gate_syn=1, in_vec=1, in_gate=1), dict()):
        cfg = G.Cfg(H=16, W=16, in_cols=2, T_d=300, K=25, WIN=10, syn_head=1, gate=1, task="forage",
                    fit_alpha=1e-2, **extra)
        spec = G.spec_for(cfg)
        net = G.Net(cfg, 3)
        net.develop(3 * spec.init(1), spec, FO.dev_stream(cfg.T_d, 5))
        _, U, _, _ = FO.run_open(None, 4, 9, 1)
        U = U[:, :15]
        q, fs = net.frozen_query(chunk=2)
        ms, fs2 = net.frozen_batch()
        step = ms(4)
        for t in range(U.shape[1]):
            x = step(U[:, t])
        assert fs == fs2 and np.allclose(q(U), x)
    th = 3 * spec.init(1)
    r = G.episode_forage(th, spec, cfg, 3)
    assert r["score"] == r["score_val"] and r["alpha"] == 1e-2 and r["readout"] > 0
    assert r["fwd"] > r["fwd_dev"] > 0 and r["learn"] > 0 and -1 < r["score"] < 1


def test_forage_train_and_deploy_roundtrip(tmp_path):
    import os
    import subprocess
    import sys
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    log = str(tmp_path / "icl.log")
    subprocess.run([sys.executable, os.path.join(root, "train_devnet.py"), "--task", "iclreg",
                    "--icl-d", "2", "--icl-k", "6", "--H", "8", "--W", "8", "--in-cols", "8", "--K", "100",
                    "--T-d", "300", "--WIN", "10", "--hidden", "8", "--syn-head", "1", "--gate", "1",
                    "--gate-syn", "1", "--in-vec", "1", "--fit-alpha", "1e-2", "--iters", "1",
                    "--rs-init", "2", "--pairs", "1", "--eval-seeds", "1", "--workers", "1", "--log", log],
                   check=True, cwd=root, capture_output=True)
    sys.path.insert(0, os.path.join(root, "scripts"))
    import deploy_genome as Dp
    cfg, spec, r, path = Dp.deploy(log, task="forage")          # ICL genome, unchanged, on forage
    assert cfg.task == "forage" and G.input_dim_for(cfg) == 38 and spec.P == G.spec_for(
        G.Cfg(**{**cfg.dict(), "task": "iclreg"})).P
    assert -1 < r["score_test"] < 1 and "step0_score_test" in r and r["teacher_test"] > 0.3
    flog = str(tmp_path / "forage.log")
    subprocess.run([sys.executable, os.path.join(root, "train_devnet.py"), "--task", "forage",
                    "--H", "8", "--W", "8", "--in-cols", "2", "--K", "100", "--T-d", "300", "--WIN", "10",
                    "--hidden", "8", "--syn-head", "1", "--gate", "1", "--fit-alpha", "1e-2", "--iters", "1",
                    "--rs-init", "2", "--pairs", "1", "--eval-seeds", "1", "--workers", "1", "--log", flog],
                   check=True, cwd=root, capture_output=True)
    lines = open(flog).read().splitlines()
    assert '"game": "FORAGE-G1syn+gate"' in lines[0]
    assert any(s.startswith("it 0 top_parent score_val") for s in lines)
    assert any(s.startswith("TEST top parent") and "score_test" in s for s in lines)


def test_forage_poison_mode():
    from evo_devo_net.tasks2 import forage as FO
    assert FO.input_dim("poison") == 19 and G.input_dim_for(G.Cfg(task="forage", forage_mode="poison")) == 19
    tr = FO.Trials(50, 1, 0, "poison")
    assert np.array_equal(tr.w[:, 0], tr.cue[:, 0]) and np.array_equal(tr.w[:, 1], -tr.cue[:, 0])
    assert tr.sense().shape == (50, 19)
    assert FO.run_policy(100, 1, 4, "teacher", "poison").mean() > 0.3
    cfg = G.Cfg(H=8, W=8, in_cols=2, T_d=200, K=50, WIN=10, syn_head=1, gate=1, task="forage",
                forage_mode="poison", fit_alpha=1e-2, in_vec=1)
    spec = G.spec_for(cfg)
    assert spec.P == G.spec_for(G.Cfg(**{**cfg.dict(), "forage_mode": "multi"})).P
    r = G.episode_forage(3 * spec.init(1), spec, cfg, 2)
    assert -1 < r["score"] < 1 and r["teacher_val"] > 0.3
