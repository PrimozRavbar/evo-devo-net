"""Game TRY-AND-KEEP (--offer 8 --offer-tk P): flag-off identity, same-episode pairs, features vs brute force, cost
counted, policy-only writes, yoked twin (CONTROL) keeps N / fan-in per call, motors never die."""
import hashlib
import os
import sys

import numpy as np
import pytest

from evo_devo_net.devnet import closed as C
from evo_devo_net.devnet import game as G
from evo_devo_net.devnet import trykeep as TK
from evo_devo_net.devnet.policy import DIE, N_OPS, NOOP
from evo_devo_net.tasks2 import closedloop as CLP

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KEYS = ("alive", "pos", "occ", "a", "b", "wu", "src", "w", "fo", "birth")


def cfg_(**kw):
    d = dict(H=12, W=12, T_d=800, K=60, syn_head=1, task="breakout", in_cols=4, in_vec=1, in_layout="group", in_C=4,
             hidden=8, n_seed_out=6, n_val=2, protect_io=1, offer=8, offer_tk=8, tk_every=8)
    d.update(kw)
    return G.Cfg(**d)


def theta(sp, seed=1, scale=3.0, acc=0.0):
    th = scale * sp.init(seed)
    th[-2] = acc
    return th


class Tape:
    """Breakout that records per env step (u read by the net, episode id)."""
    def __init__(self, seed):
        self.e, self.u, self.ep, self.k = CLP.make("breakout", seed), [], [], -1

    def reset(self):
        self.k += 1
        self.cur = self.e.reset()
        self.u.append(self.cur)
        self.ep.append(self.k)
        return self.cur

    def step(self, y):
        u, r, d = self.e.step(y)
        self.cur = u
        self.pend = (u, d)
        if not d:
            self.u.append(u)
            self.ep.append(self.k)
        return u, r, d


def grow(c, seed=5, th=None, rec=False, spy=None):
    sp = G.spec_for(c)
    n = G.Net(c, seed)
    if rec:
        n.rec = []
    tape = Tape(3)
    X, D, B = [], [], []
    st = n.step

    def step(u, reset=False):
        A = np.flatnonzero(n.alive)
        s = np.zeros(n.cap)
        s[A] = (n.w[A] * n.x[n.src[A]]).sum(1) + n.wu[A] @ u
        st(u, reset)
        X.append(n.x[:-1].copy())
        D.append(s)
        B.append(n.birth.copy())
    n.step = step
    if spy:
        spy(n, tape, X, D)
    C.live(n, tape, c.T_d, None, 6, theta(sp) if th is None else th, sp)
    return n, tape, X, D


@pytest.mark.parametrize("name,kw,want", [
    ("plain", {}, ("af6e7e35596e455a", 287, 495028.0, 77349.0, 6, 4)),
    ("offer", dict(offer=8), ("f07e40f9d94ef1b2", 317, 858168.0, 59967.0, 3, 0)),
    ("offer_gate", dict(offer=8, gate=1, gate_syn=1, in_gate=1, protect_io=1),
     ("fe7a8f4bb47f4760", 351, 826812.0, 149306.0, 16, 0)),
    ("twocomp", dict(gate=1, twocomp=1), ("32e3e23215466a2f", 330, 552756.0, 199728.0, 11, 14))])
def test_flag_off_bit_identical_to_2be08d1(name, kw, want):
    """Digests of net + history, P, learn, fwd, N, E recorded on commit 2be08d1 (before this flag existed)."""
    c = cfg_(**{**dict(T_d=500, K=25, WIN=10, n_val=3, offer=0, protect_io=0, offer_tk=0), **kw})
    assert G.Cfg().offer_tk == 0
    sp = G.spec_for(c)
    th = 3 * sp.init(1)
    r = C.episode_closed(th, sp, c, 5)
    n = G.Net(c, 5)
    C.live(n, CLP.make(c.task, 3), c.T_d, None, 6, th, sp)
    h = hashlib.sha256()
    for k in ("alive", "pos", "a", "b", "wu", "src", "w", "fo", "birth", "hist", "uhist", "x"):
        h.update(np.ascontiguousarray(getattr(n, k)).tobytes())
    assert (h.hexdigest()[:16], sp.P, r["learn"], r["fwd"], r["N"], r["E"]) == want


def test_pairs_are_adjacent_same_episode_and_sparse():
    got = []
    orig = TK.after_step

    def spy(net, A, u):
        new = net._tk_new
        orig(net, A, u)
        if new is not None:
            k, ch = new[0], new[1]
            got.append((net.t, ch, net.tk_u[ch][:, :, k].copy(), A, net.tk_x[A][:, :, k].copy()))
    TK.after_step = spy
    try:
        c = cfg_()
        n, tape, X, D = grow(c)
    finally:
        TK.after_step = orig
    assert len(got) == n.cnt["tk_pairs"] > 40 and max(tape.ep) > 5
    ts = [g[0] for g in got]
    assert len({t // c.tk_every for t in ts}) == len(ts)                 # at most one pair per block
    for t, ch, u2, A, x3 in got:
        assert t >= 1 and tape.ep[t - 1] == tape.ep[t]                   # same episode, adjacent
        assert np.array_equal(u2, np.stack([tape.u[t - 1][ch], tape.u[t][ch]], 1))
        assert np.array_equal(x3[:, 1], X[t][A]) and np.allclose(x3[:, 2], D[t][A], atol=1e-12)
    old = [g for g in got if (n.birth[g[3]] < g[0] - 1).all()]
    assert old and all(np.array_equal(g[4][:, 0], X[g[0] - 1][g[3]]) for g in old)


def _pearson(a, b):
    if len(a) < 2 or a.var() <= TK.VAR0 or b.var() <= TK.VAR0:
        return 0.0
    return float(np.mean((a - a.mean()) * (b - b.mean())) / (a.std() * b.std()))


def test_features_match_brute_force_and_are_local(monkeypatch):
    monkeypatch.setattr(TK, "BATCH", False)                 # the exact reference path; batched = reference: test_cands_evolve
    c = cfg_()
    ts, checked = [], dict(rec=0, inp=0, young=0, cand=0)
    orig_after, orig_feat, orig_offer = TK.after_step, TK.features, TK.offer_feats

    def after(net, A, u):
        new = net._tk_new is not None
        orig_after(net, A, u)
        if new:
            ts.append(net.t)
    box = {}

    def feats(net, i, ids, w, is_u):
        f, fl = orig_feat(net, i, ids, w, is_u)
        t_, X, D = box["tape"], box["X"], box["D"]
        for r, j in enumerate(ids):
            b0 = max(net.birth[i], 0 if is_u else net.birth[j])
            seeds = net.birth[i] == 0 and (is_u or net.birth[j] == 0)
            T = np.array([t for t in ts if seeds or t > b0][-c.offer_tk:], int)
            post, drv = np.array([X[t][i] for t in T]), np.array([D[t][i] for t in T])
            pre = lambda t: t_.u[t][j] if is_u else (X[t][j] if seeds or t > net.birth[j] else 0.0)  # noqa: E731
            now, lag = np.array([pre(t) for t in T]), np.array([pre(t - 1) for t in T])
            want = [_pearson(now, post), _pearson(lag, post), _pearson(now, drv)]
            assert np.allclose(f[r, 1:4], want, atol=1e-5), (i, j, is_u, f[r], want)
            assert f[r, 4] == (0 if is_u else min((net.src[net.alive] == j).sum() / c.FI, 2.0))
            assert f[r, 5] == float(is_u) and f[r, 0] == (np.broadcast_to(w, len(ids))[r])
            checked["inp" if is_u else "rec"] += 1
            checked["young"] += int(not seeds and len(T) >= 2)
        return f, fl

    def offer(net, i, cands):
        f, fl = orig_offer(net, i, cands)
        assert f.shape == (len(cands), TK.TK_FEAT) and (f[:, 0] == 0).all()
        far = [(k, j, 99) for k, j, _ in cands]                          # distance is not shown
        assert np.array_equal(f, orig_offer(net, i, far)[0])
        checked["cand"] += len(cands)
        return f, fl
    TK.after_step, TK.features, TK.offer_feats = after, feats, offer
    try:
        n, _, _, _ = grow(c, spy=lambda net, tape, X, D: box.update(tape=tape, X=X, D=D))
    finally:
        TK.after_step, TK.features, TK.offer_feats = orig_after, orig_feat, orig_offer
    assert min(checked.values()) > 50, checked
    # locality: other HNs' traces, positions of the source and channels not asked for do not matter
    i = next(i for i in np.flatnonzero(n.alive) if (n.src[i] < n.cap).sum() >= 1)
    sl = np.flatnonzero(n.src[i] < n.cap)
    ids = n.src[i, sl]
    f0 = TK.features(n, i, ids, n.w[i, sl], False)[0]
    oth = np.setdiff1d(np.arange(n.cap), np.r_[ids, i])
    n.tk_x[oth], n.tk_sx[oth], n.tk_qx[oth], n.tk_u[:] = 9.0, 9.0, 99.0, 5.0
    n.pos[ids], n.da = 0, 7.0
    assert np.array_equal(f0, TK.features(n, i, ids, n.w[i, sl], False)[0])


def test_policy_shapes_and_dopamine_obs():
    c = cfg_()
    sp = G.spec_for(c)
    assert sp.obs_dim == 17 and sp.syn_feat == TK.TK_FEAT and sp.offer_feat == TK.TK_FEAT and not sp.gate
    n, _, _, _ = grow(c)
    n.da = 0.37
    o, _ = TK.observe(n, np.flatnonzero(n.alive))
    assert (o[:, 16] == 0.37).all() and np.isfinite(o).all()
    assert (n.hist == 0).all() and (n.uhist == 0).all()                  # no uncounted dense history


def test_cost_is_counted():
    """Every feature evaluation is charged at least its raw arithmetic (3 products of 2n + reads 2n), storage at least
    one write per stored value, and all of it is in learn = obs + pol."""
    c = cfg_()
    raw = dict(corr=0.0, store=0.0)
    o1, o2 = TK.pair_corr, TK.on_step

    def pc(net, i, ids, is_u):
        f, fl = o1(net, i, ids, is_u)
        t0 = net.tk_c0 if is_u else net.tk_h0
        k = np.minimum(c.offer_tk, net.tk_n - np.maximum(net.tk_h0[i], t0[np.asarray(ids, int)]))
        lo = 8 * k[k >= 2].sum()
        assert fl >= lo
        raw["corr"] += lo
        return f, fl

    def os_(net, A, d, u):
        o2(net, A, d, u)
        if net._tk_new is not None:
            raw["store"] += 3 * len(A) + 2 * len(net._tk_new[1])
    TK.pair_corr, TK.on_step = pc, os_
    try:
        n, _, _, _ = grow(c)
    finally:
        TK.pair_corr, TK.on_step = o1, o2
    k, sp = n.cnt, G.spec_for(c)
    assert raw["corr"] > 0 and k["tk_corr"] >= raw["corr"] and k["tk_store"] >= raw["store"]
    assert k["obs"] >= k["tk_corr"] + k["tk_store"] + 3 * c.T_d           # + dopamine EMA
    assert k["obs"] == k["tk_fl"] + 3 * c.T_d
    assert k["pol"] >= (sp.flops + sp.syn_hn_flops) * k["calls"] + sp.syn_flops * k["n_syn"] + sp.offer_flops * k["offer_cands"]
    r = C.episode_closed(theta(sp), sp, c, 5)
    assert r["learn"] == r["obs"] + r["pol"] and r["obs"] > 0


def test_every_change_is_a_policy_decision():
    """All writes happen inside apply_op / apply_syn, and with NOOP + refuse all + keep all the net never changes."""
    c = cfg_()
    sp = G.spec_for(c)
    snap = lambda n: {k: getattr(n, k).copy() for k in KEYS}  # noqa: E731
    same = lambda a, b: all(np.array_equal(a[k], b[k]) for k in KEYS)  # noqa: E731
    n = G.Net(c, 5)
    st = dict(last=snap(n))

    def wrap(name):
        orig = getattr(n, name)

        def f(*a, **k):
            assert same(st["last"], snap(n)), f"changed outside the writers before {name}"
            r = orig(*a, **k)
            st["last"] = snap(n)
            return r
        setattr(n, name, f)
    wrap("apply_op")
    wrap("apply_syn")
    C.live(n, CLP.make("breakout", 3), c.T_d, None, 6, theta(sp), sp)
    assert same(st["last"], snap(n)) and n.cnt["offer_made"] > 0 and n.cnt["syn_ops"][2] > 0
    th = np.zeros(sp.P)
    th[-2] = -60.0
    keep = sum(int(np.prod(s)) for s in sp.shapes[:8])
    th[keep:keep + 3] = (0.0, -60.0, -60.0)                              # c2: no edit, no cut
    n = G.Net(dataclass_replace(c, op_off=((1 << N_OPS) - 1) & ~(1 << NOOP) & ~(1 << 3) & ~(1 << 4)), 5)
    s0 = snap(n)
    C.live(n, CLP.make("breakout", 3), c.T_d, None, 6, th, sp)
    assert same(s0, snap(n)) and n.cnt["calls"] > 0 and n.cnt["offer_cands"] > 0


def dataclass_replace(c, **kw):
    return G.Cfg(**{**c.dict(), **kw})


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_yoked_twin_keeps_n_and_fan_in_per_call(seed):
    c = cfg_()
    sp = G.spec_for(c)
    n, _, _, _ = grow(c, th=theta(sp, seed), rec=True)
    assert len(n.rec) == n.cnt["calls"] > 50 and sum(len(e["made"][0]) for e in n.rec) > 20
    tw = [TK.yoked(c, 5, n.rec, d) for d in (0, 0, 1)]                   # asserts N and the caller's fan-in every call
    A = np.flatnonzero(n.alive)
    fi = lambda m: (m.src[A] < m.cap).sum(1)  # noqa: E731
    for t in tw:
        for k in ("alive", "pos", "birth", "a", "b"):
            assert np.array_equal(getattr(t, k), getattr(n, k)), k
        assert np.array_equal(fi(t), fi(n)) and np.array_equal((t.wu != 0).sum(1), (n.wu != 0).sum(1))
        for i in A:                                                      # valid net
            s = t.src[i][t.src[i] < t.cap]
            assert len(set(s)) == len(s) and i not in s and t.alive[s].all()
        assert np.array_equal(np.bincount(t.src[A].ravel(), minlength=t.cap + 1)[A], t.fo[A])
    assert np.array_equal(tw[0].src, tw[1].src) and np.array_equal(tw[0].w, tw[1].w)
    assert not np.array_equal(tw[0].src, tw[2].src) and not np.array_equal(tw[0].src, n.src)


def test_recording_does_not_change_the_run():
    c = cfg_()
    a, b = grow(c)[0], grow(c, rec=True)[0]
    assert all(np.array_equal(getattr(a, k), getattr(b, k)) for k in KEYS) and a.cnt["obs"] == b.cnt["obs"]


def test_motors_never_die_and_all_groups_seeded():
    c = cfg_()
    sp = G.spec_for(c)
    m, g = C.motor_groups(G.Net(c, 5), 6)
    assert set(g) == set(range(6))
    th = theta(sp)
    k = int(np.flatnonzero(sp.hn_ops == DIE)[0])
    o = sum(int(np.prod(s)) for s in sp.shapes[:3])
    th[o + k] += 30.0                                                    # b2: the policy always chooses DIE
    n, _, _, _ = grow(c, th=th)
    assert n.cnt["ops"][DIE] > 50 and n.alive[m].all() and set(C.motor_groups(n, 6)[1]) == set(range(6))
    for kw in (dict(protect_io=0), dict(n_seed_out=5), dict(offer=0), dict(gate=1), dict(gate_syn=1)):
        with pytest.raises(AssertionError):
            G.Net(cfg_(**kw), 0)


def test_check_script_calibration_twin_and_resume(tmp_path):
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    import tryandkeep_check as K
    a, b = K.tracker(), K.tracker(3)
    assert a.N == b.N <= 256 and a.edges() == b.edges() and not np.array_equal(a.src, b.src)
    assert np.array_equal((a.src < a.cap).sum(1), (b.src < b.cap).sum(1))
    assert np.array_equal((a.wu != 0).sum(1), (b.wu != 0).sum(1))
    assert K.score(a, 5, 10)["ret"] > K.score(a, 5, 10, True)["ret"]
    p = str(tmp_path / "x.log")
    calls = []
    f = lambda: calls.append(1) or dict(ret=1.0)  # noqa: E731
    K.Log(p).unit("u", f)
    assert K.Log(p).unit("u", f)["ret"] == 1.0 and len(calls) == 1


def test_check_script_steps_1_to_3_tiny(tmp_path, monkeypatch):
    """Code path only, on a tiny config and other env seeds (not the pre-check)."""
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    import tryandkeep_check as K
    for k, v in dict(CFG=cfg_(T_d=300), N_POL=2, N_SEL=2, N_FRESH=3, DEV_SEED=11, SEL_SEED=12, FRESH_SEED=13).items():
        monkeypatch.setattr(K, k, v)
    p = str(tmp_path / "t.log")
    monkeypatch.setattr(sys, "argv", ["x", "--steps", "1,2,3", "--draws", "2", "--log", p])
    K.main()
    data = [x for x in open(p) if x.startswith("DATA")]
    assert len(data) == 2 + 2 + 2 * 3 and "RESULT TRY-AND-KEEP pre-check" in open(p).read()
    os.remove(str(tmp_path / "t_rec0.pkl"))                              # recorded development lost: regrown
    lines = [x for x in open(p) if '"CONTROL_twin_d1_p0"' not in x]
    open(p, "w").writelines(lines)
    K.main()                                                             # resumes: only the missing unit is redone
    again = [x for x in open(p) if x.startswith("DATA")]
    strip = lambda L: sorted(x.split(', "sec"')[0] for x in L)  # noqa: E731
    assert strip(again) == strip(data)
