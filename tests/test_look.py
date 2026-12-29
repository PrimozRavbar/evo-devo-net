"""Game LOOK AGAIN LATER (--look 1, devnet/look.py)."""
import hashlib
import json
import os
import sys

import numpy as np
import pytest

from evo_devo_net.devnet import closed as C
from evo_devo_net.devnet import game as G
from evo_devo_net.devnet import look as LK
from evo_devo_net.devnet import trykeep as TK
from evo_devo_net.devnet.policy import INTERVALS, interval_idx
from evo_devo_net.tasks2 import closedloop as CLP

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_trykeep import cfg_, theta as tk_theta  # noqa: E402


def lcfg(**kw):
    return cfg_(look=1, **kw)


def theta(c, seed=1, iv=None, oiv=None, scale=3.0):
    """Random old part (accept bias 0) + random look part; iv / oiv: fixed synapse / draw interval index (weights 0)."""
    sp = G.spec_for(c)
    old = tk_theta(G.spec_for(cfg_()), seed, scale)
    rng, h, sh = np.random.default_rng([seed, 7]), c.hidden, 4
    Vm, W, b = rng.standard_normal(sh) * 2, rng.standard_normal((sh, 2)) * 2, np.zeros(2)
    Wo, bo = rng.standard_normal(h), np.zeros(1)
    z = lambda k: (k - 2) * 0.5493                                       # atanh(0.5) steps: bin centres, roughly  # noqa: E731
    if iv is not None:
        W[:, 1], b[1] = 0, z(iv) * (1.6 if iv in (0, 4) else 0.8)
    if oiv is not None:
        Wo[:], bo[0] = 0, z(oiv) * (1.6 if oiv in (0, 4) else 0.8)
    th = np.r_[old, Vm, W.ravel(), b, Wo, bo]
    assert len(th) == sp.P
    return th, sp


def grow(c, th, sp, seed=5, spy=None):
    n = G.Net(c, seed)
    n.rec = []
    if spy:
        spy(n)
    C.live(n, CLP.make("breakout", 3), c.T_d, None, 6, th, sp)
    return n


def digest(n):
    h = hashlib.sha256()
    for k in ("alive", "pos", "a", "b", "wu", "src", "w", "fo", "birth", "x", "tk_x", "tk_u", "tk_sx", "tk_qu"):
        h.update(np.ascontiguousarray(getattr(n, k)).tobytes())
    h.update(json.dumps(n.rec).encode())
    return h.hexdigest()[:16]


@pytest.mark.parametrize("kw,want", [
    ({}, ("f14d09bb24425161", "61e0e2267ba2433e", 325, 236578.0, 653427.0, 191128.0, 16, 13)),
    (dict(hidden=4, offer_tk=16, K=40),
     ("819898a75c551cb3", "a9e0f6f25603ece9", 205, 3239361.0, 3904714.0, 896430.0, 144, 253))])
def test_flag_off_bit_identical_to_306da69(kw, want, monkeypatch):
    """Net, recorded decisions, yoked twin, P and every cost counter as on commit 306da69 (before --look existed)."""
    monkeypatch.setattr(TK, "BATCH", False)                 # the exact reference path; batched = reference: test_cands_evolve
    c = cfg_(**kw)
    assert G.Cfg().look == 0 and G.Cfg().look_arm == ""
    sp = G.spec_for(c)
    n = grow(c, tk_theta(sp), sp)
    k = n.cnt
    y = TK.yoked(c, 5, n.rec, 1)
    assert (digest(n), digest(y), sp.P, k["obs"], k["pol"], k["fwd"], n.N, n.edges()) == want
    assert not any(q.startswith("lk_") for q in k) and not hasattr(n, "lk_m")


def test_interval_bins_and_declared_init():
    z = np.linspace(-6, 6, 2001)
    i = interval_idx(z)
    assert INTERVALS == (1, 2, 4, 8, 16) and set(i) == set(range(5)) and (np.diff(i) >= 0).all()
    assert interval_idx(np.zeros(1))[0] == 2 and interval_idx(np.array([-1e9, 1e9])).tolist() == [0, 4]
    c = lcfg()
    sp, s0 = G.spec_for(c), G.spec_for(cfg_())
    assert sp.P == s0.P + 23 and sp.n_look == 23
    old = tk_theta(s0)
    th = sp.map_theta(old)
    assert np.array_equal(th[:s0.P], old) and np.array_equal(th[s0.P:], sp.look_init()) and np.array_equal(sp.init(3)[s0.P:], sp.look_init())
    n = grow(c, th, sp)
    assert n.cnt["lk_iv"].sum() == n.cnt["lk_iv"][2] > 0 and n.cnt["lk_oiv"].sum() == n.cnt["lk_oiv"][2] > 0
    assert (n.lk_m != 0).any() or (n.lk_mu != 0).any()


class Watch:
    """Follows every policy call: which synapses are held, shown, written."""
    def __init__(self, n):
        self.n, self.looks, self.nd, self.off, self.off_cost, self.births = n, {}, 0, {}, 0, 0
        n.look_age = {}
        obs, app, off = LK.observe, n.apply_syn, n._offer_cands
        self.restore = lambda: setattr(LK, "observe", obs)

        def observe(net, ids):
            if net is not n:
                return obs(net, ids)
            held = {int(i): (n.src[i].copy(), n.wu[i].copy(), n.lk_m[i].copy(), n.lk_mu[i].copy(), n.lk_d[i].copy(),
                             n.lk_du[i].copy()) for i in ids}
            r = obs(net, ids)
            S = n._syn[0]
            for q, i in enumerate(ids):
                src, wu, m, mu, d, du = held[int(i)]
                k = n.lk_c[i]
                want = {int(s) for s in np.flatnonzero(src < n.cap) if d[s] <= k} | \
                       {int(c_) + n.cfg.FI for c_ in np.flatnonzero(wu) if du[c_] <= k}
                got = set() if S is None else set(S[1][S[0] == q].tolist())
                assert got == want                                       # shown = due, nothing else
                if S is not None and n.cfg.look_arm == "":
                    for s, f in zip(S[1][S[0] == q], S[3][S[0] == q]):
                        assert f[-1] == (mu[s - n.cfg.FI] if s >= n.cfg.FI else m[s])
                self.nd += int((src < n.cap).sum() + (wu != 0).sum()) - len(want)
            return r
        LK.observe = observe

        def apply(i, slots, *a, **k):
            c = n.lk_c[i]
            for s in slots:                                              # the last look was exactly the chosen interval ago
                v = n.lk_du[i, s - n.cfg.FI] if s >= n.cfg.FI else n.lk_d[i, s]
                assert v - c in INTERVALS
                self.looks.setdefault((int(i), int(n.birth[i]), int(s)), []).append(int(c))
            return app(i, slots, *a, **k)
        n.apply_syn = apply

        def cands(i, t):
            self.off.setdefault((int(i), int(n.birth[i])), []).append(int(n.lk_c[i]))
            return off(i, t)
        n._offer_cands = cands


def watched(c, th, sp, seed=5):
    w = []
    try:
        n = grow(c, th, sp, seed, spy=lambda n: w.append(Watch(n)))
    finally:
        w[0].restore()
    return n, w[0]


@pytest.mark.parametrize("iv,oiv", [(0, 0), (1, 3), (2, 2), (3, 1), (4, 4)])
def test_chosen_interval_is_respected(iv, oiv):
    c = lcfg(T_d=1500, K=30)
    n, w = watched(c, *theta(c, iv=iv, oiv=oiv))
    assert np.flatnonzero(n.cnt["lk_iv"]).tolist() == [iv] and np.flatnonzero(n.cnt["lk_oiv"]).tolist() == [oiv]
    gaps = [np.diff(v) for v in w.off.values() if len(v) > 1]
    assert (iv, oiv) == (4, 4) or gaps
    assert all((g == INTERVALS[oiv]).all() for g in gaps)                # draws: every oiv calls exactly
    gaps = np.concatenate([np.diff(v) for v in w.looks.values()] + [np.zeros(0, int)])
    assert iv == 4 or (gaps == INTERVALS[iv]).mean() > 0.5               # other gaps: the slot got a new synapse in between
    assert (w.nd == 0) == (iv == 0)


def test_mixed_intervals_every_synapse_not_due_is_untouched():
    c = lcfg(T_d=2000, K=30)
    th, sp = theta(c)
    changed = []

    def spy(n):
        orig = n.policy_call

        def call(ids, *a, **k):
            old = {int(i): (n.src[i].copy(), n.w[i].copy(), n.wu[i].copy(), n.lk_m[i].copy(), n.lk_mu[i].copy(), n.lk_d[i].copy(),
                            n.lk_du[i].copy(), n.birth[i]) for i in ids}
            orig(ids, *a, **k)
            for i, (src, wr, wu, m, mu, d, du, b) in old.items():
                if not n.alive[i] or n.birth[i] != b:
                    continue
                q = np.flatnonzero((src < n.cap) & (d > n.lk_c[i]))
                q = q[n.src[i, q] == src[q]]
                gone = np.flatnonzero((src < n.cap) & (d > n.lk_c[i]) & (n.src[i] != src))
                assert all(not n.alive[j] or n.birth[j] == n.t for j in src[gone])        # only a dead source removes it
                u = np.flatnonzero((wu != 0) & (du > n.lk_c[i]))
                assert np.array_equal(n.w[i, q], wr[q]) and np.array_equal(n.wu[i, u], wu[u])
                assert np.array_equal(n.lk_m[i, q], m[q]) and np.array_equal(n.lk_d[i, q], d[q])
                assert np.array_equal(n.lk_mu[i, u], mu[u]) and np.array_equal(n.lk_du[i, u], du[u])
                changed.append(len(q) + len(u))
        n.policy_call = call
    n = grow(c, th, sp, spy=spy)
    assert sum(changed) > 100 and (n.cnt["lk_iv"] > 0).sum() >= 3
    A = np.flatnonzero(n.alive)                                          # running sums = direct sums
    assert np.allclose(n.lk_s[A, 0], np.abs(n.w[A]).sum(1)) and np.allclose(n.lk_s[A, 1], np.abs(n.wu[A]).sum(1))


def test_interval_1_shows_and_costs_like_try_and_keep():
    """Interval 1 for all, m never read: the same net as TRY-AND-KEEP; cost = its cost + the bookkeeping by hand."""
    c0, c = cfg_(), lcfg()
    th, sp = theta(c, iv=0, oiv=0)
    s0 = G.spec_for(c0)
    th[s0.P:s0.P + 4] = 0.0
    a, held, orig = grow(c0, th[:s0.P], s0), [0], LK.observe

    def observe(net, ids):
        held[0] += int((net.src[ids] < net.cap).sum())                   # recurrent synapses held at a call
        return orig(net, ids)
    LK.observe = observe
    try:
        b = grow(c, th, sp)
    finally:
        LK.observe = orig
    for k in ("src", "alive", "pos", "fo"):
        assert np.array_equal(getattr(a, k), getattr(b, k)), k
    for k in ("w", "wu", "a", "b"):                                      # the running sums round differently (1e-16)
        assert np.allclose(getattr(a, k), getattr(b, k), rtol=0, atol=1e-9), k
    q, k = a.cnt, b.cnt
    assert k["n_syn"] == q["n_syn"] == k["lk_checks"] and k["fwd"] == q["fwd"]
    # policy: 2 hidden + 6 per HN call; 2 sh + 2 (2 sh + 1) + 6 per look
    assert k["pol"] - q["pol"] == q["calls"] * (2 * 8 + 6) + q["n_syn"] * (8 + 18 + 6)
    # obs: + bookkeeping + 1 per look (read m) - 2 per held recurrent synapse (its sum and count are kept, not recomputed)
    assert k["obs"] - q["obs"] == k["lk_fl"] + k["n_syn"] - 2 * held[0]


def test_cost_of_one_call_by_hand():
    """One HN with 3 recurrent (1 due) and 4 input (2 due) synapses: every counter against numbers written out here."""
    c = lcfg(offer_tk=8)
    th, sp = theta(c, iv=3, oiv=3)
    n = G.Net(c, 5)
    u = np.random.default_rng(0)
    for _ in range(200):
        n.step(u.random(n.din))
    i = int(np.flatnonzero(n.alive & (n.pos[:, 1] == 0))[0])
    js = [int(j) for j in np.flatnonzero(n.alive) if j != i][:3]
    n.src[i, :3], n.w[i, :3] = js, [0.5, -0.4, 0.3]
    n.fo[js] += 1
    n.lk_s[i, 0] = 1.2
    ch = np.flatnonzero(n.wu[i])
    assert len(ch) == 4
    n.lk_d[i, :3], n.lk_du[i, ch] = [1, 2, 9], [0, 1, 5, 2]             # call counter goes 0 -> 1: 1 rec, 2 inputs due
    n.lk_o[i] = 2                                                        # no draw
    n.lk_m[i, 0] = 0.7
    n.lk_st[i] = 0.1, 0.2, 0.3
    k = n.cnt
    z = {q: k[q] for q in ("obs", "pol", "n_syn", "lk_fl", "offer_cands")}
    w0 = n.w[i].copy(), n.wu[i].copy()
    P, box = 8, n._box(i)[0].size
    acts = []
    app = n.apply_syn
    n.apply_syn = lambda i, slots, srcs, dz, act, *a, **kw: (acts.extend(np.asarray(act).tolist()), app(i, slots, srcs, dz, act, *a, **kw))
    n.policy_call(np.array([i]), th, sp, n.t)
    edits, cuts = acts.count(1), acts.count(2)
    assert len(acts) == 3 == k["n_syn"] - z["n_syn"] and k["offer_cands"] == z["offer_cands"]
    pair = lambda m: m * (2 * P + 6 * P + 15 + 10)                       # reads, 3 products, normalise, source stats  # noqa: E731
    syn = pair(1) + 3 * 1 + 3 * 1 + pair(2) + 3 * 2 + 3                  # + fan-out (rec), row writes, + m reads
    hn = (15 + 2 * P + 5) + 3 * 1 + (4 * 2 + 1) + box + 30 + 11
    book = 1 + 3 * 7 + 2 + 2 + 2 + 3 * 3 + 4 * edits + 2 * cuts          # counter, check, stored stats x 2, draw?, writes, sums
    cut_rec = int(n.src[i, 0] == n.cap)
    die = k["ops"][7]
    assert not die and k["lk_fl"] - z["lk_fl"] == book
    assert k["obs"] - z["obs"] == syn + hn + book + cut_rec              # a recurrent cut also updates a fan-out (1)
    h, sh = 8, 4
    hn_pol = 2 * (17 * h + h * 8) + 2 * h + 8 + 3 * 6 + 30 + 12 * 8 + (2 * h + 6) + (2 * h * sh + sh)
    syn_pol = (2 * 6 * sh + sh + 2 * sh + 2 * sh * 3 + 3 + 48 + 12 + 10) + (2 * sh + 2 * (2 * sh + 1) + 6)
    assert k["pol"] - z["pol"] == hn_pol + 3 * syn_pol
    assert np.array_equal(n.w[i, 1:3], w0[0][1:3]) and np.array_equal(n.wu[i, ch[2:]], w0[1][ch[2:]])
    assert n.lk_d[i, 0] == 9 or cut_rec
    assert n.lk_d[i, 1:3].tolist() == [2, 9] and n.lk_du[i, ch[2:]].tolist() == [5, 2]


def test_new_synapses_start_fresh_and_are_due_next_call():
    c = lcfg(T_d=1500, K=30)
    th, sp = theta(c)
    seen, orig = [], LK.made

    def made(net, i, k, is_u):
        orig(net, i, k, is_u)
        seen.append(1)
        assert (net.lk_mu[i, k], net.lk_du[i, k]) == (0, 0) if is_u else (net.lk_m[i, k], net.lk_d[i, k]) == (0, 0)
    LK.made = made
    try:
        n = grow(c, th, sp)
    finally:
        LK.made = orig
    assert len(seen) == n.cnt["offer_made"] + n.cnt["offer_made_in"] > 20 and n.cnt["lk_new"] >= len(seen)


def test_yoked_twin_keeps_counts_and_look_numbers():
    c = lcfg(T_d=2000, K=30)
    th, sp = theta(c)
    n = grow(c, th, sp)
    looks = sum(len(e["rec"]) + len(e["inp"]) for e in n.rec)
    for d in (1, 2):
        y = TK.yoked(c, 5, n.rec, d)                                     # asserts N and fan-in after every call
        A = np.flatnonzero(n.alive)
        assert np.array_equal(y.alive, n.alive) and np.array_equal((y.src[A] < y.cap).sum(1), (n.src[A] < n.cap).sum(1))
        assert np.array_equal((y.wu[A] != 0).sum(1), (n.wu[A] != 0).sum(1)) and np.array_equal(y.b, n.b)
        assert y.cnt["lk_iv"].sum() == looks and np.array_equal(y.cnt["lk_iv"], n.cnt["lk_iv"])
        assert not np.array_equal(y.src, n.src) and y.yk["due"] < 0.1 * looks


@pytest.mark.parametrize("arm", ["mperm", "mzero"])
def test_memory_control_arms(arm):
    c = lcfg(T_d=1500, K=30, look_arm=arm)
    th, sp = theta(c)
    base = grow(lcfg(T_d=1500, K=30), th, sp)
    ok, orig = [], LK._shown

    def shown(net, i, M, held, due, key):
        v = orig(net, i, M, held, due, key)
        assert len(v) == due.sum() and set(v) <= (set(M[i, held]) if arm == "mperm" else {0.0})
        ok.append(not np.array_equal(v, M[i, held[due]]))
        return v
    LK._shown = shown
    try:
        n = grow(c, th, sp)
    finally:
        LK._shown = orig
    assert sum(ok) > 10 and (n.lk_mu != 0).any() and (n.cnt["lk_iv"] > 0).sum() >= 2
    assert n.edges() != base.edges() or not np.array_equal(n.w, base.w)
    with pytest.raises(AssertionError):
        G.Net(cfg_(look_arm=arm), 0)


def test_episode_reports_looks():
    c = lcfg(n_val=1)
    th, sp = theta(c)
    r = C.episode_closed(th, sp, c, 5)
    s = r["look"]
    assert s["looks"] == sum(s["iv"]) and s["draws"] == sum(s["oiv"]) <= s["hn_calls"] and "looks/synapse" in LK.log_str([s, s])


def test_trainer_warm_start_and_log_line(tmp_path, monkeypatch):
    """train_devnet.py --look 1 from a theta without --look, toy Breakout (its fixed TEST seed replaced)."""
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    import train_devnet as D
    monkeypatch.setattr(C, "N_TEST", 1)
    monkeypatch.setattr(C, "CLOSED_TEST_SEED", 11)
    c = lcfg(T_d=300, K=30, n_val=1)
    sp, s0 = G.spec_for(c), G.spec_for(cfg_())
    old = tk_theta(s0)
    np.save(tmp_path / "i_theta.npy", old)
    assert np.array_equal(D.load_init_theta(str(tmp_path / "i_theta.npy"), sp.P, sp), sp.map_theta(old))
    fl = {k: v for k, v in c.dict().items() if v != getattr(G.Cfg(), k)}
    fl.update(iters=1, pairs=1, ga_mu=2, eval_seeds=1, workers=1, seed=0, init_theta=str(tmp_path / "i_theta.npy"), log=str(tmp_path / "x.log"))
    monkeypatch.setattr(sys, "argv", ["x"] + [z for k, v in fl.items() for z in ("--" + k.replace("_", "-"), str(v))])
    D.main()
    it = [x for x in open(tmp_path / "x.log") if x.startswith("it 0")]
    assert len(it) == 1 and "look intervals 1/2/4/8/16: synapses " in it[0] and len(np.load(tmp_path / "x_theta.npy")) == sp.P
