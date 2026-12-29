"""Game CHOOSE RANGE (--offer-range 1, devnet/reach.py)."""
import json
import os
import sys

import numpy as np
import pytest

from evo_devo_net.devnet import closed as C
from evo_devo_net.devnet import game as G
from evo_devo_net.devnet import reach as RG
from evo_devo_net.devnet import trykeep as TK

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_look import digest, grow, lcfg  # noqa: E402
from test_look import theta as look_theta  # noqa: E402
from test_trykeep import cfg_, theta as tk_theta  # noqa: E402


def rtheta(c, seed=1, scale=3.0, bias=0.0, old=None):
    """Random old genome + random output weights: varied reaches."""
    sp = G.spec_for(c)
    if old is None:
        old = look_theta(lcfg(), seed)[0] if c.look else tk_theta(G.spec_for(cfg_()), seed)
    th = sp.map_theta(old)
    th[-9:-1] = scale * np.random.default_rng([seed, 8]).standard_normal(8)
    th[-1] = bias
    return th, sp


@pytest.mark.parametrize("kw,want", [
    ({}, ("c2894c95a028d7cc", "f858be88b9dbfb54", 348, 187110.0, 324493.0, 183796.0, 17, 5)),
    (dict(T_d=1500, K=30), ("8520e41260f979ef", "05fa0541990b17e0", 348, 377802.0, 849756.0, 258888.0, 15, 4))])
def test_flag_off_with_look_bit_identical_to_20de9ef(kw, want, monkeypatch):
    """Without --look: tests/test_look.py test_flag_off_bit_identical_to_306da69."""
    monkeypatch.setattr(TK, "BATCH", False)                 # the exact reference path; batched = reference: test_cands_evolve
    assert G.Cfg().offer_range == 0
    c = lcfg(**kw)
    th, sp = look_theta(c)
    n = grow(c, th, sp)
    k = n.cnt
    assert (digest(n), digest(TK.yoked(c, 5, n.rec, 1)), sp.P, k["obs"], k["pol"], k["fwd"], n.N, n.edges()) == want
    assert not any(x.startswith("rg_") for x in k) and "reach" not in n.rec[0]


@pytest.mark.parametrize("look,frm", [(0, 325), (1, 325), (1, 348)])
def test_zero_weights_give_todays_net_and_only_the_learn_cost_differs(look, frm):
    c0, c = cfg_(look=look, T_d=1500, K=30), cfg_(look=look, T_d=1500, K=30, offer_range=1)
    s0, sp = G.spec_for(c0), G.spec_for(c)
    old = look_theta(lcfg())[0] if frm == 348 else tk_theta(G.spec_for(cfg_()))
    assert len(old) == frm and sp.P == s0.P + 9 and s0.P == (348 if look else 325)
    th0, th = s0.map_theta(old), sp.map_theta(old)
    assert np.array_equal(th[:-9], th0) and not th[-9:].any() and not sp.init(3)[-9:].any()
    a, b = grow(c0, th0, s0), grow(c, th, sp)
    draws = b.cnt["rg_draws"].sum()
    assert set(e.pop("reach") for e in b.rec) <= {4.0, None} and digest(a) == digest(b) and b.cnt["rg_draws"][4] == draws > 10
    for k in a.cnt:
        if k not in ("pol", "offer_fl"):
            assert np.array_equal(a.cnt[k], b.cnt[k]), k
    assert b.cnt["pol"] - a.cnt["pol"] == b.cnt["offer_fl"] - a.cnt["offer_fl"] == b.cnt["rg_fl"] == draws * RG.draw_cost(b)
    if look:
        assert draws == b.cnt["lk_draws"] < b.cnt["lk_calls"]


@pytest.mark.parametrize("bad", [324, 334, 340])
def test_other_sizes_are_refused(bad):
    with pytest.raises(ValueError):
        G.spec_for(lcfg(offer_range=1)).map_theta(np.zeros(bad))


def big(H=32, **kw):
    """A full grid: every try inside it finds an HN."""
    c = cfg_(H=H, W=H, offer_range=1, **kw)
    n = G.Net(c, 5)
    for q in range(n.cap):
        y, x = divmod(q, H)
        if n.occ[y, x] < 0:
            n._new(y, x, 0)
    return n


def at(n, y, x):
    return int(n.occ[y, x])


@pytest.mark.parametrize("z,r", [(-30, 1), (0, 4), (30, 16)])
def test_limit_16_at_32x32_and_shape_of_the_draw(z, r):
    lam = RG.length(np.array([float(z)]))[0]
    assert lam == r and RG.length(np.array([-1e9, 1e9])).tolist() == [1.0, 16.0]
    n = big()
    i = at(n, 4, 24)
    loc, far, full = [], [], 0
    for t in range(1500):
        c = n._offer_cands(i, t, lam)[0]
        d = [x[2] for x in c]
        full += len(c) == 8                                              # outside the input region: 6 local, then 2 long-range
        assert all(np.abs(n.pos[j] - n.pos[i]).max() == q for (_, j, q) in c)
        if len(c) == 8:
            loc += d[:6]
            far += d[6:]
    assert max(loc) == r and min(far) >= 1 and full > 500
    if r == 16:
        assert max(far) > 16                                             # the limit is on the length, not on the distance
    if r == 1:                                                           # 8 neighbours only: long-range tries give P ~ d exp(-d)
        assert np.mean(far) < 3.2
    p = RG.table(n, lam)
    assert len(p) == 31 and p[-1] == pytest.approx(1) and p[1] / p[0] == pytest.approx(1 + 2 * np.exp(-1 / lam))
    assert (r != 4) or np.array_equal(p, n.ocdf)


@pytest.mark.parametrize("r", [1, 4, 16])
def test_cost_of_one_draw_by_hand(r):
    """12x12 grid, hidden 8, M 8, only the seed HNs alive: most tries hit an empty cell or miss the grid. All tries are charged."""
    n = G.Net(cfg_(offer_range=1), 5)
    c, i = n.cfg, int(np.flatnonzero(n.alive & (n.pos[:, 1] == 0))[0])
    n.wu[i, n._in_mask(i)[:2]] = 0.0                                     # room for input offers
    seen, ring = [], n._ring
    n._ring = lambda *a: (seen.append(1), ring(*a))[1]
    cands, tries, fl = n._offer_cands(i, 7, float(r))
    F = len(seen)                                                        # long-range tries
    u, msk, have, I = n._u(7, 50_000_000 + i, 4 * 4 + 2 * 2 * 4 + 2 * 4)[-8:], n._in_mask(i), set(), 0
    for x in u:                                                          # input tries, drawn again by hand
        if len(have) == 2:
            break
        I += 1
        ch = msk[int(x * len(msk))]
        if n.wu[i, ch] == 0:
            have.add(ch)
    assert have == {j for k, j, _ in cands if k == 1} and I >= 2
    L = tries - F - I
    assert 4 <= L <= 16 and 2 <= F <= 8 and tries > len(cands)
    # local: uniform 12, cell 4, occupied 1, not yet a source FI + M; long: 2 uniforms, table search 4, cell 12 + 4 + 1, FI + M;
    # input: uniform 12, channel 3, empty 1, M
    assert fl == L * (12 + 4 + 1 + c.FI + 8) + F * (24 + 4 + 12 + 4 + 1 + c.FI + 8) + I * (12 + 3 + 1 + 8)
    extra = RG.drew(n, i, float(r), cands, tries)
    assert extra == (2 * 8 + 1) + 16 + 4 + 3 * 11 + 12 == 82             # output; tanh, power; scale, round; table of 11 distances
    k = n.cnt
    assert (k["rg_draws"][r], k["rg_cands"][r], k["rg_tries"][r], k["rg_fl"], k["rg_len"]) == (1, len(cands), tries, 82, r)


def test_input_offers_do_not_depend_on_the_reach():
    n = big(12)
    for i in [at(n, y, x) for y in range(12) for x in range(4)]:
        for t in range(5):
            v = [[x for x in n._offer_cands(i, t, lam)[0] if x[0] == 1] for lam in (1.0, 2.7, 4.0, 16.0)]
            assert v[0] == v[1] == v[2] == v[3] == [x for x in n._offer_cands(i, t)[0] if x[0] == 1]


def test_divide_and_observations_keep_radius_4(monkeypatch):
    """Extreme reaches: children land within 4 cells and the density observation is that of the radius-4 box."""
    for bias in (-30.0, 30.0):
        c = cfg_(offer_range=1, T_d=1500, K=30)
        th, sp = rtheta(c, scale=0.0, bias=bias)
        kids, app, obs = [], G.Net.apply_op, TK.observe

        def apply(self, i, op, *a, **k):
            old, p = self.alive.copy(), self.pos[i].copy()
            r = app(self, i, op, *a, **k)
            kids.extend(int(np.abs(self.pos[j] - p).max()) for j in np.flatnonzero(self.alive & ~old))
            return r

        def observe(net, ids):
            o, fl = obs(net, ids)
            for q, i in zip(o, ids):
                d = np.abs(net.pos[net.alive] - net.pos[i]).max(1)
                assert q[11] == ((d <= 4).sum()) / 81 or q[11] == ((d <= 4).sum() - 1) / 81
            return o, fl
        with monkeypatch.context() as mp:
            mp.setattr(G.Net, "apply_op", apply)
            mp.setattr(TK, "observe", observe)
            n = grow(c, th, sp)
        assert kids and max(kids) <= 4 and n.cnt["rg_draws"][1 if bias < 0 else 16] == n.cnt["rg_draws"].sum()


@pytest.mark.parametrize("look", [0, 1])
@pytest.mark.parametrize("shuffle", [False, True])
def test_yoked_twin_replays_the_reaches_and_keeps_counts(look, shuffle, monkeypatch):
    c = cfg_(offer_range=1, look=look, T_d=2000, K=30, hidden=8)
    th, sp = rtheta(c)
    n = grow(c, th, sp)
    json.dumps(n.rec)
    want = [e["reach"] for e in n.rec]
    got = [x for x in want if x is not None]
    assert len(set(np.rint(got))) >= 5 and len(got) == n.cnt["rg_draws"].sum() and (None in want) == bool(look)
    seen, orig = [], G.Net._offer_cands

    def cands(self, i, t, lam=None):
        seen.append(lam)
        return orig(self, i, t, lam)
    monkeypatch.setattr(G.Net, "_offer_cands", cands)
    y = TK.yoked(c, 5, n.rec, 1, shuffle=shuffle)                        # asserts N and fan-in after every call
    A = np.flatnonzero(n.alive)
    assert np.array_equal(y.alive, n.alive) and np.array_equal((y.src[A] < y.cap).sum(1), (n.src[A] < n.cap).sum(1))
    assert np.array_equal((y.wu[A] != 0).sum(1), (n.wu[A] != 0).sum(1)) and not np.array_equal(y.src, n.src)
    if not shuffle:
        assert seen == want
        return
    assert seen != want and [x is None for x in seen] == [x is None for x in want]
    for b in {e["t"] // c.K for e in n.rec}:                             # within K steps: the same reaches, each HN at most once
        q = [k for k, e in enumerate(n.rec) if e["t"] // c.K == b and want[k] is not None]
        assert sorted(seen[k] for k in q) == sorted(want[k] for k in q) and len({n.rec[k]["i"] for k in q}) == len(q)


def test_shuffle_needs_the_flag():
    c = cfg_()
    n = grow(c, tk_theta(G.spec_for(c)), G.spec_for(c))
    with pytest.raises(AssertionError):
        TK.yoked(c, 5, n.rec, 1, shuffle=True)


def test_log_line_and_episode_stats():
    c = cfg_(offer_range=1, n_val=1)
    th, sp = rtheta(c)
    s = C.episode_closed(th, sp, c, 5)["reach"]
    n = G.Net(c, 5)
    assert len(s["draws"]) == 17 and s["draws"][0] == 0 and sum(s["draws"]) > 10 and s["net_n"] >= 0 and n.rg
    assert all(a <= 8 * b and a <= t <= 32 * b for a, b, t in zip(s["cands"], s["draws"], s["tries"]))
    t = RG.log_str([s, s])
    assert f"reach mean {s['length'] / sum(s['draws']):.2f} cells" in t and "mean distance offered" in t


@pytest.mark.parametrize("look", [0, 1])
def test_trainer_warm_start_and_log_line(tmp_path, monkeypatch, look):
    """train_devnet.py --offer-range 1 from an older genome (--init-theta, --init-parents), toy Breakout, fixed TEST seed replaced."""
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    import train_devnet as D
    monkeypatch.setattr(C, "N_TEST", 1)
    monkeypatch.setattr(C, "CLOSED_TEST_SEED", 11)
    c = cfg_(T_d=300, K=30, n_val=1, offer_range=1, look=look)
    sp, old = G.spec_for(c), tk_theta(G.spec_for(cfg_()))
    np.save(tmp_path / "i_theta.npy", old)
    np.savez(tmp_path / "p.npz", parents=np.array([old, 2 * old]))
    for name, kw in (("a", dict(init_theta=str(tmp_path / "i_theta.npy"))), ("b", dict(init_parents=str(tmp_path / "p.npz")))):
        fl = {k: v for k, v in c.dict().items() if v != getattr(G.Cfg(), k)}
        fl.update(iters=1, pairs=1, ga_mu=2, eval_seeds=1, workers=1, seed=0, log=str(tmp_path / f"{name}.log"), **kw)
        monkeypatch.setattr(sys, "argv", ["x"] + [z for k, v in fl.items() for z in ("--" + k.replace("_", "-"), str(v))])
        D.main()
        it = [x for x in open(tmp_path / f"{name}.log") if x.startswith("it 0")]
        assert len(it) == 1 and "| reach mean " in it[0] and len(np.load(tmp_path / f"{name}_theta.npy")) == sp.P
        conf = json.loads([x for x in open(tmp_path / f"{name}.log") if x.startswith("config ")][0][7:])
        assert conf["offer_range"] == 1
