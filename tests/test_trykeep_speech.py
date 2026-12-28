"""TRY-AND-KEEP on speech (--task shd | gsc | seqcls): flag-off identity, no pair across clips, features of the real
stream, cost counted, yoked twin, pre-check script (code path only, tiny; TEST never read by the selection)."""
import os
import sys

import numpy as np
import pytest

from evo_devo_net.devnet import game as G
from evo_devo_net.devnet import trykeep as TK
from evo_devo_net.tasks2 import gsc as GS
from evo_devo_net.tasks2 import seqcls as SQ
from evo_devo_net.tasks2 import shd as SH

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
pytestmark = pytest.mark.skipif(not (os.path.exists(os.path.join(SH.DIR, "shd_T100_train_X.npy"))
                                     and os.path.exists(os.path.join(GS.DIR, "gsc_mel40_test_y.npy"))), reason="data missing")


def cfg_(**kw):
    d = dict(H=8, W=8, K=50, T_d=600, in_cols=4, hidden=8, syn_head=1, in_vec=1, in_layout="group", in_C=5, task="seqcls",
             tasks="shd,gsc", sq_fit=60, sq_val=40, protect_io=1, offer=8, offer_tk=8, tk_every=8)
    d.update(kw)
    return G.Cfg(**d)


def theta(c, seed=1, acc=0.0):
    th = 3 * G.spec_for(c).init(seed)
    th[-2] = acc
    return th


def grow(task, seed=4, rec=False, step=None, **kw):
    c = cfg_(task=task, **kw)
    M = SQ.module(task)
    n = G.Net(c, seed)
    if rec:
        n.rec = []
    if step:
        step(n)
    U = M.dev_stream(c.T_d, 9)
    n.develop(theta(c), G.spec_for(c), U, starts=TK.clip_starts(n, M))
    return n, U, M


@pytest.mark.parametrize("kw,want", [
    ({}, (0.125, 0.05, 100204.0, 301268.0, 159240.0, 6, 8, 13, 16, 2234204.0, 1052496.0)),
    (dict(offer=8, protect_io=1), (0.125, 0.025, 102418.0, 345944.0, 439983.0, 10, 10, 5, 4, 3092418.0, 1580000.0)),
    (dict(gate=1, gate_syn=1, in_gate=1, twocomp=1),
     (0.1, 0.05, 145032.0, 306560.0, 117377.0, 6, 7, 5, 9, 3843632.0, 949928.0))])
def test_flag_off_identical_to_9d15df5(kw, want):
    """Numbers recorded with the code of commit 9d15df5 (before --offer-tk took speech tasks)."""
    c = cfg_(**{**dict(T_d=300, WIN=10, offer=0, offer_tk=0, protect_io=0), **kw})
    sp = G.spec_for(c)
    r = G.episode_seqcls(3 * sp.init(1), sp, c, 4)
    assert tuple(r[x] for x in ("acc_val_shd", "acc_val_gsc", "fwd_dev", "obs", "pol", "N_shd", "N_gsc", "E_shd", "E_gsc",
                                "fwd", "readout")) == want
    assert TK.clip_starts(G.Net(cfg_(task="shd", offer=0, offer_tk=0), 0), SH) is None


@pytest.mark.parametrize("task", ["shd", "gsc"])
def test_pairs_never_straddle_two_clips(task):
    got, orig = [], TK.after_step

    def spy(net, A, u):
        new = net._tk_new
        orig(net, A, u)
        if new is not None:
            got.append((net.t, new[1], net.tk_u[new[1]][:, :, new[0]].copy()))
    TK.after_step = spy
    try:
        n, U, M = grow(task, T_d=1200, tk_every=2)                       # a pair in every 2-step block: hits the boundaries
    finally:
        TK.after_step = orig
    assert len(got) == n.cnt["tk_pairs"] > 500 and M.T_BINS == {"shd": 100, "gsc": 98}[task]
    ts = np.array([g[0] for g in got])
    assert (ts % M.T_BINS != 0).all() and ((ts - 1) // M.T_BINS == ts // M.T_BINS).all()
    assert (ts % M.T_BINS == 1).any() and (ts % M.T_BINS == M.T_BINS - 1).any()
    for t, ch, u2 in got:
        assert np.array_equal(u2, np.stack([U[t - 1][ch], U[t][ch]], 1))


def test_develop_without_clip_starts_is_refused():
    c = cfg_(task="shd")
    with pytest.raises(AssertionError):
        G.Net(c, 0).develop(theta(c), G.spec_for(c), SH.dev_stream(c.T_d, 9))
    for kw in (dict(protect_io=0), dict(n_seed_out=2), dict(task="iclreg", in_layout="full")):
        with pytest.raises(AssertionError):
            G.Net(cfg_(**{**dict(task="shd"), **kw}), 0)


@pytest.mark.parametrize("task", ["shd", "gsc"])
def test_input_features_match_brute_force(task):
    ts, seen, box, o1, o2 = [], [], {}, TK.after_step, TK.features
    M = SQ.module(task)
    U = M.dev_stream(600, 9)

    def after(net, A, u):
        new = net._tk_new is not None
        o1(net, A, u)
        if new:
            ts.append(net.t)
        box.setdefault("X", []).append(net.x[:-1].copy())

    def feats(net, i, ids, w, is_u):
        f, fl = o2(net, i, ids, w, is_u)
        T = np.array([t for t in ts if net.birth[i] == 0 or t > net.birth[i]][-8:], int)
        if is_u and len(T) >= 2:
            post = np.array([box["X"][t][i] for t in T])
            for r, ch in enumerate(ids):
                for col, pre in ((1, U[T, ch]), (2, U[T - 1, ch])):
                    ok = pre.var() > TK.VAR0 and post.var() > TK.VAR0
                    want = np.corrcoef(pre, post)[0, 1] if ok else 0.0
                    assert abs(f[r, col] - want) < 1e-5
                    seen.append(want)
        return f, fl
    TK.after_step, TK.features = after, feats
    try:
        grow(task)
    finally:
        TK.after_step, TK.features = o1, o2
    assert len(seen) > 100 and np.sum(np.array(seen) != 0) > 30  # shd: this tiny grid reads the quiet low channels


def test_seqcls_episode_runs_and_cost_counted():
    c = cfg_()
    sp = G.spec_for(c)
    raw, o1, o2 = dict(corr=0, store=0), TK.pair_corr, TK.on_step
    nets, d0 = [], G.Net.develop

    def pc(net, i, ids, is_u):
        f, fl = o1(net, i, ids, is_u)
        t0 = net.tk_c0 if is_u else net.tk_h0
        k = np.minimum(c.offer_tk, net.tk_n - np.maximum(net.tk_h0[i], t0[np.asarray(ids, int)]))
        assert fl >= 8 * k[k >= 2].sum()                                 # 2n reads + 3 products of 2n
        raw["corr"] += 8 * k[k >= 2].sum()
        return f, fl

    def os_(net, A, d, u):
        o2(net, A, d, u)
        if net._tk_new is not None:
            raw["store"] += 3 * len(A) + 2 * len(net._tk_new[1])
            assert set(np.flatnonzero(net.wu[A].any(0))) <= set(net._tk_new[1])   # every held channel is stored and paid

    def dev(self, *a, **k):
        nets.append(self)
        return d0(self, *a, **k)
    TK.pair_corr, TK.on_step, G.Net.develop = pc, os_, dev
    try:
        r = G.episode_seqcls(theta(c), sp, c, 4)
    finally:
        TK.pair_corr, TK.on_step, G.Net.develop = o1, o2, d0
    assert [n.cfg.task for n in nets] == ["shd", "gsc"] and np.isfinite(r["score"])
    obs, pol = sum(n.cnt["obs"] for n in nets), sum(n.cnt["pol"] for n in nets)
    assert r["obs"] == obs and r["pol"] == pol and r["learn"] == obs + pol
    assert r["fwd_dev"] == sum(n.cnt["fwd"] for n in nets) and r["offer_cands"] == sum(n.cnt["offer_cands"] for n in nets)
    for n in nets:
        k = n.cnt
        assert k["obs"] == k["tk_fl"] and k["tk_fl"] >= k["tk_corr"] + k["tk_store"]      # no dopamine EMA here
        assert k["pol"] >= (sp.flops + sp.syn_hn_flops) * k["calls"] + sp.syn_flops * k["n_syn"] + sp.offer_flops * k["offer_cands"]
        assert (n.hist == 0).all() and n.da == 0.0
    assert obs >= raw["corr"] + raw["store"] > 0
    for t, M in (("shd", SH), ("gsc", GS)):                              # single task = the member of seqcls
        n = G.Net(cfg_(task=t), 4)
        n.develop(theta(c), sp, M.dev_stream(c.T_d, G.data_seeds(4)[0]), starts=TK.clip_starts(n, M))
        m = nets[["shd", "gsc"].index(t)]
        assert np.array_equal(n.src, m.src) and np.array_equal(n.wu, m.wu) and n.cnt["obs"] == m.cnt["obs"]


@pytest.mark.parametrize("task", ["shd", "gsc"])
def test_yoked_twin(task):
    n, _, _ = grow(task, rec=True, T_d=1200)
    assert len(n.rec) == n.cnt["calls"] > 50 and sum(len(e["made"][0]) + len(e["made"][1]) for e in n.rec) > 20
    A, tw = np.flatnonzero(n.alive), [TK.yoked(n.cfg, 4, n.rec, d) for d in (0, 0, 1)]     # asserts N, fan-in every call
    for t in tw:
        for k in ("alive", "pos", "birth", "a", "b"):
            assert np.array_equal(getattr(t, k), getattr(n, k)), k
        assert np.array_equal((t.src[A] < t.cap).sum(1), (n.src[A] < n.cap).sum(1))
        assert np.array_equal((t.wu != 0).sum(1), (n.wu != 0).sum(1))
        for i in A:
            assert set(np.flatnonzero(t.wu[i])) <= set(t._in_mask(i).tolist())             # input mask of the I/O layout
    assert np.array_equal(tw[0].wu, tw[1].wu) and not np.array_equal(tw[0].wu, tw[2].wu)
    assert not np.array_equal(tw[0].wu, n.wu)


def test_check_script_tiny_resume_and_no_test_in_selection(tmp_path, monkeypatch):
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    import tryandkeep_speech as K
    calls, ev = [], SH.evaluate_ds

    def spy(ds, q, seed, test=True, n_fit=None, n_val=None, chunk=500):
        calls.append(test)
        r = ev(ds, q, seed, False, 60, 40)                               # tiny, and never opens TEST in the test suite
        return dict(r, acc_test=r["acc_val"]) if test else r
    monkeypatch.setattr(SH, "evaluate_ds", spy)
    for k, v in dict(CFG=cfg_(task="shd", T_d=300), N_POL=2, DEV_SEED=11, SEL_SEED=12).items():
        monkeypatch.setattr(K, k, v)
    p = str(tmp_path / "t.log")
    monkeypatch.setattr(sys, "argv", ["x", "--task", "gsc", "--steps", "1,2,3", "--draws", "2", "--log", p])
    K.main()
    data = [x for x in open(p) if x.startswith("DATA")]
    assert len(data) == 2 + 2 + 2 * 3 and "RESULT TRY-AND-KEEP gsc" in open(p).read()
    assert calls == [False, False, True, True] + [False, False, True] * 2   # one TEST per selected net (+ zeroed input)
    assert all("acc_test" not in x for x in data if "_test" not in x.split('"')[3])
    os.remove(str(tmp_path / "t_rec0.pkl"))
    keep = [x for x in open(p) if '"CONTROL_twin_d1_p0"' not in x]
    open(p, "w").writelines(keep)
    K.main()
    strip = lambda L: sorted(x.split(', "sec"')[0] for x in L if x.startswith("DATA"))  # noqa: E731
    assert strip(open(p)) == strip(data)
