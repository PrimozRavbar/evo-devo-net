"""--offer 8 (game OFFER): per full call M = 8 game-drawn candidate synapses, the policy's syn head
decides accept / initial weight; WIRE is played as NOOP; writes only via apply_op -> _apply_offer."""
import copy
import os
import sys

import numpy as np
import pytest

from evo_devo_net.devnet import game as G
from evo_devo_net.devnet.policy import OFFER_ACC_B0, OFFER_FEAT, WIRE, N_OPS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KEYS = ("alive", "pos", "occ", "a", "b", "wu", "src", "w", "fo", "birth", "gt", "gtu")


def cfg_(offer=8, **kw):
    base = dict(H=16, W=16, T_d=400, K=25, WIN=10, syn_head=1, task="iclreg", icl_d=4, icl_k=6,
                in_cols=4, in_vec=1, in_layout="group", in_C=3, gate=1, gate_syn=1, in_gate=1,
                offer=offer)
    base.update(kw)
    return G.Cfg(**base)


def _stream(T):
    from evo_devo_net.tasks2 import icl as I
    return I.dev_stream(T, 5, 4, 6)


def _theta(spec, acc=None, wb=None, seed=1):
    th = spec.map_theta(3 * G.spec_for(cfg_(0)).init(seed))
    if acc is not None:
        th[-2] = acc                                   # accept-logit bias
    if wb is not None:
        th[-1] = wb                                    # weight bias
    return th


def snap(n):
    return {k: getattr(n, k).copy() for k in KEYS}


def same(a, b):
    return all(np.array_equal(a[k], b[k]) for k in KEYS)


def test_P_map_and_refuse(tmp_path):
    s0, s1 = G.spec_for(cfg_(0)), G.spec_for(cfg_())
    assert s1.P_base == s0.P and s1.P == s0.P + OFFER_FEAT * 4 + 4 * 2 + 2
    th0 = s0.init(3) * 3
    th = s1.map_theta(th0)
    assert np.array_equal(th[:s0.P], th0) and np.array_equal(th[s0.P:], s1.offer_init())
    assert s1.offer_init()[-2] == OFFER_ACC_B0 and s1.offer_init()[-1] == 0.0
    assert np.array_equal(s1.offer_init(), G.spec_for(cfg_()).offer_init())   # fixed seed
    with pytest.raises(ValueError):
        s1.map_theta(th0[:-1])
    with pytest.raises(ValueError):
        s0.map_theta(th)
    assert np.array_equal(s1.init(5)[:s0.P], s0.init(5))
    sys.path.insert(0, ROOT)
    import train_devnet as T
    p = str(tmp_path / "x_theta.npy")
    np.save(p, th0)
    assert np.array_equal(T.load_init_theta(p, s1.P, s1), th)
    np.save(p, th0[:-2])
    with pytest.raises(ValueError):
        T.load_init_theta(p, s1.P, s1)


def test_writes_only_inside_apply_op_apply_syn():
    """Every change of the net happens inside apply_op / apply_syn; _apply_offer only from apply_op."""
    c = cfg_()
    s = G.spec_for(c)
    n = G.Net(c, 11)
    st = {"in": None, "last": snap(n), "offer_calls": 0}

    def wrap(name):
        orig = getattr(n, name)

        def f(*a, **k):
            if name == "_apply_offer":
                assert st["in"] == "apply_op", "offer path outside apply_op"
                st["offer_calls"] += 1
                return orig(*a, **k)
            assert st["in"] is None
            assert same(st["last"], snap(n)), f"changed outside writers before {name}"
            st["in"] = name
            try:
                return orig(*a, **k)
            finally:
                st["in"] = None
                st["last"] = snap(n)
        setattr(n, name, f)

    for nm in ("apply_op", "apply_syn", "_apply_offer"):
        wrap(nm)

    def hook(net, t, ncall):
        assert same(st["last"], snap(net)), f"changed outside writers at t={t}"

    n.develop(_theta(s, acc=0.0), s, _stream(c.T_d), hook=hook)
    assert st["offer_calls"] > 0 and n.cnt["offer_made"] > 0 and n.cnt["offer_made_in"] >= 0
    assert n.cnt["offer_calls"] == n.cnt["calls"]


def test_candidates_rules():
    c = cfg_()
    s = G.spec_for(c)
    n = G.Net(c, 3)
    n.develop(_theta(s, acc=0.0), s, _stream(c.T_d))
    tot_in = 0
    for i in np.flatnonzero(n.alive):
        cands, tries, fl = n._offer_cands(int(i), 777)
        assert len(cands) <= G.OFFER_M and tries <= G.OFFER_TRIES * G.OFFER_M and fl > 0
        rec = [j for k, j, d in cands if k == 0]
        inp = [j for k, j, d in cands if k == 1]
        assert len(set(rec)) == len(rec) and len(set(inp)) == len(inp)
        assert i not in rec and not set(rec) & set(n.src[i][n.src[i] < n.cap].tolist())
        assert all(n.alive[j] for j in rec)
        nloc = sum(1 for k, j, d in cands if k == 0 and d <= c.R)
        if n.pos[i, 1] >= c.in_cols:
            assert not inp
        else:
            assert len(inp) <= 2 and set(inp) <= set(n.retino_idx(*n.pos[i]).tolist())
            assert all(n.wu[i, ch] == 0 for ch in inp)
            tot_in += len(inp)
        assert nloc >= 0


def test_wire_is_noop_and_reject_all():
    c = cfg_()
    s = G.spec_for(c)
    m = np.zeros(N_OPS, bool)
    m[WIRE] = True
    n = G.Net(c, 5)
    s0 = snap(n)
    n.develop(_theta(s, acc=-60.0), s, _stream(c.T_d), op_mask=m)
    assert n.cnt["offer_wire_noop"] > 0 and n.cnt["offer_acc"] == 0 and n.cnt["offer_cands"] > 0
    assert np.array_equal(n.src, s0["src"]) and np.array_equal(n.w, s0["w"])
    assert np.array_equal(n.wu, s0["wu"])


def test_accept_all_fills_slots_consistently():
    c = cfg_(T_d=800)
    s = G.spec_for(c)
    n = G.Net(c, 5)
    n.develop(_theta(s, acc=60.0, wb=0.7), s, _stream(c.T_d))
    A = np.flatnonzero(n.alive)
    assert n.cnt["offer_made"] > 0 and n.cnt["offer_refused"] >= 0
    fo = np.zeros(n.cap + 1, np.int64)
    np.add.at(fo, n.src[A].ravel(), 1)
    assert np.array_equal(fo[:n.cap][A], n.fo[A])
    for i in A:
        f = n.src[i][n.src[i] < n.cap]
        assert len(set(f.tolist())) == len(f) and i not in f and n.alive[f].all()
    assert (np.abs(n.w) <= c.WMAX).all() and (np.abs(n.wu) <= c.WMAX).all()


def test_input_recreated_within_mask_and_counted_forward():
    c = cfg_()
    s = G.spec_for(c)
    n = G.Net(c, 5)
    n.develop(_theta(s, acc=-60.0), s, _stream(100))
    A = np.flatnonzero(n.alive)
    i = int(A[n.pos[A, 1] < c.in_cols][0])
    msk = n.retino_idx(*n.pos[i])
    n.wu[i, msk] = 0.0                                 # test setup: all own input synapses cut
    cands, _, _ = n._offer_cands(i, 999)
    inp = [j for k, j, d in cands if k == 1]
    assert inp and set(inp) <= set(msk.tolist())
    off = (np.array([1] * len(inp)), np.array(inp), np.ones(len(inp), bool), np.full(len(inp), 0.5))
    n.apply_op(i, 0, 0, 0.0, 0.0, t=999, offer=off)
    assert (n.wu[i, inp] == 0.5).all() and n.cnt["offer_made_in"] == len(inp)
    assert (n.wu[i, np.setdiff1d(np.arange(n.din), msk)] == 0).all()
    f0 = n.cnt["fwd"]
    n2 = copy.deepcopy(n)
    n2.wu[i, inp] = 0.0
    n.step(np.ones(n.din))
    n2.step(np.ones(n.din))
    assert n.cnt["fwd"] - f0 - (n2.cnt["fwd"] - f0) == 2 * len(inp)


def test_costs_counted_incl_refused():
    c = cfg_()
    s = G.spec_for(c)
    for acc in (-60.0, 0.0):
        n = G.Net(c, 7)
        n.develop(_theta(s, acc=acc), s, _stream(c.T_d))
        k = n.cnt
        assert k["offer_cands"] > 0
        assert k["offer_fl"] >= s.offer_flops * k["offer_cands"] + (2 * c.WIN + 4 * c.WIN) * k["offer_cands"]
        assert k["obs"] + k["pol"] >= k["offer_fl"]
    assert s.offer_flops == 2 * OFFER_FEAT * 4 + 4 + 8 + 16 + 2 + 4 + 12 + 1 + 2


def test_determinism_and_episode():
    c = cfg_()
    s = G.spec_for(c)
    th = _theta(s)
    r1 = G.episode_icl(th, s, c, 4)
    r2 = G.episode_icl(th, s, c, 4)
    assert r1["score"] == r2["score"] and r1["E"] == r2["E"] and r1["offer_made"] == r2["offer_made"]
    assert r1["learn"] >= r1["offer_fl"] > 0


def test_train_smoke_offer_warm_start(tmp_path):
    import subprocess
    th0 = 3 * G.spec_for(cfg_(0)).init(1)
    p = str(tmp_path / "w_theta.npy")
    np.save(p, th0)
    log = str(tmp_path / "of.log")
    subprocess.run([sys.executable, os.path.join(ROOT, "train_devnet.py"), "--task", "iclreg",
                    "--icl-d", "4", "--icl-k", "6", "--H", "16", "--W", "16", "--in-cols", "4",
                    "--K", "25", "--T-d", "300", "--WIN", "10", "--syn-head", "1", "--gate", "1",
                    "--gate-syn", "1", "--in-vec", "1", "--in-gate", "1", "--in-layout", "group",
                    "--in-C", "3", "--offer", "8", "--fit-alpha", "1e-2", "--iters", "1", "--pairs", "1",
                    "--eval-seeds", "1", "--workers", "1", "--init-theta", p, "--log", log],
                   check=True, cwd=ROOT, capture_output=True)
    L = open(log).read().splitlines()
    assert '"offer": {' in L[0] and '+offer"' in L[0] and "--offer theta map" in L[1]
    assert " | offer calls " in [x for x in L if x.startswith("it 0")][0]
