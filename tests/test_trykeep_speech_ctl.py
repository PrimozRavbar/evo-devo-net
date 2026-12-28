"""Step 4 CONTROL of the speech pre-check (scripts/tryandkeep_speech_ctl.py) and --offer-tk through train_devnet.py."""
import json
import os
import re
import subprocess
import sys

import numpy as np
import pytest

from evo_devo_net.devnet import game as G
from evo_devo_net.tasks2 import gsc as GS
from evo_devo_net.tasks2 import shd as SH

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, ROOT)
pytestmark = pytest.mark.skipif(not os.path.exists(os.path.join(GS.DIR, "gsc_mel40_test_y.npy")), reason="data missing")
CFG = G.Cfg(task="shd", H=8, W=8, K=50, T_d=600, hidden=8, syn_head=1, in_vec=1, in_layout="group", in_C=5, in_cols=4,
            protect_io=1, offer=8, offer_tk=8, tk_every=8)


@pytest.fixture
def small(monkeypatch):
    import tryandkeep_speech as K
    ev, calls = SH.evaluate_ds, []

    def spy(ds, q, seed, test=True, n_fit=None, n_val=None, chunk=500):
        calls.append(test)
        r = ev(ds, q, seed, False, 60, 40)                               # tiny; TEST itself is never opened here
        return dict(r, acc_test=r["acc_val"]) if test else r
    monkeypatch.setattr(SH, "evaluate_ds", spy)
    for k, v in dict(CFG=CFG, N_POL=2, DEV_SEED=11, SEL_SEED=12).items():
        monkeypatch.setattr(K, k, v)
    return calls


def test_arms_keep_what_they_claim():
    import tryandkeep_speech as K
    import tryandkeep_speech_ctl as T
    g = K.grow("gsc", 1)
    A, cap = np.flatnonzero(g.alive), g.cap
    fan = lambda n: (n.src[A] < cap).sum(1)  # noqa: E731
    vec = lambda n: sorted(tuple(r[r != 0]) for r in n.wu[A] if r.any())  # noqa: E731
    moved = 0
    for arm in T.ARMS:
        n, stay = T.arm_net(K.grow("gsc", 1), arm, 3)
        assert np.array_equal(fan(n), fan(g)) and np.array_equal(n.a, g.a) and np.array_equal(n.b, g.b)
        assert (np.sort(n.w, 1) == np.sort(g.w, 1)).all()
        if arm == "wperm":
            assert np.array_equal(n.src, g.src) and np.array_equal(n.wu != 0, g.wu != 0)
            assert (np.sort(n.wu, 1) == np.sort(g.wu, 1)).all() and not np.array_equal(n.wu, g.wu)
            continue
        assert vec(n) == vec(g) and np.array_equal(n.w, g.w) and not np.array_equal(n.src, g.src)
        for i in A:
            s = n.src[i][n.src[i] < cap]
            assert len(set(s)) == len(s) and i not in s and n.alive[s].all()
        if arm == "inswap":
            assert np.array_equal(n.wu != 0, g.wu != 0)                  # receiver's own channels
        else:
            assert sorted(map(tuple, n.wu[A])) == sorted(map(tuple, g.wu[A]))   # vector and channels together
        moved += not np.array_equal(n.wu, g.wu)
    assert moved == 2


def test_stats_brute_force():
    import tryandkeep_speech as K
    import tryandkeep_speech_ctl as T
    n = K.grow("gsc", 1)
    s, W, prs, w = T.stats(n), np.zeros((n.cap, n.cap)), [], []
    for i in np.flatnonzero(n.alive):
        for q in range(CFG.FI):
            if n.src[i, q] < n.cap:
                W[i, n.src[i, q]] = n.w[i, q]
                w.append(n.w[i, q])
        prs += [(n.wu[i, c], n.wu[i, c + 1]) for c in range(39) if n.wu[i, c] != 0 and n.wu[i, c + 1] != 0]
    assert s["N"] == n.N and s["E"] == n.edges() == len(w) and s["E_in"] == (n.wu != 0).sum() and s["nbr_pairs"] == len(prs)
    assert np.isclose(s["absw_rec"], np.mean(np.abs(w))) and np.isclose(s["pos_rec"], np.mean(np.array(w) > 0))
    assert np.isclose(s["nbr_corr_in"], np.corrcoef(np.array(prs).T)[0, 1])
    assert np.isclose(s["spec_rad"], np.abs(np.linalg.eigvals(W)).max())


def test_step4_reads_a_finished_check_only(small, tmp_path, monkeypatch):
    import tryandkeep_speech as K
    import tryandkeep_speech_ctl as T
    p, out, th = str(tmp_path / "c.log"), str(tmp_path / "s4.log"), str(tmp_path / "b_theta.npy")
    run = lambda m, *a: (monkeypatch.setattr(sys, "argv", ["x", "--task", "gsc", *a]), m.main())  # noqa: E731
    run(K, "--steps", "1", "--draws", "2", "--log", p)
    with pytest.raises(AssertionError):
        run(T, "--check", p, "--out", out)                               # steps 2, 3 missing
    run(K, "--steps", "2,3", "--draws", "2", "--log", p)
    files = {f: open(tmp_path / f, "rb").read() for f in os.listdir(tmp_path)}
    with pytest.raises(AssertionError):
        run(T, "--check", p, "--out", p)
    small.clear()
    run(T, "--check", p, "--out", out, "--draws", "2")
    assert small == [True] * 6                                           # 3 arms x 2 draws, TEST once each
    run(T, "--check", p, "--out", out, "--draws", "2")
    assert len(small) == 6                                               # resumed: nothing redone
    run(T, "--check", p, "--export-theta", th)
    assert all(open(tmp_path / f, "rb").read() == v for f, v in files.items())   # check log and _rec files untouched
    txt = open(out).read()
    assert txt.count("RESULT CONTROL gsc") == 6 and "STATS grown" in txt and txt.count("STATS twin") == 4
    s = [json.loads(x[5:]) for x in open(p) if x.startswith('DATA {"key": "pol')]
    b = int(np.argmax([x["acc_val"] for x in s]))
    import train_devnet as D
    sp = G.spec_for(CFG)
    assert np.array_equal(D.load_init_theta(th, sp.P, sp), K.theta(b)[0])


def test_train_devnet_offer_tk_init_theta_resume_and_no_test_in_selection(tmp_path, monkeypatch):
    """3 iterations in one go == 2 iterations, stop, resume; TEST is evaluated once per run, after the last iteration."""
    import tryandkeep_speech as K
    import train_devnet as D
    monkeypatch.setattr(K, "CFG", CFG)
    ev, calls = SH.evaluate_ds, []

    def spy(ds, q, seed, test=True, n_fit=None, n_val=None, chunk=500):
        calls.append(bool(test))
        r = ev(ds, q, seed, False, 60, 40)
        return dict(r, acc_test=r["acc_val"]) if test else r
    monkeypatch.setattr(SH, "evaluate_ds", spy)
    ip = str(tmp_path / "i_theta.npy")
    np.save(ip, K.theta(1)[0])

    def go(name, iters):
        calls.clear()
        fl = {k: v for k, v in CFG.dict().items() if v != getattr(G.Cfg(), k)}
        fl.update(task="seqcls", tasks="gsc", sq_fit=600, sq_val=300, pairs=1, ga_mu=2, eval_seeds=2, workers=1, iters=iters,
                  init_theta=ip, log=str(tmp_path / name))
        monkeypatch.setattr(sys, "argv", ["x"] + [z for k, v in fl.items() for z in ("--" + k.replace("_", "-"), str(v))])
        D.main()
        assert True in calls and calls.index(True) == len(calls) - 2 and calls[-1]        # step-0 and dev net, at the end
        txt = [re.sub(r"\| (total )?\d+s$", "", x.strip()) for x in open(tmp_path / name)]
        return [x for x in txt if x.startswith(("it ", "TEST"))]
    full = go("a.log", 3)
    part = go("b.log", 2)
    res = go("b.log", 3)[len(part):]                                     # checkpoint: state after it 0 -> redo it 1, 2
    assert part[:2] == full[:2] and res[0] == full[1] and res[1] == full[2] and res[2] == full[3]
    c = json.loads(open(tmp_path / "a.log").readline()[7:])
    assert c["offer"]["feat"] == 6 and c["offer_tk"] == 8 and "used unchanged" in open(tmp_path / "a.log").read()


def test_offer_config_line_unchanged_without_the_flag():
    import train_devnet as D
    from evo_devo_net.devnet.policy import OFFER_FEAT
    c = G.Cfg(**{**CFG.dict(), "offer_tk": 0})
    assert D.offer_conf(G.spec_for(c))["offer"]["feat"] == OFFER_FEAT == 5
    assert subprocess.run([sys.executable, "-c", "import scripts.tryandkeep_speech"], cwd=ROOT).returncode == 0
