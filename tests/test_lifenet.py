import numpy as np

from evo_devo_net.lifenet import env as E
from evo_devo_net.lifenet import game as G
from evo_devo_net.lifenet import rl2


def _noop_policy(obs):
    n = obs.shape[0]
    zh = np.full((n, G.N_HEAD), -1e9)
    zh[:, G.NOOP] = 1e9
    return zh, lambda idx: np.zeros((len(idx), G.SYN_OUT, G.SYN_F + 1))


def test_reversal_env():
    b = E.Bandit(50, "rev", 2, seed=3)
    assert np.all((b.swap >= 70) & (b.swap <= 130))
    for i in range(50):
        s = b.swap[i]
        assert np.allclose(b.p[i, s - 1], b.p[i, s][::-1])
        assert np.allclose(sorted(b.p[i, 0]), [0.2, 0.8])
    bt = E.Bandit(50, "rev", 2, seed=3, split="test")
    assert not np.allclose(b.U, bt.U)


def test_noop_policy_never_changes_net():
    cfg = G.Cfg(lives=4)
    r = G.run_lives(None, cfg, 5, hand=_noop_policy)
    st = r["state"]
    assert not st.fill.any() and np.all(st.bias == 0) and np.all(st.leak == cfg.leak0)
    assert r["N"] == 3 + 2 + cfg.n_seed


def test_only_callers_change_after_window():
    cfg = G.Cfg(lives=8)
    sp = G.Spec(cfg)
    for s in range(3):
        r = G.run_lives(sp.init(s), cfg, 11 + s, trace=True)
        for e in r["log"]:
            if e["t"] >= cfg.struct_pulls:
                assert e["changed_noncaller"] == 0
            if e["n_calls"] == 0:
                assert e["changed_noncaller"] == 0


def test_budget_never_exceeded():
    cfg = G.Cfg(lives=8, w_budget=1.5, dw=2.0)
    sp = G.Spec(cfg)
    for s in range(4):
        th = sp.init(s) * 3
        r = G.run_lives(th, cfg, 21 + s, trace=True)
        assert max(e["wsum_max"] for e in r["log"]) <= 1.5 + 1e-9
    r = G.run_lives(None, cfg, 3, hand=G.three_factor_control(), trace=True)
    assert max(e["wsum_max"] for e in r["log"]) <= 1.5 + 1e-9


def test_budget_clip_rules():
    w_old = np.array([[1.0, -0.5, 0.0]])
    fl = np.array([[True, True, False]])
    # decrease is free and exact
    out = G.budget_clip(w_old, np.array([[0.5, -0.5, 9.0]]), fl, 1.5)
    assert np.allclose(out, [[0.5, -0.5, 0.0]])
    # increase clipped to room, others not rescaled
    out = G.budget_clip(w_old, np.array([[2.0, -0.5, 0.0]]), fl, 1.6)
    assert np.allclose(out, [[1.1, -0.5, 0.0]])


def test_crn_deterministic():
    cfg = G.Cfg(lives=4)
    sp = G.Spec(cfg)
    a = G.run_lives(sp.init(1), cfg, 9)
    b = G.run_lives(sp.init(1), cfg, 9)
    assert np.array_equal(a["regret"], b["regret"])


def test_cost_counted():
    cfg = G.Cfg(lives=4)
    r = G.run_lives(G.Spec(cfg).init(0), cfg, 2)
    assert r["fwd"] > 0 and r["learn"] > 0
    assert abs(r["learn"] - sum(v for k, v in r["cost"].items() if k != "fwd")) < 1e-6


def test_rl2_runs():
    sp = rl2.GRUSpec(2, 16)
    r = rl2.run_lives(sp.init(0), sp, "stat", 8, 1)
    assert np.isfinite(r["regret_mean"])


def test_ctxrev_env():
    b = E.Bandit(40, "ctxrev", 2, seed=4, C=4)
    assert b.cue.max() <= 3 and b.cue.min() >= 0
    for i in range(40):
        for t in (0, b.swap[i] - 1):
            bt = b.map[i, b.cue[i, t]]
            assert b.p[i, t, bt] == 0.8 and b.p[i, t, 1 - bt] == 0.2
        t = b.swap[i]
        assert b.p[i, t, 1 - b.map[i, b.cue[i, t]]] == 0.8
    assert np.allclose(b.best, 0.8)


def test_ctxrev_cue_inputs_and_rev_layout_unchanged():
    cfg = G.Cfg(task="ctxrev", cues=4, lives=6)
    lay = G.Layout(cfg)
    assert len(lay.inp) == 2 + 1 + 4 and not (G.Layout(cfg).is_in & G.Layout(cfg).is_out).any()
    assert len(set(lay.inp) | set(lay.out) | set(lay.seed_hidden)) == 7 + 2 + cfg.n_seed
    env = E.Bandit(6, "ctxrev", 2, 5, "train", 4)
    seen = []
    G.run_lives(G.Spec(cfg).init(0), cfg, 5, hook=lambda e: seen.append(e["st"].x[:, lay.inp[3:]].copy()))
    for t, xc in enumerate(seen):
        assert np.array_equal(xc.argmax(1), env.cue[:, t]) and np.allclose(xc.sum(1), 1)
    rev = G.Layout(G.Cfg())
    assert list(rev.inp) == [3 * 8 + 2, 4 * 8 + 2, 5 * 8 + 2]


def test_mask_syn_control_is_bias_only():
    cfg = G.Cfg(task="ctxrev", lives=6, mask_syn=1)
    r = G.run_lives(G.Spec(cfg).init(3) * 3, cfg, 7)
    assert r["E"] == 0 and r["ops"][[G.EDIT_SYN, G.WIRE, G.DIVIDE, G.DIE]].sum() == 0


def test_rl2_ctxrev_and_percue_baselines():
    sp = rl2.GRUSpec(2, 16, 2)
    assert np.isfinite(rl2.run_lives(sp.init(0), sp, "ctxrev", 8, 1)["regret_mean"])
    ra = E.run_agent(E.PerCue(E.RandomM, 2), 400, "ctxrev", C=2).mean()
    sw = E.run_agent(E.PerCue(lambda: E.SWThompsonM(30), 2), 400, "ctxrev", C=2).mean()
    assert 55 < ra < 65 and sw < 0.6 * ra
