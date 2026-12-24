import numpy as np

from evo_devo_net.tasks2 import bandit as B
from evo_devo_net.tasks2 import esn as E
from evo_devo_net.tasks2 import reservoir as R


def test_narma_definition_and_determinism():
    u, d = R.narma10(500)
    u2, d2 = R.narma10(500)
    assert np.array_equal(u, u2) and np.array_equal(d, d2)
    assert u.min() >= 0 and u.max() <= 0.5 and np.isfinite(d).all()
    # recompute recursion on the returned window from t=10 (needs y history: use full gen)
    uf, yf = R.narma10(300, washin=0)
    y = np.concatenate([[0.0], yf])
    t = 50
    ref = 0.3 * y[t] + 0.05 * y[t] * y[t - 9:t + 1].sum() + 1.5 * uf[t - 9] * uf[t] + 0.1
    assert np.isclose(yf[t], ref)


def test_mc_lag_line_is_exact():
    m = R.evaluate_mc(E.make_lags(20), max_delay=40)
    assert 18.5 < m["mc_test"] < 19.5  # lags 0..19 cover delays 1..19
    assert np.all(m["mc_curve"][:19] > 0.99)


def test_narma_perfect_states():
    u, d = R.narma10(R.T_TOTAL)
    r = R.evaluate_narma(lambda uu: np.stack([d, np.sin(np.arange(len(uu)))], 1))
    assert r["nrmse_test"] < 1e-3


def test_esn_ranges():
    f, _ = E.make_esn(100, 1000, 0.9, 0.3, 1.0, 0)
    assert 0.15 < R.evaluate_narma(f)["nrmse_test"] < 0.6
    mc = R.evaluate_mc(f)["mc_test"]
    assert 5 < mc <= 100


def test_esn_causal():
    f, _ = E.make_esn(50, 500, 0.9, 0.5, 0.5, 1)
    u = np.random.default_rng(0).uniform(-1, 1, 100)
    u2 = u.copy()
    u2[60:] = 0
    assert np.allclose(f(u)[:60], f(u2)[:60])


def test_bandit_baselines_order():
    rr = B.run(B.Random(), n=2000)["regret_mean"]
    ru = B.run(B.UCB1(), n=2000)["regret_mean"]
    rt = B.run(B.Thompson(), n=2000)["regret_mean"]
    assert abs(rr - 100 / 6) < 1.0          # E|p1-p2|/2 = 1/6 per pull
    assert rt < ru < rr


def test_dual_ridge_matches_primal():
    rng = np.random.default_rng(3)
    X = rng.standard_normal((R.T_TOTAL, 300))
    Y = X[:, :3] @ rng.standard_normal((3, 2)) + 0.1 * rng.standard_normal((R.T_TOTAL, 2))
    Pt, Pv, ai, _ = R.ridge_select_fit(X, Y)
    # duplicate features to force the dual path (N > T_fit); predictions equal for duplicated
    # columns scaled by 1/sqrt(k) only up to lam0 -> compare against primal on the same matrix
    Xd = np.concatenate([X] * 7, 1) / np.sqrt(7)             # N=2100 > 1600 fit rows
    Pt2, Pv2, ai2, _ = R.ridge_select_fit(Xd, Y)
    # same Gram up to lam0 (trace/N changes by 1/7) -> alpha index shifts; just check quality
    assert np.mean((Pt2 - Y[-R.TEST:]) ** 2) < 2 * np.mean((Pt - Y[-R.TEST:]) ** 2) + 1e-3
    e, proj, coef, lam0 = R._basis(Xd[:500, :], R.Flops())
    e2, proj2, coef2, lam02 = R._basis(Xd[:3000, :], R.Flops())
    Z = Xd[3000:3100]
    y = Y[:500, :1] - Y[:500, :1].mean()
    p_dual = proj(Z) @ (coef(y) / (e + lam0)[:, None])
    Xc = Xd[:500] - Xd[:500].mean(0)
    w = np.linalg.solve(Xc.T @ Xc + lam0 * np.eye(Xd.shape[1]), Xc.T @ y)
    assert np.allclose(p_dual, (Z - Xd[:500].mean(0)) @ w, atol=1e-6)


# ---- Mackey-Glass free-run harness (A-MG) ----
from evo_devo_net.tasks2 import esn_fb as EF  # noqa: E402
from evo_devo_net.tasks2 import freerun as F  # noqa: E402
from evo_devo_net.tasks2 import mackey_glass as MG  # noqa: E402


def test_mg_deterministic_and_range():
    x = MG.mackey_glass(3000, raw=True)
    assert np.array_equal(x, MG.mackey_glass(3000, raw=True))
    assert 0.2 < x.min() < 0.6 and 1.2 < x.max() < 1.45        # MG17 attractor range
    y = MG.mackey_glass(3000)
    assert np.allclose(y, np.tanh(x - 1))
    # chaotic, not periodic: autocorrelation at the quasi-period ~50 is well below 1
    yc = y - y.mean()
    ac = [np.dot(yc[:-L], yc[L:]) / np.dot(yc, yc) for L in range(40, 60)]
    assert max(ac) < 0.95


def test_mg_rk4_converges():
    # dt halving changes the first 300 samples by little (fixed integrator is accurate)
    tau = int(round(MG.TAU / MG.DT))
    a = MG._integrate(300, tau, MG.SUB, MG.DT, MG.X0, MG.BETA, MG.GAMMA, MG.NEXP, 0)
    b = MG._integrate(300, 2 * tau, 2 * MG.SUB, MG.DT / 2, MG.X0, MG.BETA, MG.GAMMA,
                      MG.NEXP, 0)
    c = MG._integrate(300, 4 * tau, 4 * MG.SUB, MG.DT / 4, MG.X0, MG.BETA, MG.GAMMA,
                      MG.NEXP, 0)
    e1, e2 = np.max(np.abs(a - b)), np.max(np.abs(b - c))
    assert e1 < 3e-4 and 3 < e1 / e2 < 5        # 2nd order (linear delay interpolation)


def test_freerun_splits_disjoint():
    tr = set(range(0, F.TRAIN_WASH + F.TRAIN_LEN + 1))
    v = [set(range(s, s + F.WIN)) for s in F.starts("val")]
    te = [set(range(s, s + F.WIN)) for s in F.starts("test")]
    allw = [tr] + v + te
    for i in range(len(allw)):
        for j in range(i + 1, len(allw)):
            assert not (allw[i] & allw[j])
    assert max(F.starts("test")) + F.WIN <= F.T_TOTAL


def test_freerun_perfect_and_trivial():
    y = F.series()

    def mk_perfect(B):
        # perfect model of the series: locate u by nearest value, emit the next sample
        order = np.argsort(y[:-1])
        ys = y[order]

        def step(u):
            k = np.clip(np.searchsorted(ys, u), 1, len(ys) - 1)
            k = np.where(np.abs(ys[k - 1] - u) < np.abs(ys[k] - u), k - 1, k)
            return y[order[k] + 1][:, None]
        return step

    r = F.evaluate_freerun(mk_perfect, alphas=np.array([1e-12]))
    assert r["vpt_test"] == F.HORIZON and r["vpt_val"] == F.HORIZON

    def mk_const(B):
        return lambda u: np.ones((len(u), 1))
    r = F.evaluate_freerun(mk_const, alphas=np.array([1e-6]))
    assert r["vpt_test"] < 20


def test_freerun_esn_fb_reaches_hundreds():
    mk, _ = EF.make_esn_fb(200, 0.9, 0.5, 0.3, 0.2, seed=0)
    r = F.evaluate_freerun(mk, do_test=False)
    assert r["vpt_val"] > 200


def test_delay_esn_causal_and_dmax1_equivalent():
    mk1, _ = EF.make_esn_fb(50, 0.9, 0.5, 0.3, 0.1, seed=3)
    s1 = mk1(2)
    u = np.random.default_rng(0).uniform(-0.5, 0.3, 40)
    X = np.array([s1(np.array([v, v])) for v in u])
    assert np.allclose(X[:, 0], X[:, 1])
    mk8, _ = EF.make_esn_fb(50, 0.9, 0.5, 0.3, 0.1, dmax=8, seed=3)
    s8a, s8b = mk8(1), mk8(1)
    u2 = u.copy()
    u2[25:] = 0
    Xa = np.array([s8a(np.array([v]))[0] for v in u])
    Xb = np.array([s8b(np.array([v]))[0] for v in u2])
    assert np.allclose(Xa[:25], Xb[:25]) and not np.allclose(Xa[25:], Xb[25:])
