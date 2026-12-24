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
