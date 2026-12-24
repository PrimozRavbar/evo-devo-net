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
