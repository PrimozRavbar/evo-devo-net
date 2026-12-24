"""NARMA-10 and memory capacity (MC) with a ridge readout chosen on a validation split.

Splits (fixed): washout W=200, train 2000 (first 1600 fit + last 400 validation for lambda),
test 2000. Readout = ridge on centered states with intercept (bias unpenalized); lambda is
alpha * mean(eig(gram)), alpha from a fixed grid, picked by validation MSE (per output for MC),
then refit on the whole train split.
"""
import numpy as np

WASHOUT, TRAIN, TEST, VAL = 200, 2000, 2000, 400
T_TOTAL = WASHOUT + TRAIN + TEST
ALPHAS = 10.0 ** np.arange(-10, 1)          # fixed grid
NARMA_SEED, MC_SEED = 12345, 54321          # fixed task seeds


def narma10(T, seed=NARMA_SEED, washin=200):
    """Standard NARMA-10. u~U[0,0.5]; y(t+1) = .3y(t) + .05y(t)sum_{i=0..9}y(t-i)
    + 1.5u(t-9)u(t) + .1.  Returns u[0:T], target d[t] = y(t+1) (prediction from u up to t).
    A pre-roll of `washin` steps is generated and dropped so y starts on the attractor."""
    rng = np.random.default_rng(seed)
    n = T + washin
    u = rng.uniform(0, 0.5, n)
    y = np.zeros(n + 1)
    for t in range(n):
        s = y[max(0, t - 9):t + 1].sum()
        um9 = u[t - 9] if t >= 9 else 0.0
        y[t + 1] = 0.3 * y[t] + 0.05 * y[t] * s + 1.5 * um9 * u[t] + 0.1
    return u[washin:], y[washin + 1:]


def mc_input(T, seed=MC_SEED):
    return np.random.default_rng(seed).uniform(-1, 1, T)


def mc_targets(u, max_delay):
    """D[t, k-1] = u(t-k); rows with t<k are zero (never used after washout >= max_delay)."""
    T = len(u)
    D = np.zeros((T, max_delay))
    for k in range(1, max_delay + 1):
        D[k:, k - 1] = u[:T - k]
    return D


class Flops:
    def __init__(self):
        self.n = 0.0

    def add(self, x):
        self.n += float(x)


def _basis(X, fl):
    """Eigenbasis of the centered ridge problem on rows X (T x N). Returns (mu, e, proj, coef):
    prediction for rows Z with alpha: proj(Z) @ (coef(Y) / (e + alpha*lam0)) + mean(Y),
    lam0 = trace(gram)/N. Primal (N <= T): eig of Xc'Xc. Dual (N > T): eig of XcXc'
    (same predictions, O(T^2 N + T^3))."""
    T, N = X.shape
    mu = X.mean(0)
    Xc = X - mu
    if N <= T:
        G = Xc.T @ Xc
        fl.add(2 * T * N * N + 9 * N ** 3)
        e, Q = np.linalg.eigh(G)

        def proj(Z):
            fl.add(2 * Z.shape[0] * N * N)
            return (Z - mu) @ Q

        def coef(Yc):
            fl.add(2 * T * N * Yc.shape[1] + 2 * N * N * Yc.shape[1])
            return Q.T @ (Xc.T @ Yc)
    else:
        K = Xc @ Xc.T
        fl.add(2 * T * T * N + 9 * T ** 3)
        e, U = np.linalg.eigh(K)
        XU = Xc.T @ U
        fl.add(2 * T * T * N)

        def proj(Z):
            fl.add(2 * Z.shape[0] * N * T)
            return (Z - mu) @ XU

        def coef(Yc):
            fl.add(2 * T * T * Yc.shape[1])
            return U.T @ Yc
    e = np.maximum(e, 0)
    return e, proj, coef, e.sum() / N + 1e-300


def ridge_select_fit(X, Y, fl=None):
    """X: (W+TRAIN+TEST) x N states, Y: same rows x m targets. Returns (pred_test, pred_val
    (out-of-sample, fit-only model), alpha_idx per output, flops). Uses rows [W, W+TRAIN-VAL)
    fit, [W+TRAIN-VAL, W+TRAIN) val, [W+TRAIN, end) test."""
    fl = fl or Flops()
    Y = Y.reshape(len(Y), -1)
    a, b, c = WASHOUT, WASHOUT + TRAIN - VAL, WASHOUT + TRAIN
    m = Y.shape[1]
    # 1) selection on fit/val
    e, proj, coef, lam0 = _basis(X[a:b], fl)
    ym = Y[a:b].mean(0)
    C = coef(Y[a:b] - ym)
    Z = proj(X[b:c])
    k = len(e)
    best_err = np.full(m, np.inf)
    best_i = np.zeros(m, dtype=int)
    Pv = np.zeros((c - b, m))
    for i, al in enumerate(ALPHAS):
        P = Z @ (C / (e + al * lam0)[:, None]) + ym
        fl.add(2 * (c - b) * k * m)
        err = ((P - Y[b:c]) ** 2).mean(0)
        upd = err < best_err
        best_err[upd], best_i[upd] = err[upd], i
        Pv[:, upd] = P[:, upd]
    # 2) refit on all train with chosen alpha per output
    e, proj, coef, lam0 = _basis(X[a:c], fl)
    ym = Y[a:c].mean(0)
    C = coef(Y[a:c] - ym)
    Zt = proj(X[c:])
    k = len(e)
    Pt = np.zeros((len(X) - c, m))
    for i in np.unique(best_i):
        cols = best_i == i
        Pt[:, cols] = Zt @ (C[:, cols] / (e + ALPHAS[i] * lam0)[:, None]) + ym[cols]
        fl.add(2 * (len(X) - c) * k * cols.sum())
    return Pt, Pv, best_i, fl.n


def nrmse(p, y):
    return float(np.sqrt(np.mean((p - y) ** 2) / np.var(y)))


def evaluate_narma(states_fn, seed=NARMA_SEED):
    """states_fn(u) -> X (T x N), X[t] may depend only on u[0..t]. seed: data seed (the fixed
    NARMA_SEED is the reported test; training must use other seeds)."""
    u, d = narma10(T_TOTAL, seed=seed)
    X = np.asarray(states_fn(u), dtype=np.float64)
    assert X.shape[0] == T_TOTAL
    Pt, Pv, ai, fl = ridge_select_fit(X, d[:, None])
    c, b = WASHOUT + TRAIN, WASHOUT + TRAIN - VAL
    return dict(nrmse_test=nrmse(Pt[:, 0], d[c:]), nrmse_val=nrmse(Pv[:, 0], d[b:c]),
                alpha=float(ALPHAS[ai[0]]), readout_flops=fl, N=X.shape[1])


def _sqcorr(P, Y):
    Pc, Yc = P - P.mean(0), Y - Y.mean(0)
    num = (Pc * Yc).sum(0) ** 2
    den = (Pc ** 2).sum(0) * (Yc ** 2).sum(0) + 1e-300
    return num / den


def evaluate_mc(states_fn, max_delay=None):
    """MC = sum_{k=1..max_delay} corr^2(yhat_k, u(t-k)) on test; max_delay default 2N.
    The input gets max(0, K - WASHOUT) extra leading steps (extra washout, dropped) so every
    target u(t-k) in the used rows exists. N is read from a probe call when max_delay is None."""
    if max_delay is None:
        max_delay = 2 * np.asarray(states_fn(mc_input(5))).shape[1]
    K = max_delay
    pre = max(0, K - WASHOUT)
    uf = mc_input(pre + T_TOTAL)
    Xf = np.asarray(states_fn(uf), dtype=np.float64)
    assert Xf.shape[0] == pre + T_TOTAL
    X = Xf[pre:]
    D = mc_targets(uf, K)[pre:]
    Pt, Pv, ai, fl = ridge_select_fit(X, D)
    c, b = WASHOUT + TRAIN, WASHOUT + TRAIN - VAL
    mck = _sqcorr(Pt, D[c:])
    return dict(mc_test=float(mck.sum()), mc_val=float(_sqcorr(Pv, D[b:c]).sum()),
                mc_curve=mck, readout_flops=fl, N=X.shape[1], max_delay=K)
