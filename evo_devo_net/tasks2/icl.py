"""In-context linear regression (Garg et al. 2022 style) as a regime-A reservoir task (--task iclreg).

Task (fixed, from scripts/icl_check.py): each episode draws w ~ N(0, I_d); k pairs are shown one
per step as input [x (d), y = w.x, mask 1]; then one query step [x_q, 0, 0]. Target = w.x_q, read
only at the query step. Defaults d = 10, k = 20 (input dim d + 2, episode length k + 1).
The frozen net is reset to x = 0 at every episode start (episode structure, as in the bars below)
and the readout sees only its state at the query step (plus bias).
Readout: ridge on centred states with intercept, lambda = alpha * trace(gram)/N, alpha from a fixed
grid by val NMSE (fit split), then refit on fit+val and scored once on test.
Splits (episodes, fixed): N_FIT 3000 fit, N_VAL 500 val, N_TEST 1000 test (3000 fit rows: primal
ridge for N up to ~2000). Score: NMSE = mean squared error / var(target) of the split
(0 = least squares / perfect, ~1 = predicting the mean). ES fitness = -NMSE on val.
Bars (scripts/icl_check.py, d 10, k 20, NMSE on 5000 test episodes):
  ESN N 200 / 1000 / 2000: 1.000 / 1.008 / 1.022 (random nets fail);
  GRU-32 0.568, GRU-128 0.461 (BPTT, 10k steps x batch 128);  least squares on the k pairs: 0.
Readout cost at N = 2000 (primal, T = 3000): ~2 T N^2 + 9 N^3 ~ 9.6e10 flops for the selection fit,
again for the refit (TEST only); --fit-alpha (ES fitness only): one Cholesky fit ~2.7e10.
"""
import numpy as np

from .reservoir import Flops, _basis

ALPHAS = 10.0 ** np.arange(-8, 3)
N_FIT, N_VAL, N_TEST = 3000, 500, 1000
ICL_SEED = 4343                          # fixed data seed of the reported TEST
D_DEF, K_DEF = 10, 20


def input_dim(d=D_DEF):
    return d + 2


def episodes(n_eps, seed, d=D_DEF, k=K_DEF):
    """U (n_eps, k+1, d+2) inputs, Y (n_eps,) query targets. Same construction as icl_check."""
    g = np.random.default_rng([int(seed) & ((1 << 62) - 1), 993, d, k])
    w = g.standard_normal((n_eps, d))
    X = g.standard_normal((n_eps, k + 1, d))
    Yall = np.einsum("nkd,nd->nk", X, w)
    m = np.ones((n_eps, k + 1))
    m[:, -1] = 0
    U = np.concatenate([X, (Yall * m)[..., None], m[..., None]], -1)
    return U, Yall[:, -1]


def episode_starts(n_eps, k=K_DEF):
    s = np.zeros((n_eps, k + 1), bool)
    s[:, 0] = True
    return s.reshape(-1)


def dev_stream(T, seed, d=D_DEF, k=K_DEF, with_starts=False):
    """Development input: T steps of concatenated episodes from its own seed (targets unused)."""
    n = T // (k + 1) + 1
    U, _ = episodes(n, seed, d, k)
    U = U.reshape(-1, d + 2)[:T]
    return (U, episode_starts(n, k)[:T]) if with_starts else U


def nmse(pred, y):
    return float(((pred - y) ** 2).mean() / y.var())


def ridge_fixed(Xf, Yf, Xv, Yv, alpha, fl):
    """ES fitness option: ONE ridge fit at fixed relative alpha (Cholesky), NMSE on val."""
    T, N = Xf.shape
    mu, ym = Xf.mean(0), Yf.mean()
    Xc, Yc = Xf - mu, Yf - ym
    if N <= T:
        Gm = Xc.T @ Xc
        lam = alpha * (np.trace(Gm) / N + 1e-300)
        Lc = np.linalg.cholesky(Gm + lam * np.eye(N))
        wt = np.linalg.solve(Lc.T, np.linalg.solve(Lc, Xc.T @ Yc))
        fl.add(2 * T * N * N + N ** 3 / 3 + 2 * T * N + 2 * N * N)
    else:
        Km = Xc @ Xc.T
        lam = alpha * (np.trace(Km) / N + 1e-300)
        Lc = np.linalg.cholesky(Km + lam * np.eye(T))
        wt = Xc.T @ np.linalg.solve(Lc.T, np.linalg.solve(Lc, Yc))
        fl.add(2 * T * T * N + T ** 3 / 3 + 2 * T * T + 2 * T * N)
    P = (Xv - mu) @ wt + ym
    fl.add(2 * len(Xv) * N)
    return dict(nmse_val=nmse(P, Yv), alpha=float(alpha))


def ridge_nmse(X, Y, n_fit=N_FIT, n_val=N_VAL, n_test=N_TEST, fit_alpha=0.0, fl=None):
    """X (n_eps, N) query-step states in split order fit|val|test, Y (n_eps,). Alpha by val NMSE
    on the fit-only model; with n_test: refit on fit+val, NMSE on test. fit_alpha > 0 (fitness
    only, n_test == 0): ridge_fixed. Returns dict(nmse_val, [nmse_test], alpha, flops)."""
    fl = fl or Flops()
    a, b, c = n_fit, n_fit + n_val, n_fit + n_val + n_test
    if fit_alpha > 0:
        assert n_test == 0, "fit_alpha is an ES-fitness option only; TEST keeps the full fit"
        out = ridge_fixed(X[:a], Y[:a], X[a:b], Y[a:b], fit_alpha, fl)
        out["flops"] = fl.n
        return out
    e, proj, coef, lam0 = _basis(X[:a], fl)
    ym = Y[:a].mean()
    C = coef((Y[:a] - ym)[:, None])[:, 0]
    Z = proj(X[a:b])
    best = (np.inf, 0)
    for i, al in enumerate(ALPHAS):
        P = Z @ (C / (e + al * lam0)) + ym
        fl.add(2 * len(Z) * len(e))
        err = nmse(P, Y[a:b])
        if err < best[0]:
            best = (err, i)
    out = dict(nmse_val=best[0], alpha=float(ALPHAS[best[1]]))
    if n_test:
        e, proj, coef, lam0 = _basis(X[:b], fl)
        ym = Y[:b].mean()
        C = coef((Y[:b] - ym)[:, None])[:, 0]
        P = proj(X[b:c]) @ (C / (e + ALPHAS[best[1]] * lam0)) + ym
        fl.add(2 * n_test * len(e))
        out["nmse_test"] = nmse(P, Y[b:c])
    out["flops"] = fl.n
    return out


def evaluate_icl(query_fn, seed=ICL_SEED, test=True, d=D_DEF, k=K_DEF, fit_alpha=0.0):
    """query_fn(U (B, k+1, d+2)) -> X (B, N): state at the query step, each episode from x = 0.
    Training: seed from the ES episode, test=False (val only, no test episodes generated).
    Reported TEST: seed ICL_SEED. Returns dict(nmse_val, [nmse_test], alpha, readout_flops,
    T = forward steps run)."""
    n_test = N_TEST if test else 0
    U, Y = episodes(N_FIT + N_VAL + n_test, seed, d, k)
    X = np.asarray(query_fn(U), dtype=np.float64)
    assert X.shape[0] == len(U)
    r = ridge_nmse(X, Y, n_test=n_test, fit_alpha=0.0 if test else fit_alpha)
    r["T"] = U.shape[0] * U.shape[1]
    r["readout_flops"] = r.pop("flops")
    return r
