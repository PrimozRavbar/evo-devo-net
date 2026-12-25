"""Bounded Dyck (Dyck-(k, m), Hewitt et al. 2020) as a regime-A reservoir task (--task dyck).

Task (fixed): each episode is a stream of T brackets of k types. Input per step: one-hot over 2k
channels (open_i = channel i, close_i = channel k + i), nothing else. Nesting depth stays in
[0, m] and at least one bracket is open at the end. Target = type of the top open bracket at the
end of the episode (k classes, read only at the last step).
Generator (fixed, `episodes`): a random walk on the depth with a stack. At each step, with
depth d and r steps left (this one included): open is allowed iff d < m; close is allowed iff
d > 0 and not (r == 1 and d == 1) (the last step never empties the stack). If both are allowed,
open with probability 1/2. An open pushes a uniform random type; a close pops the top (matching
type). Needs m >= 2 (then a legal move always exists). Defaults k = 4, m = 8, T = 40.
The frozen net is reset to x = 0 at every episode start and the readout sees only its state
after the last step (frozen_query).
Readout: ridge one-vs-all on one-hot targets (as the POPGym classification readout): centred
states with intercept, lambda = alpha * trace(gram)/N, alpha from a fixed grid by val accuracy
(fit split), refit on fit+val, test once. Score = accuracy (argmax). ES fitness = val accuracy.
Splits (episodes, fixed): N_FIT 3000 fit, N_VAL 500 val, N_TEST 1000 test, all from the fixed
data seed DYCK_SEED for the reported TEST. Development stream = concatenated episodes from its
own seed (targets unused). Readout flops counted as in icl / popgym.
"""
import numpy as np

from .reservoir import Flops, _basis

ALPHAS = 10.0 ** np.arange(-8, 3)
N_FIT, N_VAL, N_TEST = 3000, 500, 1000
DYCK_SEED = 5151                         # fixed data seed of the reported TEST
K_DEF, M_DEF, T_DEF = 4, 8, 40


def input_dim(k=K_DEF):
    return 2 * k


def episodes(n_eps, seed, k=K_DEF, m=M_DEF, T=T_DEF, with_depth=False):
    """U (n_eps, T, 2k) one-hot inputs, Y (n_eps,) int type of the top open bracket at the end.
    with_depth: also D (n_eps, T) depth after each step."""
    assert m >= 2 and k >= 1 and T >= 1
    g = np.random.default_rng([int(seed) & ((1 << 62) - 1), 4711, k, m, T])
    stack = np.zeros((n_eps, m + 1), np.int64)
    d = np.zeros(n_eps, np.int64)
    U = np.zeros((n_eps, T, 2 * k))
    D = np.zeros((n_eps, T), np.int64)
    rows = np.arange(n_eps)
    for t in range(T):
        r = T - t
        can_open = d < m
        can_close = (d > 0) & ~((r == 1) & (d == 1))
        coin = g.random(n_eps) < 0.5
        typ = g.integers(0, k, n_eps)
        op = can_open & (coin | ~can_close)
        cl = ~op
        assert can_close[cl].all()
        o = np.flatnonzero(op)
        stack[o, d[o]] = typ[o]
        U[o, t, typ[o]] = 1.0
        d[o] += 1
        c = np.flatnonzero(cl)
        d[c] -= 1
        U[c, t, k + stack[c, d[c]]] = 1.0
        D[:, t] = d
    assert (d >= 1).all() and (D <= m).all() and (D >= 0).all()
    Y = stack[rows, d - 1]
    return (U, Y, D) if with_depth else (U, Y)


def episode_starts(n_eps, T=T_DEF):
    s = np.zeros((n_eps, T), bool)
    s[:, 0] = True
    return s.reshape(-1)


def dev_stream(Td, seed, k=K_DEF, m=M_DEF, T=T_DEF, with_starts=False):
    """Development input: Td steps of concatenated episodes from its own seed (targets unused)."""
    n = Td // T + 1
    U, _ = episodes(n, seed, k, m, T)
    U = U.reshape(-1, 2 * k)[:Td]
    return (U, episode_starts(n, T)[:Td]) if with_starts else U


def _onehot(y, k):
    o = np.zeros((len(y), k))
    o[np.arange(len(y)), y] = 1.0
    return o


def ridge_fixed(Xf, Yf, Xv, Yv, k, alpha, fl):
    """ES fitness option: ONE one-vs-all ridge fit at fixed relative alpha (Cholesky), val acc."""
    T, N = Xf.shape
    mu = Xf.mean(0)
    Xc = Xf - mu
    Tg = _onehot(Yf, k)
    ym = Tg.mean(0)
    Yc = Tg - ym
    if N <= T:
        Gm = Xc.T @ Xc
        lam = alpha * (np.trace(Gm) / N + 1e-300)
        Lc = np.linalg.cholesky(Gm + lam * np.eye(N))
        Wt = np.linalg.solve(Lc.T, np.linalg.solve(Lc, Xc.T @ Yc))
        fl.add(2 * T * N * N + N ** 3 / 3 + 2 * T * N * k + 2 * N * N * k)
    else:
        Km = Xc @ Xc.T
        lam = alpha * (np.trace(Km) / N + 1e-300)
        Lc = np.linalg.cholesky(Km + lam * np.eye(T))
        Wt = Xc.T @ np.linalg.solve(Lc.T, np.linalg.solve(Lc, Yc))
        fl.add(2 * T * T * N + T ** 3 / 3 + 2 * T * T * k + 2 * T * N * k)
    P = (Xv - mu) @ Wt + ym
    fl.add(2 * len(Xv) * N * k + len(Xv) * k)
    return dict(acc_val=float((P.argmax(1) == Yv).mean()), alpha=float(alpha))


def ridge_acc(X, Y, k, n_fit=N_FIT, n_val=N_VAL, n_test=N_TEST, fit_alpha=0.0, fl=None):
    """X (n_eps, N) final states in split order fit|val|test, Y (n_eps,) int classes in [0, k).
    Alpha by val accuracy of the fit-only model; with n_test: refit on fit+val, accuracy on test.
    fit_alpha > 0 (fitness only, n_test == 0): ridge_fixed. Returns dict(acc_val, [acc_test,
    majority_test], alpha, flops)."""
    fl = fl or Flops()
    a, b, c = n_fit, n_fit + n_val, n_fit + n_val + n_test
    if fit_alpha > 0:
        assert n_test == 0, "fit_alpha is an ES-fitness option only; TEST keeps the full fit"
        out = ridge_fixed(X[:a], Y[:a], X[a:b], Y[a:b], k, fit_alpha, fl)
        out["flops"] = fl.n
        return out
    e, proj, coef, lam0 = _basis(X[:a], fl)
    Tg = _onehot(Y[:a], k)
    ym = Tg.mean(0)
    C = coef(Tg - ym)
    Z = proj(X[a:b])
    best = (-1.0, 0)
    for i, al in enumerate(ALPHAS):
        P = Z @ (C / (e + al * lam0)[:, None]) + ym
        fl.add(2 * len(Z) * len(e) * k + len(Z) * k)
        acc = float((P.argmax(1) == Y[a:b]).mean())
        if acc > best[0]:
            best = (acc, i)
    out = dict(acc_val=best[0], alpha=float(ALPHAS[best[1]]))
    if n_test:
        e, proj, coef, lam0 = _basis(X[:b], fl)
        Tg = _onehot(Y[:b], k)
        ym = Tg.mean(0)
        C = coef(Tg - ym)
        P = proj(X[b:c]) @ (C / (e + ALPHAS[best[1]] * lam0)[:, None]) + ym
        fl.add(2 * n_test * len(e) * k + n_test * k)
        out["acc_test"] = float((P.argmax(1) == Y[b:c]).mean())
        out["majority_test"] = float((Y[b:c] == np.bincount(Y[:b], minlength=k).argmax()).mean())
    out["flops"] = fl.n
    return out


def evaluate_dyck(query_fn, seed=DYCK_SEED, test=True, k=K_DEF, m=M_DEF, T=T_DEF, fit_alpha=0.0):
    """query_fn(U (B, T, 2k)) -> X (B, N): state after the last step, each episode from x = 0.
    Training: seed from the ES episode, test=False (val only, no test episodes generated).
    Reported TEST: seed DYCK_SEED. Returns dict(acc_val, [acc_test, majority_test], alpha,
    readout_flops, T = forward steps run)."""
    n_test = N_TEST if test else 0
    U, Y = episodes(N_FIT + N_VAL + n_test, seed, k, m, T)
    X = np.asarray(query_fn(U), dtype=np.float64)
    assert X.shape[0] == len(U)
    r = ridge_acc(X, Y, k, n_test=n_test, fit_alpha=0.0 if test else fit_alpha)
    r["T"] = U.shape[0] * U.shape[1]
    r["readout_flops"] = r.pop("flops")
    return r
