"""POPGym AutoencodeEasy / CountRecallEasy as reservoir tasks (regime A readout).

The real popgym envs are driven with the oracle action (obs never depend on the action in these
two envs); each obs is one-hot encoded exactly as its space (Autoencode: Tuple(Discrete(2),
Discrete(4)) -> 2+4 = 6; CountRecall: MultiDiscrete([2, 2]) -> 2+2 = 4). Episodes are
concatenated into one input stream; the net state is never reset. Label at step t = the correct
action after observing obs t (answer mask = the steps whose action the env scores).
  Autoencode: obs 0 = reset, 51 watch steps (action ignored), 52 scored play steps (104 obs, the
  last one is terminal and unused). Reward per play step +-1/52.
  CountRecall: 52 obs; the action after obs t (t < 51) is scored against counts[query_t]
  (inclusive of the card dealt at t); reward +-1/51.
Readout: ridge one-vs-all (one-hot targets, centred, intercept) on the net state at answer steps,
alpha from a fixed grid picked by val accuracy (fit split), then refit on fit+val.
Splits (episodes, fixed): N_FIT fit, N_VAL val, N_TEST test, in that order in one stream.
"""
import numpy as np

from .reservoir import Flops, _basis

ALPHAS = 10.0 ** np.arange(-8, 3)
N_FIT, N_VAL, N_TEST = 60, 20, 30
POP_SEED = 4242                         # fixed data seed of the reported TEST
TASKS = {"popauto": 6, "popcount": 4}   # input dim (one-hot)


def input_dim(task):
    return TASKS[task]


def _env(task):
    if task == "popauto":
        from popgym.envs.autoencode import AutoencodeEasy
        return AutoencodeEasy()
    from popgym.envs.count_recall import CountRecallEasy
    return CountRecallEasy()


def _oh(task, obs):
    v = np.zeros(TASKS[task])
    if task == "popauto":
        v[int(obs[0])] = 1.0
        v[2 + int(obs[1])] = 1.0
    else:
        v[int(obs[0])] = 1.0
        v[2 + int(obs[1])] = 1.0
    return v


def episode_stream(task, n_eps, seed):
    """U (T, d) one-hot obs, Y (T,) oracle labels, M (T,) bool answer mask, E (T,) episode id,
    reward scale per answer step."""
    env = _env(task)
    rng = np.random.default_rng([int(seed) & ((1 << 62) - 1), 991])
    U, Y, M, E = [], [], [], []
    for e in range(n_eps):
        obs, _ = env.reset(seed=int(rng.integers(1 << 31)))
        done = False
        while True:
            U.append(_oh(task, obs))
            E.append(e)
            if done:
                Y.append(0)
                M.append(False)
                break
            if task == "popauto":
                play = int(env.mode) == 0
                lab = int(env.deck.suits_idx[env.deck["system"][-1]]) if play else 0
                M.append(play)
            else:
                lab = int(env.counts[env.query])
                M.append(True)
            Y.append(lab)
            obs, _, term, trunc, _ = env.step(lab)
            done = term or trunc
    scale = 1 / 52 if task == "popauto" else 1 / 51
    return np.array(U), np.array(Y), np.array(M), np.array(E), scale


def _onehot(y, k):
    o = np.zeros((len(y), k))
    o[np.arange(len(y)), y] = 1.0
    return o


def _rows(X, Y, M, E, lo, hi):
    s = M & (E >= lo) & (E < hi)
    return X[s], Y[s], E[s]


def ridge_fixed(X, Y, M, E, alpha, fl=None, n_fit=N_FIT, n_val=N_VAL):
    """Cheap fitness: ONE ridge fit with fixed relative alpha (same scaling as ridge_acc:
    alpha * trace(gram)/N) on the fit episodes [0, n_fit), accuracy on the held-out val episodes
    [n_fit, n_fit+n_val). Cholesky solve instead of an eigendecomposition. Returns dict(acc_val,
    alpha, flops)."""
    fl = fl or Flops()
    k = int(Y[M].max()) + 1
    Xf, Yf, _ = _rows(X, Y, M, E, 0, n_fit)
    Xv, Yv, _ = _rows(X, Y, M, E, n_fit, n_fit + n_val)
    T, N = Xf.shape
    mu = Xf.mean(0)
    Xc = Xf - mu
    Tg = _onehot(Yf, k)
    ym = Tg.mean(0)
    Yc = Tg - ym
    if N <= T:                                      # primal: (Xc'Xc + a I) W = Xc'Yc
        Gm = Xc.T @ Xc
        lam = alpha * (np.trace(Gm) / N + 1e-300)
        Lc = np.linalg.cholesky(Gm + lam * np.eye(N))
        Wt = np.linalg.solve(Lc.T, np.linalg.solve(Lc, Xc.T @ Yc))
        fl.add(2 * T * N * N + N ** 3 / 3 + 2 * T * N * k + 2 * N * N * k)
    else:                                           # dual: W = Xc' (XcXc' + a I)^-1 Yc
        Km = Xc @ Xc.T
        lam = alpha * (np.trace(Km) / N + 1e-300)
        Lc = np.linalg.cholesky(Km + lam * np.eye(T))
        Wt = Xc.T @ np.linalg.solve(Lc.T, np.linalg.solve(Lc, Yc))
        fl.add(2 * T * T * N + T ** 3 / 3 + 2 * T * T * k + 2 * T * N * k)
    P = (Xv - mu) @ Wt + ym
    fl.add(2 * len(Xv) * N * k + len(Xv) * k)
    return dict(acc_val=float((P.argmax(1) == Yv).mean()), alpha=float(alpha), flops=fl.n)


def ridge_acc(X, Y, M, E, fl=None, n_fit=N_FIT, n_val=N_VAL, n_test=N_TEST, scale=1.0,
              fit_alpha=0.0):
    """Fit on episodes [0, n_fit), alpha by val accuracy on [n_fit, n_fit+n_val), refit on both,
    test on the next n_test. Returns dict(acc_val, acc_test, reward_test (mean episode reward),
    alpha, flops). fit_alpha > 0 (fitness only, n_test == 0): ridge_fixed instead."""
    if fit_alpha > 0:
        assert n_test == 0, "fit_alpha is an ES-fitness option only; TEST keeps the full fit"
        return ridge_fixed(X, Y, M, E, fit_alpha, fl, n_fit, n_val)
    fl = fl or Flops()
    k = int(Y[M].max()) + 1
    Xf, Yf, _ = _rows(X, Y, M, E, 0, n_fit)
    Xv, Yv, _ = _rows(X, Y, M, E, n_fit, n_fit + n_val)
    e, proj, coef, lam0 = _basis(Xf, fl)
    T = _onehot(Yf, k)
    ym = T.mean(0)
    C = coef(T - ym)
    Z = proj(Xv)
    best = (-1.0, 0)
    for i, al in enumerate(ALPHAS):
        P = Z @ (C / (e + al * lam0)[:, None]) + ym
        fl.add(2 * len(Xv) * len(e) * k + len(Xv) * k)
        acc = float((P.argmax(1) == Yv).mean())
        if acc > best[0]:
            best = (acc, i)
    out = dict(acc_val=best[0], alpha=float(ALPHAS[best[1]]))
    if n_test:
        Xa, Ya, _ = _rows(X, Y, M, E, 0, n_fit + n_val)
        Xt, Yt, Et = _rows(X, Y, M, E, n_fit + n_val, n_fit + n_val + n_test)
        e, proj, coef, lam0 = _basis(Xa, fl)
        T = _onehot(Ya, k)
        ym = T.mean(0)
        C = coef(T - ym)
        P = proj(Xt) @ (C / (e + ALPHAS[best[1]] * lam0)[:, None]) + ym
        fl.add(2 * len(Xt) * len(e) * k + len(Xt) * k)
        ok = P.argmax(1) == Yt
        rew = [scale * (2 * ok[Et == q].sum() - (Et == q).sum()) for q in np.unique(Et)]
        out.update(acc_test=float(ok.mean()), reward_test=float(np.mean(rew)),
                   majority_test=float((Yt == np.bincount(Ya).argmax()).mean()))
    out["flops"] = fl.n
    return out


def episode_starts(E):
    return np.r_[True, E[1:] != E[:-1]]


def task_stream(task, n_eps, seed, L=52):
    """popauto with L != 52: Autoencode-L mirror (auto_stream); otherwise the real env."""
    if task == "popauto" and L != 52:
        return auto_stream(L, n_eps, seed)
    return episode_stream(task, n_eps, seed)


def evaluate_pop(states_fn, task, seed=POP_SEED, test=True, starts=False, n_val=N_VAL, L=52,
                 fit_alpha=0.0):
    """states_fn(U (T, d)) -> X (T, N), X[t] from U[0..t] only. Training: seed from the episode,
    test=False (val acc only, no test episodes generated). Reported TEST: seed POP_SEED.
    n_val: val episodes; L: Autoencode length (popauto only). fit_alpha > 0: one fixed-alpha
    ridge fit for the fitness (training only, never with test=True)."""
    n_test = N_TEST if test else 0
    U, Y, M, E, scale = task_stream(task, N_FIT + n_val + n_test, seed, L)
    X = np.asarray(states_fn(U, episode_starts(E)) if starts else states_fn(U), dtype=np.float64)
    assert X.shape[0] == len(U)
    r = ridge_acc(X, Y, M, E, n_val=n_val, n_test=n_test, scale=scale,
                  fit_alpha=0.0 if test else fit_alpha)
    r["T"] = len(U)
    r["readout_flops"] = r.pop("flops")
    return r


def dev_stream(task, T, seed, with_starts=False, L=52):
    """Development input: T steps of concatenated episodes from its own seed (labels unused).
    with_starts: also the episode-start flags. L: Autoencode length (popauto only)."""
    ep_len = (2 * L + 1 if L != 52 else 104) if task == "popauto" else 52
    n = T // ep_len + 2
    U, _, _, E, _ = task_stream(task, n, seed, L)
    if with_starts:
        return U[:T], episode_starts(E)[:T]
    return U[:T]


def auto_stream(L, n_eps, seed):
    """Autoencode with L cards. L == 52: the real AutoencodeEasy env (episode_stream). Otherwise
    a mirror of its structure: suits iid U{0..3}; obs 0 = (watch, card 1), watch obs for cards
    2..L-1, the last card comes with mode = play, then L scored play steps whose obs is
    (play, suit 0), then one terminal obs (unscored). Labels = watched suits reversed."""
    if L == 52:
        return episode_stream("popauto", n_eps, seed)
    rng = np.random.default_rng([int(seed) & ((1 << 62) - 1), 992, L])
    U, Y, M, E = [], [], [], []
    for e in range(n_eps):
        s = rng.integers(4, size=L)
        for t in range(2 * L + 1):
            v = np.zeros(6)
            if t < L:
                v[1 if t < L - 1 else 0] = 1.0
                v[2 + s[t]] = 1.0
            else:
                v[0] = 1.0
                v[2] = 1.0
            U.append(v)
            E.append(e)
            play = L - 1 <= t < 2 * L - 1
            M.append(play)
            Y.append(int(s[2 * L - 2 - t]) if play else 0)
    return np.array(U), np.array(Y), np.array(M), np.array(E), 1.0 / L
