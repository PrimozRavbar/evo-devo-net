"""Chaotic forecasting, a family of task versions: Lorenz-96 with D sites and forcing F, name l96_<D>_<F>. The net sees all D sites
(standardised, x U_SCALE), a ridge readout is fitted to the next step, then the net runs on its own predictions.
Score vpt: mean over windows of the time until the rms error over sites exceeds 0.4 SD, in model time units (Lyapunov times for F 8: x 1.68).
Development, fit, validation and test come from different stretches (development: another start state). The ES score uses the short
protocol (FIT_ES fit steps, 10 validation windows); TEST: the long one, alpha by validation, 20 other windows. The TEST windows of l96_40_8 were already
read for untrained nets (runs/l96); those of the held-out versions were not."""
import functools

import numpy as np
import scipy.linalg as sl

DT, U_SCALE, THR = 0.02, 0.5, 0.4
WASH, WARM, HOR, GAP, N_VAL, N_TEST = 500, 200, 500, 100, 10, 20
FIT_ES, FIT_TEST, HOR_ES, ALPHAS = 6000, 20000, 250, (1e-8, 1e-6, 1e-4)
ES = ("l96_40_8", "l96_40_10", "l96_20_8")
HELD_OUT = ("l96_60_8", "l96_40_12")
TASKS = {t: dict(din=int(t.split("_")[1]), F=float(t.split("_")[2])) for t in ES + HELD_OUT}
EPISODE = 100                                               # development: "clip" length for the try-and-keep pair history


def traj(D, F, n, seed):
    k = np.arange(D)
    p1, m1, m2 = (k + 1) % D, (k - 1) % D, (k - 2) % D
    f = lambda x: (x[p1] - x[m2]) * x[m1] - x + F  # noqa: E731
    x, out, h = F + np.random.default_rng(seed).normal(size=D), np.empty((n, D)), DT / 2
    for i in range(-1000, 2 * n):
        a = f(x)
        b = f(x + h / 2 * a)
        c = f(x + h / 2 * b)
        d = f(x + h * c)
        x = x + h / 6 * (a + 2 * b + 2 * c + d)
        if i >= 0 and i % 2 == 0:
            out[i // 2] = x
    return out


@functools.lru_cache(4)
def data(t):
    """(fit stretch, val windows, test windows), standardised by the fit stretch."""
    ln, n0 = WARM + HOR, WASH + FIT_TEST
    y = traj(TASKS[t]["din"], TASKS[t]["F"], n0 + 1 + (N_VAL + N_TEST) * (ln + GAP) + 1, 7)
    y = (y - y[:FIT_TEST].mean()) / y[:FIT_TEST].std()
    w = np.stack([y[(s := n0 + 1 + GAP + i * (ln + GAP)):s + ln] for i in range(N_VAL + N_TEST)])
    return y[:n0 + 1], w[:N_VAL], w[N_VAL:]


@functools.lru_cache(8)                                     # the genomes of an iteration share it; read only
def dev_stream(t, T_d, seed):
    y = traj(TASKS[t]["din"], TASKS[t]["F"], T_d, [99, int(seed) & ((1 << 62) - 1)])
    return (y - y.mean()) / y.std() * U_SCALE


def score(make, N, t, test):
    """make(B) -> step(u (B, D)) -> x (B, N), from x = 0. dict(val, test, alpha, steps: net steps run, readout_flops)."""
    y, val, tst = data(t)
    T, hor, D = (FIT_TEST, HOR, y.shape[1]) if test else (FIT_ES, HOR_ES, y.shape[1])
    dual = N + 1 > T                                         # same solution, T x T system: memory does not grow with N^2
    st, X, steps = make(1), np.ones((T, N + 1), np.float32 if dual and N > 12000 else np.float64), WASH + T
    for k in range(WASH + T):
        x = st(y[k][None] * U_SCALE)
        if k >= WASH:
            X[k - WASH, :N] = x[0]
    Y = y[WASH + 1:WASH + T + 1]
    if dual:
        A, C = np.zeros((T, T)), Y
        for k in range(0, N + 1, 2000):
            Z = X[:, k:k + 2000].astype(np.float64)
            A += Z @ Z.T
    else:
        A, C = X.T @ X, X.T @ Y
        X = None
    diag = A.diagonal().copy()

    def roll(W, z):
        st, u, v, n = make(len(z)), z[:, 0], np.full(len(z), hor), 0
        for k in range(WARM + hor - 1):
            x = st(u * U_SCALE)
            n += 1
            u = z[:, k + 1]
            if k >= WARM - 1:
                h = np.clip(x @ W[:-1] + W[-1], -5, 5)
                v[(np.sqrt(((h - u) ** 2).mean(1)) > THR) & (v == hor)] = k - WARM + 1
                u = h
                if (v < hor).all():
                    break
        return float(v.mean() * DT), n * len(z)
    best = None
    for a in ALPHAS:
        A[np.diag_indices_from(A)] = diag + a * T
        W = sl.cho_solve(sl.cho_factor(A, lower=True, check_finite=False), C)
        if dual:                                             # huge N: in blocks, no float64 copy of X
            W = np.concatenate([X[:, k:k + 2000].T @ W for k in range(0, N + 1, 2000)]) if N > 12000 else X.T @ W
        s, n = roll(W, val)
        steps += n
        if best is None or s > best[0]:
            best = (s, a, W)
    ts, n = roll(best[2], tst) if test else (None, 0)
    M = N + 1
    return dict(val=best[0], test=ts, alpha=best[1], steps=steps + n,
                readout_flops=(T * T * M + len(ALPHAS) * (T ** 3 / 3 + 2 * T * T * D + 2 * T * M * D) if dual else
                               T * M * (M + 2 * D) + len(ALPHAS) * (M ** 3 / 3 + 2 * M * M * D)) + 2 * M * D * (steps + n))
