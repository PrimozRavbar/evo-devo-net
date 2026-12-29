"""Lorenz-96 closed-loop forecast (40 sites, F 8, full state): data and scoring as in scripts/l96_check.py, for any step function."""
import numpy as np
import scipy.linalg as sl

D, F, DT, LAM = 40, 8.0, 0.02, 1.68
WASH, TRAIN, WARM, HOR = 500, 20000, 200, 500


def traj(n, seed):
    f = lambda x: (np.roll(x, -1) - np.roll(x, 2)) * np.roll(x, 1) - x + F  # noqa: E731
    x, out, h = F + np.random.default_rng(seed).normal(size=D), np.empty((n, D)), DT / 2
    for i in range(-1000, 2 * n):
        a = f(x); b = f(x + h / 2 * a); c = f(x + h / 2 * b); d = f(x + h * c)  # noqa: E702
        x = x + h / 6 * (a + 2 * b + 2 * c + d)
        if i >= 0 and i % 2 == 0:
            out[i // 2] = x
    return out


def data(n_w=30):
    ln = WARM + HOR
    y = traj(WASH + TRAIN + 1 + n_w * (ln + 100) + 1, 7)
    y = (y - y[:TRAIN].mean()) / y[:TRAIN].std()
    w = np.stack([y[(s := WASH + TRAIN + 101 + i * (ln + 100)):s + ln] for i in range(n_w)])
    return y, w[:10], w[10:]


def score(make, N, y, val, test, alphas=(1e-8, 1e-6, 1e-4)):
    """make(B) -> step(u (B, D)) -> x (B, N). Ridge on TRAIN steps; alpha by validation. (val, test, alpha), Lyapunov times."""
    st, X = make(1), np.ones((TRAIN, N + 1))
    for t in range(WASH + TRAIN):
        x = st(y[t][None])
        if t >= WASH:
            X[t - WASH, :N] = x[0]
    Gm, C = X.T @ X, X.T @ y[WASH + 1:WASH + TRAIN + 1]
    del X

    def roll(W, z):
        st, u, v = make(len(z)), z[:, 0], np.full(len(z), HOR)
        for t in range(WARM + HOR - 1):
            x = st(u)
            u = z[:, t + 1]
            if t >= WARM - 1:
                h = np.clip(x @ W[:-1] + W[-1], -5, 5)
                bad = (np.sqrt(((h - u) ** 2).mean(1)) > 0.4) & (v == HOR)
                v[bad] = t - WARM + 1
                u = h
                if (v < HOR).all():
                    break
        return v.mean() * DT * LAM
    best = (-1, None, None)
    for a in alphas:
        W = sl.solve(Gm + a * TRAIN * np.eye(N + 1), C, assume_a="pos")
        s = roll(W, val)
        if s > best[0]:
            best = (s, W, a)
    return best[0], roll(best[1], test), best[2]
