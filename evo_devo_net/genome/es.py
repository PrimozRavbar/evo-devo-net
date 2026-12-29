"""OpenAI-ES (the only learner): antithetic pairs, centred-rank fitness, Adam. Uses only the
episode scores; nothing flows through the hypernet."""
from __future__ import annotations

import numpy as np


def centred_ranks(x: np.ndarray) -> np.ndarray:
    """Ranks scaled to [-0.5, 0.5]; ties get their average rank."""
    _, inv, cnt = np.unique(x, return_inverse=True, return_counts=True)
    avg = np.cumsum(cnt) - (cnt + 1) / 2.0                                 # average 0-based rank per unique value
    return avg[inv.ravel()] / (x.size - 1) - 0.5


def noise(seed: int, it: int, k: int, P: int) -> np.ndarray:
    return np.random.default_rng([seed, it, k, 1]).standard_normal(P)


def ep_seed(seed: int, it: int, k: int) -> int:
    return int(np.random.default_rng([seed, it, k, 2]).integers(1 << 62))


def es_grad(eps: np.ndarray, s_plus: np.ndarray, s_minus: np.ndarray, sigma: float) -> np.ndarray:
    """eps (n_pairs, P); scores of theta + sigma eps and theta - sigma eps. Ascent direction."""
    r = centred_ranks(np.concatenate([s_plus, s_minus]))
    n = s_plus.size
    return (r[:n] - r[n:]) @ eps / (2 * n * sigma)


class Adam:
    def __init__(self, P: int, lr: float = 0.01, b1: float = 0.9, b2: float = 0.999, e: float = 1e-8):
        self.lr, self.b1, self.b2, self.e = lr, b1, b2, e
        self.m, self.v, self.t = np.zeros(P), np.zeros(P), 0

    def step(self, theta: np.ndarray, g: np.ndarray) -> np.ndarray:
        """Gradient ascent step."""
        self.t += 1
        self.m = self.b1 * self.m + (1 - self.b1) * g
        self.v = self.b2 * self.v + (1 - self.b2) * g * g
        mh = self.m / (1 - self.b1 ** self.t)
        vh = self.v / (1 - self.b2 ** self.t)
        return theta + self.lr * mh / (np.sqrt(vh) + self.e)


def es_update_flops(n_pairs: int, P: int) -> int:
    """Noise generation (~2P each) + rank-weighted sum (2P each) + Adam (~12P)."""
    return n_pairs * 4 * P + 12 * P


ELITE_TOL = 1.0                                                            # fixed


def elite_step(theta, opt: Adam, g, centre_eval, elite: bool, tol: float = ELITE_TOL):
    """Adam step, then score old and new centres on the same episode (centre_eval(old, new) -> scores).
    elite: if new < old - tol, revert theta and Adam's moments to their pre-step values.
    Returns (theta, accepted centre's score, reverted)."""
    old = (theta.copy(), opt.m.copy(), opt.v.copy(), opt.t)
    new = opt.step(theta, g)
    f_old, f_new = centre_eval(old[0], new)
    if elite and f_new < f_old - tol:
        opt.m, opt.v, opt.t = old[1], old[2], old[3]
        return old[0], f_old, True
    return new, f_new, False


def top_mu_weights(M: int) -> np.ndarray:
    """Log-rank weights w_i = log(M + 0.5) - log(i), i = 1..M, normalised to sum 1."""
    w = np.log(M + 0.5) - np.log(np.arange(1, M + 1))
    return w / w.sum()


def top_mu_grad(eps: np.ndarray, s_plus: np.ndarray, s_minus: np.ndarray, sigma: float, M: int) -> np.ndarray:
    """Only the top M of the 2n perturbed scores count, each with its own sign (+eps or -eps);
    log-rank weights, the rest weight 0. Uses only the scores."""
    n = s_plus.size
    sc = np.concatenate([s_plus, s_minus])
    order = np.argsort(-sc, kind="stable")[:M]
    w = top_mu_weights(M)
    sign = np.where(order < n, 1.0, -1.0)
    return (w * sign) @ eps[order % n] / sigma


def rs_pick(scores: np.ndarray) -> int:
    """scores (R, n_seeds): index of the genome with the best worst-case score."""
    return int(np.argmax(scores.min(1)))


class SepCMA:
    """sep-CMA-ES (diagonal covariance, Ros & Hansen 2008) with mirrored (antithetic) sampling.
    Maximises. Ranks only: the top mu = lam/2 get log weights, the rest 0. All bookkeeping is O(lam P)."""

    def __init__(self, m: np.ndarray, sigma: float, lam: int, seed: int):
        N = m.size
        self.N, self.lam, self.mu, self.seed = N, lam, lam // 2, seed
        w = np.log(self.mu + 0.5) - np.log(np.arange(1, self.mu + 1))
        self.w = w / w.sum()
        self.mueff = 1.0 / np.sum(self.w ** 2)
        mueff = self.mueff
        self.cc = (4 + mueff / N) / (N + 4 + 2 * mueff / N)
        self.cs = (mueff + 2) / (N + mueff + 5)
        c1 = 2 / ((N + 1.3) ** 2 + mueff)
        cmu = 2 * (mueff - 2 + 1 / mueff) / ((N + 2) ** 2 + mueff)
        self.c1 = c1 * (N + 2) / 3                                         # sep-CMA learning rates
        self.cmu = min(1 - self.c1, cmu * (N + 2) / 3)
        self.damps = 1 + 2 * max(0.0, np.sqrt((mueff - 1) / (N + 1)) - 1) + self.cs
        self.chiN = np.sqrt(N) * (1 - 1 / (4 * N) + 1 / (21 * N ** 2))
        self.m, self.sigma = m.copy(), float(sigma)
        self.C = np.ones(N)
        self.pc, self.ps = np.zeros(N), np.zeros(N)
        self.gen = 0
        self.ys = None

    def ask(self, it: int):
        z = np.stack([noise(self.seed, it, k, self.N) for k in range(self.lam // 2)])
        y = z * np.sqrt(self.C)
        self.ys = np.concatenate([y, -y])                                  # mirrored pairs: k and k + lam/2
        return [self.m + self.sigma * yk for yk in self.ys]

    def tell(self, scores: np.ndarray):
        order = np.argsort(-scores, kind="stable")[: self.mu]
        ysel = self.ys[order]
        yw = self.w @ ysel
        self.m = self.m + self.sigma * yw
        cs, cc, mueff = self.cs, self.cc, self.mueff
        self.ps = (1 - cs) * self.ps + np.sqrt(cs * (2 - cs) * mueff) * yw / np.sqrt(self.C)
        nps = np.linalg.norm(self.ps)
        hsig = nps / np.sqrt(1 - (1 - cs) ** (2 * (self.gen + 1))) / self.chiN < 1.4 + 2 / (self.N + 1)
        self.pc = (1 - cc) * self.pc + hsig * np.sqrt(cc * (2 - cc) * mueff) * yw
        self.C = (1 - self.c1 - self.cmu) * self.C \
            + self.c1 * (self.pc ** 2 + (1 - hsig) * cc * (2 - cc) * self.C) \
            + self.cmu * (self.w @ ysel ** 2)
        self.sigma *= np.exp((cs / self.damps) * (nps / self.chiN - 1))
        self.gen += 1

    def flops(self) -> int:
        """Per generation: sampling (noise ~2P + scale + add, per candidate) + update (weighted sums,
        paths, diagonal covariance, norms) + sort."""
        return (4 * self.lam + 6 * self.mu + 30) * self.N + self.lam * 8


class EliteGA:
    """(mu + lam) ES: children are antithetic pairs parent +/- sigma eps (parent k % #parents);
    parents are re-scored every generation on that generation's seeds (never cached); the top mu
    of parents + children survive. Fixed sigma. active (--game-gene): parent -> bool mask (P,) of the
    numbers its game uses; the others are copied to its children unperturbed. None: all are perturbed."""

    def __init__(self, theta0: np.ndarray, sigma: float, mu: int, lam: int, seed: int, active=None):
        self.active, self.n_active = active, None
        self.parents = [theta0.copy()]
        self.sigma, self.mu, self.lam, self.seed, self.P = sigma, mu, lam, seed, theta0.size
        self.cands = None

    def ask(self, it: int):
        kids = []
        ms = [self.active(p) for p in self.parents] if self.active else None
        self.n_active = int(max(m.sum() for m in ms)) if ms else None
        for k in range(self.lam // 2):
            p, e = self.parents[k % len(self.parents)], noise(self.seed, it, k, self.P)
            if ms:
                e = np.where(ms[k % len(self.parents)], e, 0.0)
            kids += [p + self.sigma * e, p - self.sigma * e]
        self.cands = list(self.parents) + kids
        return self.cands

    def tell(self, scores: np.ndarray):
        order = np.argsort(-scores, kind="stable")[: self.mu]
        self.parents = [self.cands[i].copy() for i in order]

    def flops(self) -> int:
        P = self.n_active or self.P
        return 4 * (self.lam // 2) * P + 2 * self.lam * P + (self.lam + self.mu) * 8
