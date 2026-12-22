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
