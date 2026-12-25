"""Delayed n-bit parity as a regime-A reservoir task (--task parity).

Task (fixed): each episode is a stream of T random bits b_t in {0, 1}, input u_t = 2 b_t - 1 on one
channel (nothing else). Target = parity (XOR) of the n bits b_{T-tau-n} .. b_{T-tau-1}, i.e. the n
bits ending tau steps before the end of the episode (2 classes, read only at the last step).
Needs T >= n + tau. Defaults n = 5, tau = 10, T = 30. Bits iid Bernoulli(1/2) from the data seed.
The frozen net is reset to x = 0 at every episode start and the readout sees only its state after
the last step (frozen_query). Readout: the Dyck one-vs-all ridge (dyck.ridge_acc, k = 2 classes):
alpha by val accuracy (fit split), refit on fit+val, test once. Score = accuracy; ES fitness = val
accuracy. Splits (episodes, fixed): 3000 fit, 500 val, 1000 test; reported TEST from the fixed data
seed PARITY_SEED. Development stream = concatenated episodes from its own seed (targets unused).
"""
import numpy as np

from . import dyck as D

N_FIT, N_VAL, N_TEST = D.N_FIT, D.N_VAL, D.N_TEST
PARITY_SEED = 6161                       # fixed data seed of the reported TEST
N_DEF, TAU_DEF, T_DEF = 5, 10, 30


def input_dim():
    return 1


def episodes(n_eps, seed, n=N_DEF, tau=TAU_DEF, T=T_DEF):
    """U (n_eps, T, 1) inputs in {-1, +1}, Y (n_eps,) int parity of bits [T-tau-n, T-tau)."""
    assert n >= 1 and tau >= 0 and T >= n + tau
    g = np.random.default_rng([int(seed) & ((1 << 62) - 1), 2718, n, tau, T])
    Bt = g.integers(0, 2, (n_eps, T))
    Y = Bt[:, T - tau - n:T - tau].sum(1) % 2
    return (2.0 * Bt - 1.0)[..., None], Y.astype(np.int64)


def episode_starts(n_eps, T=T_DEF):
    s = np.zeros((n_eps, T), bool)
    s[:, 0] = True
    return s.reshape(-1)


def dev_stream(Td, seed, n=N_DEF, tau=TAU_DEF, T=T_DEF, with_starts=False):
    """Development input: Td steps of concatenated episodes from its own seed (targets unused)."""
    m = Td // T + 1
    U, _ = episodes(m, seed, n, tau, T)
    U = U.reshape(-1, 1)[:Td]
    return (U, episode_starts(m, T)[:Td]) if with_starts else U


def evaluate_parity(query_fn, seed=PARITY_SEED, test=True, n=N_DEF, tau=TAU_DEF, T=T_DEF,
                    fit_alpha=0.0):
    """query_fn(U (B, T, 1)) -> X (B, N): state after the last step, each episode from x = 0.
    Returns dict(acc_val, [acc_test, majority_test], alpha, readout_flops, T = forward steps)."""
    n_test = N_TEST if test else 0
    U, Y = episodes(N_FIT + N_VAL + n_test, seed, n, tau, T)
    X = np.asarray(query_fn(U), dtype=np.float64)
    assert X.shape[0] == len(U)
    r = D.ridge_acc(X, Y, 2, n_test=n_test, fit_alpha=0.0 if test else fit_alpha)
    r["T"] = U.shape[0] * U.shape[1]
    r["readout_flops"] = r.pop("flops")
    return r
