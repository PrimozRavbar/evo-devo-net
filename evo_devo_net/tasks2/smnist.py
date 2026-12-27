"""Sequential pixel MNIST family as regime-A readout tasks (--task smnist | psmnist | sfmnist | multi).

Data: raw idx gz files in data/mnist/ (MNIST) and data/fashion/ (Fashion-MNIST). Input: 1 pixel per
step, 784 steps, din 1, value / 255. smnist: row-major order; psmnist: one fixed permutation
(PERM_SEED, logged); sfmnist: Fashion-MNIST, row-major.
Splits: train images 0..49999 = fit pool, 50000..59999 = val pool, the 10k test set = test.
Readout (same for every arm, declared): features = [final state, mean state over the 784 steps]
(2n), centered one-vs-all ridge on 10 classes, alpha (ALPHAS) chosen by val accuracy.
Fitness (test=False): N_FIT fit / N_VAL val samples drawn from the data seed (small, for short
screens); score = val accuracy. TEST: fixed seed SMNIST_SEED, ridge fit on N_FIT_TEST fit-pool
samples, alpha by val on N_VAL_TEST, accuracy on the full 10k test set.
All ridge flops and the mean-state accumulation (n per sample-step) are counted (readout_flops).
--task multi (--tasks a,b,c): the SAME genome develops one net per member task on that task's own
input stream (separate developments); fitness = mean member val accuracy (game.episode_smnist)."""
import gzip
import os

import numpy as np

from .dyck import _onehot
from .reservoir import Flops, _basis

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
DIRS = {"mnist": os.path.join(ROOT, "data", "mnist"), "fashion": os.path.join(ROOT, "data", "fashion")}
TASKS = ("smnist", "psmnist", "sfmnist")
PERM_SEED = 12345                     # psmnist pixel permutation (same as scripts/psmnist_check.py)
SMNIST_SEED = 4646
N_FIT, N_VAL = 2000, 1000
N_FIT_TEST, N_VAL_TEST = 20000, 5000
N_TEST = 10000                        # full test set (tests may shrink it)
ALPHAS = 10.0 ** np.arange(-6, 4)
_D = {}


def _idx(path):
    with gzip.open(path, "rb") as f:
        b = f.read()
    nd = b[3]
    dims = [int.from_bytes(b[4 + 4 * i:8 + 4 * i], "big") for i in range(nd)]
    return np.frombuffer(b, np.uint8, offset=4 + 4 * nd).reshape(dims)


def perm():
    return np.random.default_rng(PERM_SEED).permutation(784)


def data(task):
    """(Xtr (60000, 784) uint8 in the task's pixel order, ytr, Xte (10000, 784), yte)."""
    if task not in _D:
        d = DIRS["fashion" if task == "sfmnist" else "mnist"]
        Xtr = _idx(os.path.join(d, "train-images-idx3-ubyte.gz")).reshape(-1, 784)
        Xte = _idx(os.path.join(d, "t10k-images-idx3-ubyte.gz")).reshape(-1, 784)
        ytr = _idx(os.path.join(d, "train-labels-idx1-ubyte.gz")).astype(np.int64)
        yte = _idx(os.path.join(d, "t10k-labels-idx1-ubyte.gz")).astype(np.int64)
        if task == "psmnist":
            p = perm()
            Xtr, Xte = Xtr[:, p], Xte[:, p]
        _D[task] = (Xtr, ytr, Xte, yte)
    return _D[task]


def seqs(X):
    """(B, 784) uint8 -> (B, 784, 1) float inputs."""
    return (np.asarray(X, np.float64) / 255.0)[:, :, None]


def dev_stream(task, T, seed):
    """Development input (T,) (din 1 is scalar in Net.step): pixel sequences of fit-pool images (seeded) concatenated, no reset."""
    Xtr = data(task)[0]
    n = T // 784 + 1
    ii = np.random.default_rng(seed).integers(0, 50000, n)
    return seqs(Xtr[ii]).reshape(-1)[:T]


def evaluate_smnist(query_fn, task, seed=SMNIST_SEED, test=True, n_fit=None, n_val=None):
    """query_fn(U (B, 784, 1)) -> F (B, 2n) = [final state, mean state] from x = 0. Returns dict(
    acc_val, [acc_test], alpha, readout_flops (ridge; caller adds the mean accumulation),
    T = sample-steps run)."""
    Xtr, ytr, Xte, yte = data(task)
    rng = np.random.default_rng(seed)
    nf = n_fit or (N_FIT_TEST if test else N_FIT)
    nv = n_val or (N_VAL_TEST if test else N_VAL)
    fi = rng.choice(50000, nf, replace=False)
    vi = 50000 + rng.choice(10000, nv, replace=False)
    fl = Flops()
    Ff = np.asarray(query_fn(seqs(Xtr[fi])), np.float64)
    Fv = np.asarray(query_fn(seqs(Xtr[vi])), np.float64)
    nT = (nf + nv) * 784
    e, proj, coef, lam0 = _basis(Ff, fl)
    Tg = _onehot(ytr[fi], 10)
    ym = Tg.mean(0)
    C = coef(Tg - ym)
    Z = proj(Fv)
    best = (-1.0, 0)
    for i, al in enumerate(ALPHAS):
        P = Z @ (C / (e + al * lam0)[:, None]) + ym
        fl.add(2 * len(Z) * len(e) * 10 + len(Z) * 10)
        acc = float((P.argmax(1) == ytr[vi]).mean())
        if acc > best[0]:
            best = (acc, i)
    out = dict(acc_val=best[0], alpha=float(ALPHAS[best[1]]))
    if test:
        Xte, yte = Xte[:N_TEST], yte[:N_TEST]
        Ft = np.asarray(query_fn(seqs(Xte)), np.float64)
        nT += len(Xte) * 784
        P = proj(Ft) @ (C / (e + ALPHAS[best[1]] * lam0)[:, None]) + ym
        fl.add(2 * len(Ft) * len(e) * 10 + len(Ft) * 10)
        out["acc_test"] = float((P.argmax(1) == yte).mean())
    out.update(readout_flops=fl.n, T=nT)
    return out
