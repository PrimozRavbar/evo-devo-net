"""Char-level language modelling on tiny Shakespeare as a regime-A readout task (--task charlm).

Data: data/charlm/tinyshakespeare.txt, vocab = sorted chars (V = 65), splits 90 / 5 / 5 % train /
val / test (as scripts/charlm_check.py). Input: one-hot of the current char in a FIXED channel
order = one seeded random permutation of the vocab (VOCAB_PERM_SEED; channel of char c = PERM[c]),
the same everywhere and never changed (with --in-layout group --in-C 5 an input HN reads 5
consecutive channels = 5 chars chosen by this permutation, not by char frequency or identity).
Readout: the frozen net runs from x = 0 on a contiguous segment (WASH washout steps dropped);
one-vs-all ridge from the state at step t to the char at t + 1, fit on N_FIT train-split chars at
a seeded random offset, alpha (ALPHAS) by val accuracy on N_VAL val-split chars (seeded offset).
Score = val next-char accuracy; bits/char from a temperature softmax over the ridge outputs
(temperature in TEMPS chosen on val, as charlm_check). TEST: fixed offsets (CHARLM_SEED), test
accuracy / bpc on N_TEST test-split chars with the fit-only model at the val-chosen alpha.
All ridge flops are counted (readout_flops)."""
import os

import numpy as np

from .dyck import _onehot
from .reservoir import Flops, _basis

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
PATH = os.path.join(ROOT, "data", "charlm", "tinyshakespeare.txt")
VOCAB_PERM_SEED = 6565
N_FIT, N_VAL, N_TEST, WASH = 20000, 5000, 20000, 200
CHARLM_SEED = 4545
ALPHAS = 10.0 ** np.arange(-8, 3)
TEMPS = (1.0, 3.0, 10.0, 30.0)
REFS = ("CONTROL refs (acc_test): GRU H64 0.504, H256 0.578, H1024 0.580 (4000 steps); "
        "ESN N500 0.350, N2000 0.389 (100k train)")
_D = {}


def data():
    """(ids train, val, test, V, PERM)."""
    if not _D:
        txt = open(PATH).read()
        chars = sorted(set(txt))
        lut = {c: i for i, c in enumerate(chars)}
        ids = np.fromiter((lut[c] for c in txt), np.int64, len(txt))
        n = len(ids)
        V = len(chars)
        _D.update(tr=ids[:int(.9 * n)], va=ids[int(.9 * n):int(.95 * n)], te=ids[int(.95 * n):], V=V,
                  perm=np.random.default_rng(VOCAB_PERM_SEED).permutation(V))
    return _D["tr"], _D["va"], _D["te"], _D["V"], _D["perm"]


def input_dim():
    return data()[3]


def onehot(ids):
    _, _, _, V, perm = data()
    U = np.zeros((len(ids), V))
    U[np.arange(len(ids)), perm[ids]] = 1.0
    return U


def dev_stream(T, seed):
    """Development input: T one-hot chars from a seeded random offset of the train split."""
    tr = data()[0]
    o = int(np.random.default_rng(seed).integers(0, len(tr) - T - 1))
    return onehot(tr[o:o + T])


def _seg(split, n, rng):
    o = int(rng.integers(0, len(split) - n - WASH - 2))
    s = split[o:o + WASH + n + 1]
    return onehot(s[:-1]), s[1:]


def softmax_ce(z, y):
    z = z - z.max(1, keepdims=True)
    lp = z - np.log(np.exp(z).sum(1, keepdims=True))
    return float(-lp[np.arange(len(y)), y].mean() / np.log(2))


def evaluate_charlm(states_fn, seed=CHARLM_SEED, test=True):
    """states_fn(U (T, V)) -> X (T, N) from x = 0. Returns dict(acc_val, bpc_val, [acc_test,
    bpc_test], alpha, temp, readout_flops, T = forward steps run)."""
    tr, va, te, V, _ = data()
    rng = np.random.default_rng(seed)
    fl = Flops()
    Uf, Yf = _seg(tr, N_FIT, rng)
    Uv, Yv = _seg(va, N_VAL, rng)
    Xf = np.asarray(states_fn(Uf), np.float64)[WASH:]
    Xv = np.asarray(states_fn(Uv), np.float64)[WASH:]
    Yf, Yv = Yf[WASH:], Yv[WASH:]
    nT = len(Uf) + len(Uv)
    e, proj, coef, lam0 = _basis(Xf, fl)
    Tg = _onehot(Yf, V)
    ym = Tg.mean(0)
    C = coef(Tg - ym)
    Z = proj(Xv)
    best = (-1.0, 0, None)
    for i, al in enumerate(ALPHAS):
        P = Z @ (C / (e + al * lam0)[:, None]) + ym
        fl.add(2 * len(Z) * len(e) * V + len(Z) * V)
        acc = float((P.argmax(1) == Yv).mean())
        if acc > best[0]:
            best = (acc, i, P)
    bpc, temp = min((softmax_ce(best[2] * tt, Yv), tt) for tt in TEMPS)
    fl.add(len(TEMPS) * len(Yv) * V * 6)
    out = dict(acc_val=best[0], bpc_val=bpc, alpha=float(ALPHAS[best[1]]), temp=temp)
    if test:
        Ut, Yt = _seg(te, N_TEST, rng)
        Xt = np.asarray(states_fn(Ut), np.float64)[WASH:]
        nT += len(Ut)
        P = proj(Xt) @ (C / (e + ALPHAS[best[1]] * lam0)[:, None]) + ym
        fl.add(2 * len(Xt) * len(e) * V + len(Xt) * V + len(Xt) * V * 6)
        out.update(acc_test=float((P.argmax(1) == Yt[WASH:]).mean()),
                   bpc_test=softmax_ce(P * temp, Yt[WASH:]))
    out.update(readout_flops=fl.n, T=nT)
    return out
