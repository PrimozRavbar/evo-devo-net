"""Spiking Heidelberg Digits (SHD) as a regime-A readout task (--task shd).

Data: data/shd/shd_{train,test}.h5(.gz) (Cramer et al. 2020; md5 in data/shd/md5sums.txt). 700 input
channels, 20 classes (digits 0-9 English + German). Binning: T_BINS = 100 bins of DT = 10 ms over
the first 1.0 s; spikes at t >= 1.0 s (0.02 %) go to the last bin. Frame value = spike count of the
channel in the bin (uint8). Input: (B, T_BINS, 700) float counts.
Splits (speaker-independent, like the given test file): fit pool = train samples of speakers not in
VAL_SPEAKERS (6987), val pool = train samples of VAL_SPEAKERS (1169), test = shd_test (2264).
Readout (same for every arm): features = [final state, mean state over the T_BINS steps] (2n),
centered one-vs-all ridge on 20 classes, alpha (ALPHAS) chosen by val accuracy.
Fitness (test=False): N_FIT fit / N_VAL val samples drawn from the data seed; score = val accuracy.
TEST: ridge fit on the whole fit pool, alpha by val on the whole val pool, accuracy on all of test.
All ridge flops are counted (readout_flops); the caller adds the mean accumulation (n per sample-step).
A binned uint8 cache (data/shd/shd_T100_{split}_{X,y,spk}.npy) is built on first use and memory-mapped."""
import gzip
import os
import shutil

import numpy as np

from .dyck import _onehot
from .reservoir import Flops, _basis

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
DIR = os.path.join(ROOT, "data", "shd")
T_BINS, DT, DIN, NCLS = 100, 0.01, 700, 20
VAL_SPEAKERS = (3, 6)
SHD_SEED = 5151
N_FIT, N_VAL = 1000, 500
N_TEST = None                         # None = all 2264 (tests may shrink it)
ALPHAS = 10.0 ** np.arange(-6, 4)
_D = {}


def _h5(split):
    p = os.path.join(DIR, f"shd_{split}.h5")
    if not os.path.exists(p):
        with gzip.open(p + ".gz", "rb") as fi, open(p + ".tmp", "wb") as fo:
            shutil.copyfileobj(fi, fo)
        os.replace(p + ".tmp", p)
    return p


def bin_spikes(times, units, T=T_BINS, dt=DT):
    """One sample: spike times (s), units -> (T, 700) uint8 counts (late spikes in the last bin)."""
    b = np.minimum((np.asarray(times) / dt).astype(np.int64), T - 1)
    out = np.zeros((T, DIN), np.int64)
    np.add.at(out, (b, np.asarray(units, np.int64)), 1)
    return np.minimum(out, 255).astype(np.uint8)


def _cache(split):
    base = os.path.join(DIR, f"shd_T{T_BINS}_{split}_")
    if not os.path.exists(base + "spk.npy"):
        import h5py
        with h5py.File(_h5(split), "r") as f:
            tt, uu = f["spikes"]["times"][:], f["spikes"]["units"][:]
            y = f["labels"][:].astype(np.int64)
            spk = f["extra"]["speaker"][:].astype(np.int64)
        X = np.stack([bin_spikes(t, u) for t, u in zip(tt, uu)])
        np.save(base + "X.npy", X)
        np.save(base + "y.npy", y)
        np.save(base + "spk.npy", spk)       # written last: marks a complete cache
    return (np.load(base + "X.npy", mmap_mode="r"), np.load(base + "y.npy"), np.load(base + "spk.npy"))


def data():
    """(Xtr (8156, T, 700) uint8 mmap, ytr, spk_tr, Xte (2264, T, 700), yte)."""
    if "d" not in _D:
        Xtr, ytr, spk = _cache("train")
        Xte, yte, _ = _cache("test")
        _D["d"] = (Xtr, ytr, spk, Xte, yte)
    return _D["d"]


def pools():
    """(fit-pool indices, val-pool indices) into the train file (speaker-held-out val)."""
    spk = data()[2]
    v = np.isin(spk, VAL_SPEAKERS)
    return np.flatnonzero(~v), np.flatnonzero(v)


def seqs(X):
    """(B, T, 700) uint8 -> float64 counts."""
    return np.asarray(X, np.float64)


def dev_stream(T, seed):
    """Development input (T, 700): binned frames of fit-pool samples (seeded) concatenated, no reset."""
    Xtr = data()[0]
    fp = pools()[0]
    n = T // T_BINS + 1
    ii = np.sort(np.random.default_rng(seed).choice(fp, n, replace=False))
    return seqs(Xtr[ii]).reshape(-1, DIN)[:T]


def evaluate_shd(query_fn, seed=SHD_SEED, test=True, n_fit=None, n_val=None, chunk=500):
    """query_fn(U (B, T, 700)) -> F (B, 2n) = [final state, mean state] from x = 0. Returns dict(
    acc_val, [acc_test], alpha, readout_flops (ridge; caller adds the mean accumulation),
    T = sample-steps run)."""
    import sys
    return evaluate_ds(sys.modules[__name__], query_fn, seed, test, n_fit, n_val, chunk)


def evaluate_ds(ds, query_fn, seed, test=True, n_fit=None, n_val=None, chunk=500):
    """evaluate_shd on any module ds with data5()/data(), pools(), seqs(), N_FIT, N_VAL, NCLS, T_BINS,
    N_TEST and optional N_FIT_TEST (TEST ridge fit subset of the fit pool, fixed seed)."""
    Xtr, ytr, _, Xte, yte = ds.data5() if hasattr(ds, "data5") else ds.data()
    fp, vp = ds.pools()
    NCLS, T_BINS, N_TEST, seqs = ds.NCLS, ds.T_BINS, ds.N_TEST, ds.seqs
    rng = np.random.default_rng(seed)
    if test:
        fi, vi = fp, vp
        n_fit = n_fit or getattr(ds, "N_FIT_TEST", None)
        if n_fit and n_fit < len(fp):
            fi = np.sort(rng.choice(fp, n_fit, replace=False))
        if n_val:
            vi = np.sort(rng.choice(vp, n_val, replace=False))
    else:
        fi = np.sort(rng.choice(fp, n_fit or ds.N_FIT, replace=False))
        vi = np.sort(rng.choice(vp, n_val or ds.N_VAL, replace=False))

    def feats(X, idx):
        return np.vstack([np.asarray(query_fn(seqs(X[idx[i:i + chunk]])), np.float64)
                          for i in range(0, len(idx), chunk)])
    fl = Flops()
    Ff, Fv = feats(Xtr, fi), feats(Xtr, vi)
    nT = (len(fi) + len(vi)) * T_BINS
    e, proj, coef, lam0 = _basis(Ff, fl)
    Tg = _onehot(ytr[fi], NCLS)
    ym = Tg.mean(0)
    C = coef(Tg - ym)
    Z = proj(Fv)
    best = (-1.0, 0)
    for i, al in enumerate(ALPHAS):
        P = Z @ (C / (e + al * lam0)[:, None]) + ym
        fl.add(2 * len(Z) * len(e) * NCLS + len(Z) * NCLS)
        acc = float((P.argmax(1) == ytr[vi]).mean())
        if acc > best[0]:
            best = (acc, i)
    out = dict(acc_val=best[0], alpha=float(ALPHAS[best[1]]))
    if test:
        ti = np.arange(len(yte) if N_TEST is None else N_TEST)
        Ft = feats(Xte, ti)
        nT += len(ti) * T_BINS
        P = proj(Ft) @ (C / (e + ALPHAS[best[1]] * lam0)[:, None]) + ym
        fl.add(2 * len(Ft) * len(e) * NCLS + len(Ft) * NCLS)
        out["acc_test"] = float((P.argmax(1) == yte[ti]).mean())
    out.update(readout_flops=fl.n, T=nT)
    return out
