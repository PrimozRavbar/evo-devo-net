"""Standard tasks as streams (steps, channels) with C answers: load(name) -> dict X, y (training clips), Xv, yv (validation, out of the training set), Xt, yt (official test set
where there is one), C. Channels are z-scored with the training clips. Nothing here depends on a net. Downloads and raw files: data/std (see scripts/std_data.sh)."""
import gzip
import os

import numpy as np

R = "data/std"
IMAGES, TABLES = ("mnist", "fashion", "digits"), ("iris", "wine", "cancer")
SERIES = dict(arrow="ArrowHead", gunpoint="GunPoint", power="ItalyPowerDemand", motions="BasicMotions", vowels="JapaneseVowels_eq", leaf="OSULeaf",
              appliance="ACSF1", wiimote="PickupGestureWiimoteZ_eq")
SPEECH = ("gsc", "shd")
LOGIC = ("xor", "parity3", "match", "recall", "order", "tmaze", "most", "ends")
HELD = ("std_fashion", "std_vowels", "std_wine", "std_order", "std_parity3", "std_shd", "env_taxi", "env_doorkey6",
        "std_most", "std_ends", "env_catch", "env_repeat")      # never seen by any ES; the last four are new with version 7: nothing was chosen from them; env_catch also tests the agent trainer
NAMES = IMAGES + TABLES + tuple(SERIES) + SPEECH + LOGIC


def ts(path):
    X, y = [], []
    on = False
    for q in open(path):
        q = q.strip()
        if on and q:
            *d, c = q.split(":")
            X.append(np.array([[float(v) if v not in ("?", "NaN") else 0.0 for v in s.split(",")] for s in d]).T)
            y.append(c)
        on = on or q.lower() == "@data"
    return np.array(X, np.float32), np.array(y)


def frames(X, T=25):
    """Long one-channel series: cut into ~T frames of consecutive samples; many-channel series: averaged in time to at most ~T steps."""
    n, L, D = X.shape
    k = max(1, int(np.ceil(L / T)))
    m = L // k
    X = X[:, L - m * k:].reshape(n, m, k, D)
    return X.reshape(n, m, k * D) if D == 1 else X.mean(2)


def logic(name, n, r):
    """Classic memory and logic tasks. Channels: one per symbol + a 'go' cue in the last step; background noise 0.1."""
    T, y = 16, None
    X = 0.1 * r.normal(size=(n, T, 6)).astype(np.float32)
    i = np.arange(n)
    if name in ("xor", "parity3"):                           # answer: parity of 2 (3) bits shown one after the other
        k = 2 if name == "xor" else 3
        b = r.integers(0, 2, (n, k))
        for q in range(k):
            X[i, 1 + 4 * q, b[:, q]] += 1
            X[i, 2 + 4 * q, b[:, q]] += 1
        y = b.sum(1) % 2
    elif name == "match":                                    # delayed match to sample, 4 symbols, half of the trials match
        a, s = r.integers(0, 4, n), r.integers(0, 2, n)
        b = np.where(s == 1, a, (a + r.integers(1, 4, n)) % 4)
        X[i, 1, a] += 1; X[i, 2, a] += 1; X[i, 12, b] += 1; X[i, 13, b] += 1     # noqa: E702
        y = s
    elif name == "recall":                                   # which of 4 symbols came first, three others follow
        s = r.integers(0, 4, (n, 4))
        for q in range(4):
            X[i, 1 + 3 * q, s[:, q]] += 1; X[i, 2 + 3 * q, s[:, q]] += 1         # noqa: E702
        y = s[:, 0]
    elif name == "order":                                    # temporal order: A before B or B before A, at random times
        t = np.sort(np.argsort(r.random((n, 13)), 1)[:, :2], 1) + 1
        y = r.integers(0, 2, n)
        X[i, t[:, 0], y] += 1; X[i, t[:, 1], 1 - y] += 1                         # noqa: E702
    elif name == "most":                                     # which of 3 symbols was shown most often
        y = r.integers(0, 3, n)
        s = r.integers(0, 3, (n, 9))
        for q in range(4):
            s[:, q] = y
        c = np.stack([(s == k).sum(1) for k in range(3)], 1)
        y = c.argmax(1)
        s = np.take_along_axis(s, np.argsort(r.random((n, 9)), 1), 1)
        for q in range(9):
            X[i, 2 + q, s[:, q]] += 1
    elif name == "ends":                                     # are the first and the last of 5 symbols the same
        y, s = r.integers(0, 2, n), r.integers(0, 4, (n, 5))
        s[:, 4] = np.where(y == 1, s[:, 0], (s[:, 0] + r.integers(1, 4, n)) % 4)
        for q in range(5):
            X[i, 1 + 2 * q, s[:, q]] += 1
    elif name == "tmaze":                                    # a cue in the first step, a long empty corridor, then the turn
        y = r.integers(0, 2, n)
        X[i, 0, y] += 1
    X[:, -1, 5] += 1
    return X, y.astype(np.int64)


def load(name, seed=0):
    r = np.random.default_rng([seed, 41])
    Xt = None
    if name == "mnist":
        d = np.load(f"{R}/mnist.npz")
        X, y, Xt, yt = d["x_train"] / 255.0, d["y_train"], d["x_test"] / 255.0, d["y_test"]
    elif name == "fashion":
        g = lambda f, o: np.frombuffer(gzip.open(f"{R}/fashion_{f}.gz").read(), np.uint8, offset=o)  # noqa: E731
        X, y = g("train-images-idx3-ubyte", 16).reshape(-1, 28, 28) / 255.0, g("train-labels-idx1-ubyte", 8)
        Xt, yt = g("t10k-images-idx3-ubyte", 16).reshape(-1, 28, 28) / 255.0, g("t10k-labels-idx1-ubyte", 8)
    elif name == "digits":
        d = np.loadtxt(gzip.open(f"{R}/raw/digits.csv.gz"), delimiter=",")
        X, y = d[:, :64].reshape(-1, 8, 8), d[:, 64]
    elif name in TABLES:                                     # one row of numbers, shown for 10 steps
        d = np.loadtxt(f"{R}/raw/" + dict(iris="iris.csv", wine="wine_data.csv", cancer="breast_cancer.csv")[name], delimiter=",", skiprows=1)
        X, y = np.repeat(d[:, None, :-1], 10, 1), d[:, -1]
    elif name in SERIES:
        (X, y), (Xt, yt) = ts(f"{R}/raw/{SERIES[name]}_TRAIN.ts"), ts(f"{R}/raw/{SERIES[name]}_TEST.ts")
        X, Xt = frames(X), frames(Xt)
    elif name == "shd":
        d = [np.load(f"data/shd/shd_T100_{k}.npy", mmap_mode="r") for k in ("train_X", "train_y", "test_X", "test_y")]
        X, y, Xt, yt = [frames(np.asarray(q, np.float32)) if q.ndim == 3 else np.asarray(q) for q in d]
    elif name == "gsc":
        from . import gsc as M
        A, ya, _, B, yb = M.data5()
        from .gsc_groups import ALL_WORDS, GROUPS, HELD_OUT                # the words of the held-out group are not in this task
        no = [ALL_WORDS.index(w) for g in HELD_OUT for w in GROUPS[g]]
        i, j = r.permutation(np.flatnonzero(~np.isin(ya, no)))[:30000], r.permutation(np.flatnonzero(~np.isin(yb, no)))[:3000]
        X, y, Xt, yt = frames(np.asarray(M.seqs(A[np.sort(i)]), np.float32)), ya[np.sort(i)], frames(np.asarray(M.seqs(B[np.sort(j)]), np.float32)), yb[np.sort(j)]
    elif name in LOGIC:
        X, y = logic(name, 20000, r)
        Xt, yt = logic(name, 2000, r)
    if Xt is None:                                           # no official split: 25% test
        i = r.permutation(len(y))
        q = len(y) // 4
        X, y, Xt, yt = X[i[q:]], y[i[q:]], X[i[:q]], y[i[:q]]
    c = {v: k for k, v in enumerate(sorted(set(np.asarray(y).tolist())))}
    y, yt = np.array([c[v] for v in np.asarray(y).tolist()]), np.array([c[v] for v in np.asarray(yt).tolist()])
    i, q = r.permutation(len(y)), min(2000, max(len(y) // 5, 10))
    if name == "gsc":
        y = np.asarray(y)
    Xv, yv, X, y = X[i[:q]], y[i[:q]], X[i[q:]], y[i[q:]]
    if len(yt) > 3000:
        j = r.permutation(len(yt))[:3000]
        Xt, yt = Xt[j], yt[j]
    m, s = X.mean((0, 1)), X.std((0, 1)) + 1e-3 * (1 + X.std())
    z = lambda x: np.clip((x - m) / s, -10, 10).astype(np.float32)  # noqa: E731
    return dict(X=z(X), y=y.astype(np.int64), Xv=z(Xv), yv=yv.astype(np.int64), Xt=z(Xt), yt=yt.astype(np.int64), C=len(c))


if __name__ == "__main__":
    os.makedirs(R, exist_ok=True)
    for t in NAMES:
        d = load(t)
        print(f"{t}: train {d['X'].shape} val {len(d['yv'])} test {len(d['yt'])} answers {d['C']} most frequent answer in test {np.bincount(d['yt']).max() / len(d['yt']):.3f}", flush=True)
