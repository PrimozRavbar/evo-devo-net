import numpy as np
from evo_devo_net.answer import game as A


def life(**k):
    r = np.random.default_rng(0)
    X, y = r.normal(size=(40, 20, 6)).astype(np.float32), r.integers(0, 3, 40)
    return X, y, A.develop(k.pop("th", A.hand()), X, y, r.integers(0, 40, 400), 3, 5, **{"n0": 64, **k})


def test_repeatable_and_consistent():
    a, b = life()[2], life()[2]
    assert all(np.array_equal(p, q) for p, q in zip(a[0], b[0]))
    src, tgt, w, _, vote, bb = a[0][:6]
    assert len(set(zip(src.tolist(), tgt.tolist()))) == len(w)
    assert len(w) and src.max() < 6 + len(bb) and tgt.max() < len(bb) and tgt.min() >= 0 and vote.max() < 3


def test_policy_that_does_nothing_changes_nothing():
    th = np.zeros(A.DIM); th[A.P:] = A.G0; th[A.P] = -60          # noqa: E702  HNs are never called
    st = life(th=th)[2][0]
    assert len(st[2]) == 0 and len(st[5]) == 64 and (st[4] == -1).all()


def test_learn_bound():
    _, _, (st, c, h) = life(max_learn=0.5)
    assert c[2] > 0 and c[1] / c[0] < 0.75


def test_frozen_matches_forward():
    X, y, (st, c, h) = life()
    src, tgt, w, _, vote, b, la, _, _, va, mm = st
    a, D, N = 1 / (1 + np.exp(-la)), 6, len(b)
    g = np.r_[np.zeros(8), 0.3, 0.6, 0.8, np.zeros(20)]
    out = A.frozen(X, np.arange(10), st, 3, 1, g)
    W = np.zeros((N, D + N)); np.add.at(W, (tgt, src), w)          # noqa: E702
    for q in range(10):
        x, m = np.zeros(N), 0
        for u in X[q]:
            x = x + a * (np.tanh(W @ ((np.r_[u, x] - 0.6 * mm) * (va + 1e-3) ** -0.4) + b) - x)
            m = m + x / len(X[q])
        x = 0.7 * x + 0.3 * m
        v = [x[vote == k].mean() if (vote == k).any() else -9 for k in range(3)]
        assert out[q] == int(np.argmax(v))


def test_old_genome_is_padded():
    for old, ng in ((381, 8), (382, 9), (395, 11), (413, 11), (417, 15), (418, 16)):
        th = np.random.default_rng(1).normal(size=old)
        W, g = A.unpack(A.pad(th))
        assert np.array_equal(A.pad(th)[A.P:A.P + ng], th[-ng:]) and (W[0][:, 15] == 0).all()
        no = 14 if old < 390 else 15
        assert np.array_equal(W[0][:, :no].ravel(), th[:4 * no])


def test_selfish_synapses_stay_under_the_cap():
    th = A.hand()
    th[A.P + 16] = np.log(1.5)
    src, tgt, w = life(th=th)[2][0][:3]
    assert len(w) and np.bincount(tgt, np.abs(w)).max() <= 1.5 + 1e-6
    src, tgt, w = life()[2][0][:3]
    assert np.bincount(tgt, np.abs(w)).max() > 1.5
