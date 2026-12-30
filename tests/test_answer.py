import numpy as np
from evo_devo_net.answer import game as A


def life(**k):
    r = np.random.default_rng(0)
    X, y = r.normal(size=(40, 20, 6)).astype(np.float32), r.integers(0, 3, 40)
    return X, y, A.develop(k.pop("th", A.hand()), X, y, r.integers(0, 40, 400), 3, 5, **k)


def test_repeatable_and_consistent():
    a, b = life()[2], life()[2]
    assert all(np.array_equal(p, q) for p, q in zip(a[0], b[0]))
    src, tgt, w, _, vote, bb, _, _ = a[0]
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
    src, tgt, w, _, vote, b, la, _ = st
    a, D, N = 1 / (1 + np.exp(-la)), 6, len(b)
    out = A.frozen(X, np.arange(10), st, 3, 1, 0.3)
    W = np.zeros((N, D + N)); np.add.at(W, (tgt, src), w)          # noqa: E702
    for q in range(10):
        x, m = np.zeros(N), 0
        for u in X[q]:
            x = x + a * (np.tanh(W @ np.r_[u, x] + b) - x)
            m = m + x / len(X[q])
        x = 0.7 * x + 0.3 * m
        v = [x[vote == k].mean() if (vote == k).any() else -9 for k in range(3)]
        assert out[q] == int(np.argmax(v))
