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
    assert c[2] > 0 and c[1] / c[0] < 0.55


def test_frozen_matches_forward():
    X, y, (st, c, h) = life()
    src, tgt, w, _, vote, b, la, _, typ, _, va, mm = st
    a, D, N = 1 / (1 + np.exp(-la)), 6, len(b)
    g = np.r_[np.zeros(8), 0.3, 0.6, 0.8, np.zeros(30), 1, 0, 0, 0, 1, np.zeros(12)]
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
        assert np.array_equal(A.pad(th)[A.P:A.P + ng], th[-ng:]) and (W[0][:, 15:] == 0).all() and W[4].shape == (15,) and (W[7] == 0).all()
        no = 14 if old < 390 else 15
        assert np.array_equal(W[0][:, :no].ravel(), th[:4 * no])


def test_selfish_synapses_stay_under_the_cap():
    th = A.hand()
    th[A.P + 16] = np.log(1.5)
    src, tgt, w = life(th=th)[2][0][:3]
    assert len(w) and np.bincount(tgt, np.abs(w)).max() <= 1.5 + 1e-6
    src, tgt, w = life()[2][0][:3]
    assert np.bincount(tgt, np.abs(w)).max() > 1.5


def test_talk_routes():
    """Two HNs, 0 -> 1 with weight 2: forward reaches 1, backward reaches 0, times the weight; a route that is off costs nothing."""
    MA = np.zeros((2, 8)); MA[0, 1] = 1                         # noqa: E702  kind a says tanh(own state)
    oo = np.array([[0, .5, 0, 0, 0, 0], [0, -.3, 0, 0, 0, 0.]])
    ops = {}
    for r, want in ((0, [0, 2 * np.tanh(.5)]), (1, [2 * np.tanh(-.3), 0])):
        route, got = np.zeros(8), np.zeros((2, 2))
        route[r] = 1
        ops[r] = A.talk(np.zeros((2, 2)), got, oo, MA, route, 1.0, 1, np.array([3]), np.array([1]), np.array([2.0]), 1, 2, 3, np.array([0., 1]), np.array([0., 0, 0, 1, 0]))
        assert np.allclose(got[:, 0], want) and (got[:, 1] == 0).all()
    assert A.talk(np.zeros((2, 2)), got, oo, MA, np.zeros(8), 1.0, 1, np.array([3]), np.array([1]), np.array([2.0]), 1, 2, 3, np.array([0., 1]), np.array([0., 0, 0, 1, 0])) < ops[0]


def test_messages_change_the_net_only_when_a_route_is_on():
    th = np.random.default_rng(3).normal(size=A.DIM) * 0.3
    th[A.P:] = A.G0
    a, th2 = life(th=th)[2], th.copy()
    th2[A.P + 32] = 1.0
    b = life(th=th2)[2]
    assert b[1][1] != a[1][1] and not (len(a[0][2]) == len(b[0][2]) and np.array_equal(a[0][2], b[0][2]))


def test_trained_net_starts_as_the_frozen_net():
    """The net handed to training answers like the game's frozen net, with all curves, adaptation and vote_pow in play."""
    import torch
    from evo_devo_net.answer import train as TR
    th = A.hand()
    th[A.P + 41:A.P + 46] = 0.5, 0.2, 0.1, 0.3, 0.4
    th[A.P + 53:A.P + 55] = 0, -1                              # half of the HNs spike
    th[A.P + 9:A.P + 11] = 1, 0.5                              # noqa: E702
    X, y, (st, _, _) = life(th=th)
    assert 0 < st[8].sum() < len(st[8])
    g = A.unpack(th)[1]
    a = A.frozen(X, np.arange(40), st, 3, 1, g)
    b = TR.Net(st, g, 3)(torch.as_tensor(X)).argmax(1).numpy()
    assert (a == b).mean() >= 0.95                              # float32 against float64: a near tie may flip


def test_agents_stay_under_the_bound_and_do_learn():
    th = np.random.default_rng(3).normal(size=A.DIM) * 0.3
    th[A.P:] = A.G0
    for t in A.V.ENVS:
        st, c, h, _ = A.agent(th, t, 3000, 1)
        assert c[1] / c[0] < 1.05 and c[2] < 2990, (t, c[1] / c[0], c[2])


def test_agent_training_learns_and_keeps_the_budget():
    """Catch: a GRU trained by the shared trainer gets clearly better than random (-0.6) at the larger cost; no budget is overspent."""
    import torch
    from evo_devo_net.answer import train as TR
    torch.manual_seed(0)
    per = TR.gru_ops(50, 16, 3, 1)
    out, n, _ = TR.agent_curve(TR.GRU(50, 3, 16), "catch", 1e-2, 0, A.V.life_numbers(0), 1.0, per, [0.5, 1e8, 1e9], 0.1, 1)
    assert out[0] is None and out[2] > 0.3 and n * 61 * 16 * per <= 1e9


def test_agents_learn_at_any_number_of_ticks():
    th = A.start([1, 1])
    for ticks in (1, 2, 4):
        th[A.P + 28] = np.log(ticks)
        c = A.agent(th, "empty8", 3000, 1)[1]
        assert c[1] / c[0] < 1.05 and c[2] < 2980, (ticks, c[2])


def test_near_messages_are_the_mean_of_the_neighbours():
    r = np.random.default_rng(0)
    MA, route, got = np.zeros((2, 8)), np.zeros(8), np.zeros((9, 2))
    MA[0, 1], route[2] = 1, 1
    oo = r.normal(size=(9, 6))
    A.talk(np.zeros((9, 2)), got, oo, MA, route, 1.0, 1, np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0), 0, 9, 3, np.zeros(9), np.zeros(12), 2)
    v = np.tanh(oo[:, 1])
    assert np.allclose(got[:, 0], [np.mean([v[(i + q) % 9] for q in (-2, -1, 1, 2)]) for i in range(9)])
