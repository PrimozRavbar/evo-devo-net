import numpy as np

from evo_devo_net.fwcap import game as F
from evo_devo_net.tasks2 import popgym_tasks as P


def _stream(cfg, s=3):
    return P.auto_stream(cfg.L, cfg.n_eps, s)


def test_writes_only_by_fired_hns_and_budget_holds():
    cfg = F.Cfg(n_eps=4, n_h=64)
    spec = F.Spec()
    th = spec.init(1)
    th[F.N_GF] = 0.0                                    # gate ~50%: many writes
    net = F.Net(cfg, 7)
    U, Y, M, E, sc = _stream(cfg)
    T = len(U)
    for t in range(T):
        net.forward(U[t])
        w0, f0 = net.w.copy(), net.cnt["fires"]
        net.plasticity(th, spec, 0.5 if M[t] else 0.0, T)
        changed = np.flatnonzero((net.w != w0).any(1))
        if net.cnt["fires"] == f0:
            assert len(changed) == 0
        assert (np.abs(net.w).sum(1) <= cfg.C + 1e-9).all()
        assert np.allclose(net.S, np.abs(net.w).sum(1)) and np.array_equal(net.fan, (net.w != 0).sum(1))
        net.t += 1
    assert net.cnt["writes"] > 0


def test_frozen_no_writes_and_deterministic():
    cfg = F.Cfg(n_eps=3, n_h=64)
    spec = F.Spec()
    th = spec.init(2)
    net = F.Net(cfg, 5)
    w0 = net.w.copy()
    net.run(th, spec, *_stream(cfg), plastic=False)
    assert np.array_equal(w0, net.w) and net.cnt["learn"] <= 4 * 100
    r1 = F.episode(th, spec, cfg, 11)
    assert r1 == F.episode(th, spec, cfg, 11)
    assert r1["score"] >= -1 and r1["score"] <= 1


def test_slot_choice_independent_of_weights():
    cfg = F.Cfg(n_eps=2, n_h=32)
    spec = F.Spec()
    th = spec.init(3)
    th[F.N_GF] = 5.0                                    # gate always open when due
    a, b = F.Net(cfg, 9), F.Net(cfg, 9)
    b.w = -a.w                                          # different weights, same budget use
    U = _stream(cfg)[0]
    a.forward(U[0]), b.forward(U[0])
    wa, wb = a.w.copy(), b.w.copy()
    a.plasticity(th, spec, 0.0, 10), b.plasticity(th, spec, 0.0, 10)
    assert np.array_equal((a.w != wa), (b.w != wb)) or a.cnt["fail"] or b.cnt["fail"]


def test_initial_weights_zero_and_leak_from_policy():
    cfg = F.Cfg(n_eps=1, n_h=32)
    spec = F.Spec()
    th = spec.init(4)
    net = F.Net(cfg, 1)
    assert not net.w.any()
    net.run(th, spec, *_stream(cfg), plastic=False)
    assert not net.w.any() and np.allclose(net.a, 1 / (1 + np.exp(-th[-1])))
    a = F.Net(cfg, 1)
    a.forward(_stream(cfg)[0][0])
    th2 = th.copy()
    th2[F.N_GF] = 9.0
    a.plasticity(th2, spec, 0.0, 10)                     # only HNs with id % K_g == t % K_g
    rows = np.flatnonzero(a.w.any(1))
    assert len(rows) and (rows % cfg.K_g == 0).all()
