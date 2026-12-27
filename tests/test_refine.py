"""--fit-refine (tasks2/charlm_refine.py, train_devnet): refinement leaves theta and the developed net
unchanged; fitness reads the val split only (test split untouched); seeds depend on the episode seed
only (same for both members of an antithetic pair); cost counters positive."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
from evo_devo_net.devnet import game as G  # noqa: E402
from evo_devo_net.tasks2 import charlm as CL  # noqa: E402
from evo_devo_net.tasks2 import charlm_refine as CR  # noqa: E402
import train_devnet as TD  # noqa: E402

S = 3


def _cfg(mi=0):
    return G.Cfg(H=8, W=8, in_cols=8, K=50, T_d=200, WIN=10, in_vec=1, syn_head=1, gate=1, gate_syn=1,
                 in_gate=1, hidden=8, in_layout="group", in_C=5, task="charlm", mi=mi)


def _rcfg(mix=0.0):
    return dict(S=S, mix=mix, seq=20, batch=4, lr=2e-3, sizes={0})


def _theta(spec):
    return np.random.default_rng(0).standard_normal(spec.P) * 0.1


class _Boom:
    def __getitem__(self, k):
        raise AssertionError("test split read during fitness")

    def __len__(self):
        raise AssertionError("test split read during fitness")


@pytest.mark.parametrize("mi", [0, 1])
def test_refine_keeps_theta_and_net(mi):
    cfg = _cfg(mi)
    spec = G.spec_for(cfg)
    th = _theta(spec)
    th0 = th.copy()
    TD._init([cfg], _rcfg())
    r = TD._work((th, 5, False, 0))
    assert np.array_equal(th, th0)
    assert r["score"] == r["refine_val"] and 0 <= r["refine_val"] <= 1
    assert np.isnan(r["ridge_val"]) and r["readout"] == 0          # mix 0: ridge skipped
    net = G.Net(cfg, 5)
    net.develop(th, spec, CL.dev_stream(cfg.T_d, 1))
    snap = {k: np.array(getattr(net, k), copy=True) for k in ("w", "wu", "b", "a", "src", "alive")}
    CR.refine_charlm(net, S, 5, seq=20, batch=4)
    for k, v in snap.items():
        assert np.array_equal(getattr(net, k), v), k


def test_fitness_val_only_and_costs(monkeypatch):
    cfg = _cfg()
    spec = G.spec_for(cfg)
    CL.data()
    monkeypatch.setitem(CL._D, "te", _Boom())
    TD._init([cfg], _rcfg(mix=0.5))
    r = TD._work((_theta(spec), 7, False, 0))
    assert abs(r["score"] - (0.5 * r["refine_val"] + 0.5 * r["ridge_val"])) < 1e-12
    assert "refine_acc_test" not in r
    assert r["refine_fl"] > 0 and r["refine_eval_fl"] > 0 and r["fwd_dev"] > 0 and r["learn"] > 0
    F = r["refine_F"]
    assert r["refine_fl"] == S * (3 * F * 4 * 20 + 10 * r["refine_nparam"])


def test_same_seeds_within_pair(monkeypatch):
    cfg = _cfg()
    spec = G.spec_for(cfg)
    seen = []
    real = CR.refine_charlm

    def rec(net, S_, ep_seed, *a, **k):
        seen.append(CR.refine_seeds(ep_seed))
        return real(net, S_, ep_seed, *a, **k)
    monkeypatch.setattr(CR, "refine_charlm", rec)
    TD._init([cfg], _rcfg())
    th, e = _theta(spec), np.random.default_rng(1).standard_normal(spec.P)
    s = 11
    TD._work((th + 0.05 * e, s, False, 0))
    TD._work((th - 0.05 * e, s, False, 0))
    assert seen[0] == seen[1]
    assert CR.refine_seeds(12) != CR.refine_seeds(11)
    # identical net + seed -> identical refinement (same data, same readout init)
    net = G.Net(cfg, 3)
    net.develop(th, spec, CL.dev_stream(cfg.T_d, 2))
    a1, a2 = real(net, 2, s, seq=10, batch=2), real(net, 2, s, seq=10, batch=2)
    assert a1["refine_val"] == a2["refine_val"] and a1["refine_bpc_val"] == a2["refine_bpc_val"]


def test_refine_cfg_sizes():
    class A:
        fit_refine, fit_refine_mix, refine_seq, refine_batch, refine_lr = 5, 0.0, 100, 32, 2e-3
        refine_sizes = "16"
    cfgs = TD.size_cfgs(G.Cfg(H=16, W=16, in_cols=16, task="charlm"), "16,32")
    assert TD.refine_cfg(A, cfgs)["sizes"] == {0}
    A.refine_sizes = "64"
    with pytest.raises(ValueError):
        TD.refine_cfg(A, cfgs)
