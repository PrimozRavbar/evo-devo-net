"""Spiking HNs (neuron = "spike", spike.py): kernels agree, parameters change only by TUNE, event-driven scatter."""
import numpy as np
import pytest
import torch

from evo_devo_net.scale import ScaleEnvConfig
from evo_devo_net.scale import spike as sp
from evo_devo_net.scale.env import OP_NOOP, OP_TUNE


def _env(**kw):
    from evo_devo_net.scale.cheetah import CheetahEnv
    cfg = ScaleEnvConfig(n_agents=64, n_sensors=17, world="cheetah", grad_features=False, learn_steps=0, growth_steps=4,
                         seg_steps=6, persist_episodes=2, init_out=8, init_w=0.5, no_direct=True, local_post="noise",
                         neuron="spike", **kw)
    env = CheetahEnv(cfg, 2, torch.device("cpu"))
    env.reset(layout_seed=0)
    return env


@pytest.mark.skipif(not sp.HAVE_NUMBA, reason="numba not installed")
def test_numba_matches_torch():
    env = _env()
    sn = env._spk
    assert sn.numba
    g = torch.Generator().manual_seed(1)
    obs = torch.rand(2, env.S, generator=g) * 2 - 1
    sn.tr[::7, sp.T_REFC] = 1.0                                            # some refractory HNs
    sn.tr[:, sp.T_V] = torch.randn(sn.tr.shape[0], generator=g)
    sn.tr[:, sp.T_LQ] = torch.randn(sn.tr.shape[0], generator=g)
    sn.kind_t[40] = sp.KIND_DEAD
    snap = (sn.tr.clone(), sn.cur_t.clone(), sn.x_t.clone())
    runs = []
    for use_nb in (True, False):
        sn.tr.copy_(snap[0]); sn.cur_t.copy_(snap[1]); sn.x_t.copy_(snap[2])
        gu, gd = torch.Generator().manual_seed(2), torch.Generator().manual_seed(3)
        n_add, has_prev, dop = 0, False, torch.zeros(2)
        for _ in range(3):
            u = torch.rand(env.B * env.N, generator=gu)
            if use_nb:
                k = sn._nb
                n_add += sp._nb_step(obs.reshape(-1).numpy(), np.float32(sn.gain), env.S, env.N, k["kind"], k["prm"], k["tr"],
                                     k["cur"], k["x"], k["crow"], k["col"], k["w"], k["act"], k["rng"], np.float32(sn.ld),
                                     dop.numpy(), has_prev, np.float32(sn.am), u.numpy(), True, sp.SIG_TAB)
            else:
                n_add += sp._torch_step(sn, obs, dop, has_prev, unif=u)
            dop, has_prev = torch.randn(2, generator=gd), True
        runs.append((sn.tr.clone(), sn.cur_t.clone(), sn.x_t.clone(), n_add))
    (ta, ca, xa, na), (tb, cb, xb, nb) = runs
    assert na == nb and na > 0
    assert torch.allclose(xa, xb, atol=1e-5) and torch.allclose(ca, cb, atol=1e-4)
    assert torch.allclose(ta, tb, atol=1e-4), (ta - tb).abs().amax(0)


def test_scatter_is_event_driven():
    """Scatter adds = out-degree of the HNs that emitted (spikers, sensors that spiked, motors)."""
    env = _env()
    sn = env._spk
    sn.n_add_seg = 0
    deg = sn.crow_t[1:] - sn.crow_t[:-1]
    sn.cur_t.zero_()
    sn.tr[:, sp.T_REFC] = 0.0
    x = sn.forward(torch.zeros(2, env.S))
    emit = (x.reshape(-1) != 0)
    assert sn.n_add_seg == int(deg[emit].sum())
    hid = sn.kind_t == sp.KIND_HID
    assert ((x.reshape(-1)[hid] == 0) | (x.reshape(-1)[hid] >= 1)).all()   # hidden outputs: 0 or the burst size


def test_params_change_only_by_tune():
    env = _env()
    sn = env._spk
    p0 = [t.clone() for t in (sn.theta, sn.ltau, sn.lT, sn.bi, sn.ri)]
    W0, b0 = env.W.clone(), env.bias.clone()
    n = torch.zeros(2, env.N, dtype=torch.long)
    uw = 1 + env.K + env.n_extra                                           # decoded u: value, per-axon edits, extras
    v = torch.zeros(2, env.N, uw)
    env.step(n + OP_NOOP, n, v)                                            # a whole segment of spiking, no decisions
    for a, b in zip(p0, (sn.theta, sn.ltau, sn.lT, sn.bi, sn.ri)):
        assert torch.equal(a, b)
    assert torch.equal(W0, env.W) and torch.equal(b0, env.bias)
    assert sn.rate[:, env.S + env.M:].mean() > 0.005                       # the net is active
    op = n + OP_NOOP
    op[0, 30] = OP_TUNE
    v[..., -5:] = torch.tensor([1.0, -1.0, 1.0, 2.0, 0.0])
    env.step(op, n, v)
    assert abs(sn.theta[0, 30].item() - p0[0][0, 30].item() - 0.2) < 1e-5
    assert sn.bi[0, 30].item() == 2 and sn.ri[0, 30].item() == 0
    ch = (sn.theta != p0[0])
    assert ch.sum() == 1                                                   # nobody else changed
    assert torch.equal(W0, env.W)


def test_spike_mappo_smoke():
    from evo_devo_net.scale import ScaleConfig, ScaleMAPPO
    cfg = ScaleConfig()
    e = cfg.env
    e.n_agents, e.n_sensors, e.world, e.grad_features, e.learn_steps = 64, 17, "cheetah", False, 0
    e.growth_steps, e.seg_steps, e.init_out, e.no_direct, e.local_post, e.neuron = 3, 5, 8, True, "noise", "spike"
    e.edit_all, e.w_delta = True, 0.003
    cfg.model.edit_head = "latent"
    cfg.ppo.n_envs, cfg.ppo.epochs = 2, 1
    algo = ScaleMAPPO(cfg, torch.device("cpu"))
    assert algo.model.n_extra == 5
    h = algo.train(iterations=1)
    assert torch.isfinite(torch.tensor(h[-1]["G"]))


def test_torch_fallback_runs():
    env = _env()
    env._spk.numba = False                                                 # the vectorized torch kernels
    n = torch.zeros(2, env.N, dtype=torch.long)
    env.step(n + OP_NOOP, n, torch.zeros(2, env.N, 1 + env.K + env.n_extra))
    assert torch.isfinite(env.G).all() and env._spk.rate[:, env.S + env.M:].mean() > 0.005
