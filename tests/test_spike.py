"""Spiking HNs (neuron = "spike", spike.py): kernels agree, parameters change only by TUNE, event-driven scatter."""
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


STATE = ("v_t", "refc_t", "cur_t", "x_t", "p_t", "s_t", "post_t", "e3_t", "nspk_t", "q3_t", "z3_t")


@pytest.mark.skipif(not sp.HAVE_NUMBA, reason="numba not installed")
def test_numba_matches_torch():
    env = _env()
    sn = env._spk
    assert sn.numba
    g = torch.Generator().manual_seed(1)
    obs = torch.rand(2, env.S, generator=g) * 2 - 1
    sn.refc_t[::7] = 1                                                     # some refractory HNs
    sn.v_t.copy_(torch.randn(sn.v_t.shape, generator=g))
    snap = {k: getattr(sn, k).clone() for k in STATE}
    lq0, lp0 = torch.randn(env.B * env.N, generator=g), torch.randn(env.B * env.N, generator=g)
    dop = torch.randn(env.B, generator=g)
    runs = []
    for use_nb in (True, False):
        for k in STATE:
            getattr(sn, k).copy_(snap[k])
        lq, lp, zb = lq0.clone(), lp0.clone(), torch.zeros_like(lq0)
        gu = torch.Generator().manual_seed(2)
        n_add = 0
        for _ in range(3):
            u = torch.rand(env.B * env.N, generator=gu)
            if use_nb:
                k = sn._nb
                n_add += sp._nb_forward(obs.reshape(-1).numpy(), sn.sidx_t.numpy(), sn.gain, k["kind"], k["alive"], k["cur"],
                                        k["v"], k["refc"], k["lam"], k["theta"], k["invT"], k["bval"], k["rsteps"], k["bias"],
                                        sn.am, k["nscale"], k["crow"], k["col"], k["w"], k["x"], k["p"], k["s"], k["post"],
                                        k["e3"], k["nspk"], u.numpy(), True)
                sp._nb_traces(dop.numpy(), env.N, 0.9, k["kind"], k["alive"], k["post"], k["x"], k["e3"], lq.numpy(),
                              lp.numpy(), k["dlq"], zb.numpy(), k["q3"], k["z3"])
            else:
                sn.theta_t = sn.theta.reshape(-1).contiguous()
                n_add += sp._torch_forward(sn, obs, unif=u)
                sp._torch_traces(sn, dop, env.N, 0.9, lq, lp, sn.dlq_t, zb)
        runs.append(({k: getattr(sn, k).clone() for k in STATE}, lq, lp, zb, n_add))
    (a, lqa, lpa, zba, na), (b, lqb, lpb, zbb, nb) = runs
    assert na == nb and na > 0
    for k in STATE:
        assert torch.allclose(a[k].float(), b[k].float(), atol=1e-5), k
    for x, y in ((lqa, lqb), (lpa, lpb), (zba, zbb)):
        assert torch.allclose(x, y, atol=1e-5)


def test_scatter_is_event_driven():
    """Scatter adds = out-degree of the HNs that emitted (spikers, sensors that spiked, motors)."""
    env = _env()
    sn = env._spk
    sn.n_add_seg = 0
    deg = sn.crow_t[1:] - sn.crow_t[:-1]
    sn.cur_t.zero_()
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
