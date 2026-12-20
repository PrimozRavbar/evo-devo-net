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


def _record(monkeypatch):
    """Wrap the kernels: per step, the own spike counts after the neuron pass, the emitters, the scatter adds, and d."""
    rec = {"cnt": [], "d": [], "emit": [], "add": []}
    step0, post0 = sp._nb_step, sp._nb_post

    def step(*a):
        out = step0(*a)
        rec["cnt"].append(a[8][:, sp.S_N].copy())
        rec["emit"].append(int((a[10] != 0).sum()))
        rec["add"].append(out[0])
        return out

    def post(*a):
        rec["d"].append(a[1].copy())
        return post0(*a)

    monkeypatch.setattr(sp, "_nb_step", step)
    monkeypatch.setattr(sp, "_nb_post", post)
    return rec


def test_lazy_traces_match_dense(monkeypatch):
    """The event-driven zb accumulator (own spikes only, lazy decay, end flush) equals the dense sum_t d_t S_t."""
    env = _env(local_trace_reset=True)
    sn = env._spk
    rec = _record(monkeypatch)
    n = torch.zeros(2, env.N, dtype=torch.long)
    env.step(n + OP_NOOP, n, torch.zeros(2, env.N, 1 + env.K + env.n_extra))
    cnt = np.stack(rec["cnt"])                                             # (seg, BN) cumulative own spikes
    spk = np.diff(np.concatenate([np.zeros((1, cnt.shape[1]), np.float32), cnt]), axis=0)
    d = np.stack(rec["d"])                                                 # (seg, B)
    ld = env.cfg.local_trace_decay or env.cfg.trace_decay
    Sd, A = np.zeros(cnt.shape[1]), np.zeros(cnt.shape[1])
    b = np.arange(cnt.shape[1]) // env.N
    for t in range(cnt.shape[0]):
        Sd = ld * Sd + spk[t]
        A += d[t, b] * Sd
    kind = sn.kind0.numpy()
    m = (kind == sp.KIND_HID) | (kind == sp.KIND_SENS)
    assert spk[:, m].sum() > 10
    np.testing.assert_allclose(sn.st[:, sp.S_A].numpy()[m], A[m], rtol=1e-3, atol=1e-5)


def test_scatter_is_event_driven(monkeypatch):
    """Scatter work = K slots per emitter (spikers, sensors that spiked, motors) only."""
    env = _env()
    rec = _record(monkeypatch)
    n = torch.zeros(2, env.N, dtype=torch.long)
    env.step(n + OP_NOOP, n, torch.zeros(2, env.N, 1 + env.K + env.n_extra))
    assert rec["add"] == [env.K * e for e in rec["emit"]]
    assert sum(rec["emit"]) < 0.5 * len(rec["emit"]) * env.B * env.N


def test_out_price_matches_dense():
    from evo_devo_net.scale.env import ScaleEnv
    env = _env()
    g = torch.Generator().manual_seed(0)
    p = torch.rand(2, env.N, generator=g) * (torch.rand(2, env.N, generator=g) < 0.2)
    np.testing.assert_allclose(env._spk.out_price(env, p).numpy(), ScaleEnv._out_price(env, p).numpy(), rtol=1e-5,
                               atol=1e-7)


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
