"""Game B (--value-port): a value-port output HN in the dopamine critic."""
import math

import torch

from evo_devo_net.scale import ScaleConfig, ScaleMAPPO
from evo_devo_net.scale.env import ROLE_HID, ROLE_OUT

from test_scale import _local_cheetah_cfg


def _env(**kw):
    from evo_devo_net.scale.cheetah import CheetahEnv
    cfg = _local_cheetah_cfg(dop_baseline="td", td_gamma=0.9, **kw).env
    env = CheetahEnv(cfg, 2, torch.device("cpu"), seed=0)
    env.reset(layout_seed=0)
    return env


def test_value_port_is_an_output_that_drives_no_body_part():
    off, on = _env(), _env(value_port=True, motor_noise=0.3)
    S, M = on.S, on.M
    assert off.role[S + M] == ROLE_HID and not off.vp
    assert on.role[S + M] == ROLE_OUT and on.vp_idx == S + M
    assert on.out_slice == slice(S, S + M)                                 # the body still gets M torques
    assert math.isclose(float(on.noise_scale[S + M]), 0.3, rel_tol=1e-6) and not bool(on.hidden[S + M])
    assert bool(on.hidden[S + M + 1]) and bool(off.hidden[S + M])


def test_value_port_td_error_and_value_stat():
    env = _env(value_port=True, value_port_mix=0.5, value_port_scale=2.0, value_ema=0.1)
    env.vp_prev, env.vp_ema = None, None
    r0, r1 = torch.tensor([1.0, -1.0]), torch.tensor([0.5, 0.0])
    d0, g0 = env._vp_td(torch.tensor([2.0, 4.0]), torch.tensor([0.1, -0.2]), r0)
    assert torch.equal(d0, torch.zeros(2)) and torch.equal(g0, torch.zeros(2))
    v0 = 0.5 * torch.tensor([2.0, 4.0]) + 2.0 * torch.tensor([0.1, -0.2])
    d1, g1 = env._vp_td(torch.tensor([1.0, 0.0]), torch.tensor([0.3, 0.4]), r1)
    v1 = 0.5 * torch.tensor([1.0, 0.0]) + 2.0 * torch.tensor([0.3, 0.4])
    assert torch.allclose(d1, r0 + 0.9 * v1 - v0)                          # delta of the previous step
    assert torch.allclose(g1, -(d1 * d1 - 0.0))                            # EMA started at delta_0^2 = 0
    assert torch.allclose(env.vp_ema, 0.1 * d1 * d1)


def test_value_port_evidence_adds_normalized_z_v():
    env = _env(value_port=True, value_beta=0.5)
    live = env.E.reshape(-1).nonzero().squeeze(1)
    A = live.numel()
    g = torch.Generator().manual_seed(1)
    z, zv = torch.randn(A, generator=g), torch.randn(A, generator=g)
    zb = torch.zeros(env.B * env.N)
    env._local_credit(z, zb, live)
    zn_r = env.earn_avg_d.reshape(-1)[live].clone()
    env._local_credit(torch.zeros(A), zb, live, z_v=zv)
    zn_v = env.earn_avg_d.reshape(-1)[live].clone()
    env._local_credit(z, zb, live, z_v=zv)
    zn = env.earn_avg_d.reshape(-1)[live]
    assert torch.allclose(zn, zn_r + zn_v, atol=1e-5)
    own = env.src[live]
    rv = (torch.zeros(env.B * env.N).index_add(0, own, zv * zv)
          / torch.zeros(env.B * env.N).index_add(0, own, torch.ones(A)).clamp(min=1)).sqrt()
    assert torch.allclose(zn_v, 0.5 * zv / (rv[own] + 1e-12), atol=1e-5)


def test_value_port_ppo_runs_and_logs():
    cfg = _local_cheetah_cfg(dop_baseline="td", value_port=True, growth_steps=10)
    algo = ScaleMAPPO(cfg, torch.device("cpu"))
    hist = algo.train(2)
    assert all(math.isfinite(h["G"]) for h in hist) and "ev_port" in hist[-1]
    assert hist[-1]["or_hebb"] > 0
    cfg0 = _local_cheetah_cfg(dop_baseline="td")
    assert "ev_port" not in ScaleMAPPO(cfg0, torch.device("cpu")).train(1)[-1]
