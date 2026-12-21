"""SNRDIAG (CONTROL diagnostic): split-half SNR estimator, hop BFS, frozen run."""
import math

import torch

from evo_devo_net.scale.snr_diag import split_half


def test_split_half_recovers_per_segment_snr():
    g = torch.Generator().manual_seed(0)
    R, n, s_true = 400, 20000, 0.1
    mu = s_true * torch.randn(n, generator=g)                              # signal sd s_true, noise sd 1 per segment
    stat = mu[None, :] + torch.randn(R, n, generator=g)
    rho, s = split_half(stat, R)
    assert abs(s - s_true) < 0.01
    rho0, s0 = split_half(torch.randn(R, n, generator=g), R)
    assert abs(s0) < 0.01


def test_snr_diag_frozen_small_run(tmp_path):
    from evo_devo_net.scale import ScaleConfig
    from evo_devo_net.scale.snr_diag import run_snr
    cfg = ScaleConfig()
    e = cfg.env
    e.world, e.n_sensors, e.grad_features, e.learn_steps = "cheetah", 17, False, 0
    e.n_agents, e.seg_steps, e.k_near, e.k_far, e.max_out, e.max_in, e.init_out = 64, 10, 16, 8, 16, 16, 16
    e.local_stride, e.local_post, e.dop_baseline = 5, "noise", "td"
    cfg.ppo.n_envs, cfg.out_dir = 2, str(tmp_path)
    rows = run_snr(cfg, 6)
    assert rows[0]["class"] == "motor (0)" and rows[0]["n"] == 2 * 6
    assert (tmp_path / "snr.json").exists()
