"""One Genome episode: regrow the net from the fixed seed, growth phase (policy decides, not scored),
then scoring phase (net frozen, forward only). Score = scoring return - c_axon * n_axons."""
from __future__ import annotations

from dataclasses import dataclass, asdict

import time

import numpy as np

from .body import Body
from .net import N_OPS, Net, apply_ops, build_obs, ema_update
from .policy import PolicySpec, hash_uniform


@dataclass
class GameConfig:
    H: int = 16                    # grid rows (sensor row 0 -> motor row H-1)
    W: int = 1024                  # grid columns  (N cap = H * W)
    R: int = 2                     # neighbourhood radius (wire / divide / local stats)
    FI: int = 32                   # fan-in cap
    FO: int = 32                   # fan-out cap
    n_hidden0: int = 16            # hidden HNs in the seed
    T_g: int = 500                 # growth steps (body runs, not scored)
    T_s: int = 1000                # scoring steps (frozen net)
    K: int = 40                    # each HN decides every K steps, staggered by place index
    hidden: int = 12               # policy trunk width
    c_axon: float = 1e-5           # fixed cost per axon in the score
    c_dec: float = 1e-5            # fixed cost per policy decision in the score
    ema_rate: float = 0.2          # HN activity stats (observation only), updated every ema_stride steps
    ema_stride: int = 5
    dopa_rate: float = 0.01        # reward EMA for dopamine (fixed, reset each episode)
    det: int = 0                   # 1: deterministic development (argmax op/slot/dir, no amount noise); exploration only via ES perturbation

    def spec(self) -> PolicySpec:
        return PolicySpec(self.hidden, self.R)

    def dict(self):
        return asdict(self)


_BODY = None


def _body():
    global _BODY
    if _BODY is None:
        _BODY = Body()
    return _BODY


def run_episode(theta: np.ndarray, cfg: GameConfig, ep_seed: int, net: Net | None = None,
                trace: dict | None = None) -> dict:
    spec = cfg.spec()
    body = _body()
    if net is None:
        net = Net(cfg.H, cfg.W, cfg.R, cfg.FI, cfg.FO, cfg.n_hidden0)
    phase = np.arange(net.C) % cfg.K
    ops = np.zeros(N_OPS, np.int64)                                        # sampled ops
    done = np.zeros(N_OPS, np.int64)                                       # ops that changed the net
    fwd_fl = learn_fl = 0
    n_dec = 0
    obs_buf = np.zeros((net.C, spec.obs_dim))
    # ---- growth
    body.reset(np.random.default_rng([ep_seed, 0]))
    r_ema, grow_ret = 0.0, 0.0
    t0 = time.time()
    for t in range(cfg.T_g):
        fwd_fl += net.step(body.sensors())
        r = body.step(net.motor_out())
        grow_ret += r
        dopamine = r - r_ema
        r_ema += cfg.dopa_rate * (r - r_ema)
        learn_fl += 3
        if t % cfg.ema_stride == 0:
            learn_fl += ema_update(net.x, net.ema_m, net.ema_v, net.role, cfg.ema_rate)
        awake = (net.role >= 0) & ~net.quiet
        learn_fl += int(awake.sum())                                       # each awake HN's decision clock (1 op/step)
        dec = np.flatnonzero(awake & (phase == t % cfg.K))
        if dec.size == 0:
            continue
        base = (t // cfg.K) * 3
        obs = obs_buf[: dec.size]
        learn_fl += build_obs(dec, obs, net.x, net.ema_m, net.ema_v, net.bias, net.born, net.role,
                              net.in_src, net.in_w, net.in_cnt, net.out_dst, net.out_cnt,
                              cfg.H, cfg.W, cfg.R, cfg.FI, cfg.FO, t, cfg.T_g, base, dopamine)
        u = np.full((len(dec), spec.n_u), 0.25) if cfg.det else hash_uniform(ep_seed, t, dec, spec.n_u)  # 0.25: equal Gumbel, zero normal
        op, slot, dy, dx, amt = spec.act(theta, obs, u)
        learn_fl += dec.size * spec.flops
        n_dec += dec.size
        ops += np.bincount(op, minlength=N_OPS)
        if trace is not None:
            trace.setdefault("dec", []).append((t, dec.copy(), op.copy(), amt.copy()))
        learn_fl += apply_ops(dec, op, slot, dy, dx, amt, net.x, net.ema_m, net.ema_v, net.bias, net.born, net.role,
                  net.in_src, net.in_w, net.in_cnt, net.out_dst, net.out_cnt,
                  cfg.H, cfg.W, cfg.R, cfg.FI, cfg.FO, t, base, done, net.quiet)
    n_end, ax_end = net.n_alive(), net.n_axons()
    t1 = time.time()
    # ---- scoring: frozen net, forward only, fresh body (no policy calls, no net writes)
    snap = net.snapshot()
    body.reset(np.random.default_rng([ep_seed, 1]))
    net.x[:] = 0.0
    ret = 0.0
    for t in range(cfg.T_s):
        fwd_fl += net.step(body.sensors())
        ret += body.step(net.motor_out())
    t2 = time.time()
    for a, b in zip(snap, net.snapshot()):
        assert np.array_equal(a, b), "net changed during scoring"
    if trace is not None:
        trace["net"] = net
    return dict(score=ret - cfg.c_axon * ax_end - cfg.c_dec * n_dec, ret=ret, grow_ret=grow_ret, N=n_end, axons=ax_end,
                ops=ops, done=done, steps=cfg.T_g + cfg.T_s, fwd_fl=fwd_fl, learn_fl=learn_fl, n_dec=n_dec,
                wall_g=t1 - t0, wall_s=t2 - t1)
