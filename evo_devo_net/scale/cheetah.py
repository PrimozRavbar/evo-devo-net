"""Phase 4: the grown network drives a MuJoCo HalfCheetah, and agents learn while it runs.

The world is Gymnasium's HalfCheetah-v5 (same model, frame skip 5, reset noise 0.1, reward
forward velocity - 0.1 * sum(torque^2)), stepped with raw MuJoCo, one body per env.

* **Body.** 17 sensor agents clamped to the observation (8 positions without the torso x, 9 velocities),
  each squashed by tanh(obs / scale); 6 motor agents whose activity tanh(pre) is the joint torque.
  One network update per control step (20 per simulated second).
* **Online.** The net acts the whole time. Every seg_steps control steps the agents act once (set
  weights and biases, prune, cut, price) and the body keeps running on the changed net. The agents
  observe what happened in the segment (reward, their income, activity).
* **Rewards are flows.** G of a segment is its mean reward per step minus the axon costs; agent i gets
  its market income of the segment minus its costs. (phi_G and phi_own accumulate, so the base
  class's potential differences are exactly these flows.)
* **Market.** Each step, motor m is paid (r_mean - baseline) / M (the baseline: a running average of
  this net's segment rewards, so income is positive when the net does better than usual) plus (u_m - mean u_m) * (R - mean R), R the discounted
  reward of the next few steps (pay_gamma): its share of the reward plus the covariance of its torque
  with the reward that follows. Every neuron passes
  market_pass of its income to its suppliers one step back, as in the foraging worlds.
* **Lifetime.** The net lives persist_episodes episodes (1000 control steps each); between them only
  the body is reset. No external learner: the weights change only by the agents' actions.
"""
from __future__ import annotations

import os

import mujoco
import numpy as np
import torch

from .config import ScaleEnvConfig
from .env import ROLE_HID, ROLE_IN, ROLE_OUT, GLOB_DIM, ScaleEnv

FRAME_SKIP = 5
CTRL_COST = 0.1
RESET_NOISE = 0.1
N_OBS, N_ACT = 17, 6


def _model_path() -> str:
    import gymnasium
    return os.path.join(os.path.dirname(gymnasium.__file__), "envs", "mujoco", "assets", "half_cheetah.xml")


def _ports(device) -> torch.Tensor:
    """What each sensor / motor means: (part, side, kind). part: torso x / z / pitch = -1 / -2/3 / -1/3,
    thigh / shin / foot = 1/3 / 2/3 / 1; side: back -1, front +1, torso 0; kind: position -1,
    velocity +1, torque 0."""
    joints = [(1 / 3, -1), (2 / 3, -1), (1.0, -1), (1 / 3, 1), (2 / 3, 1), (1.0, 1)]
    pos = [(-2 / 3, 0), (-1 / 3, 0)] + joints                              # qpos[1:]: rootz, rooty, joints
    vel = [(-1.0, 0), (-2 / 3, 0), (-1 / 3, 0)] + joints                   # qvel: rootx, rootz, rooty, joints
    rows = [(p, s, -1.0) for p, s in pos] + [(p, s, 1.0) for p, s in vel] + [(p, s, 0.0) for p, s in joints]
    return torch.tensor(rows, dtype=torch.float32, device=device)


class CheetahEnv(ScaleEnv):
    def __init__(self, cfg: ScaleEnvConfig, n_envs: int, device: torch.device, seed: int = 0):
        S, M = N_OBS, N_ACT
        assert cfg.n_sensors == S, f"cheetah: n_sensors must be {S}"
        assert cfg.n_agents >= S + M, "not enough agents for the sensors and motors"
        assert cfg.learn_steps == 0, "cheetah: no external learner"
        assert cfg.credit == "market"
        assert cfg.eval_every == 1, "cheetah: the net is run and scored every growth step"
        self.cfg, self.B, self.N, self.device = cfg, n_envs, cfg.n_agents, device
        self.S, self.M, self.K, self.T = S, M, cfg.k_near + cfg.k_far, cfg.growth_steps
        self.seg = cfg.seg_steps
        self.out_slice = slice(S, S + M)
        self.gen = torch.Generator(device=device)
        self.gen.manual_seed(seed)
        role = torch.full((self.N,), ROLE_HID, dtype=torch.long, device=device)
        role[:S] = ROLE_IN
        role[self.out_slice] = ROLE_OUT
        self.role = role
        self.role_oh = torch.nn.functional.one_hot(role, 3).float()
        self.is_input = role == ROLE_IN
        self._is_input_flat = self.is_input.repeat(n_envs)
        self.price_cap = cfg.price_max
        self.world = None
        port = torch.zeros(self.N, 3, device=device)
        port[: S + M] = _ports(device)
        self.port = port
        Mk, pf, gf = cfg.n_markers, 2 if cfg.path_features else 0, int(cfg.grad_features)
        self.own_dim = 3 + 3 + 2 + 4 + Mk + 2 + 2 + 2 + 1 + gf + pf
        self.cand_dim = 2 + 1 + 3 + 3 + 2 + 2 + 1 + 2 + 2 + 1 + 1 + 1 + Mk + gf + pf
        self.alpha = torch.full((n_envs,), cfg.alpha, device=device)
        self.glob_dim = GLOB_DIM
        # bodies
        self.mj = mujoco.MjModel.from_xml_path(_model_path())
        self.data = [mujoco.MjData(self.mj) for _ in range(n_envs)]
        self.dt = self.mj.opt.timestep * FRAME_SKIP
        self.rng = np.random.default_rng(seed)
        self.obs_scale = torch.as_tensor(self._obs_scale(), dtype=torch.float32, device=device)
        self.x = torch.zeros(n_envs, self.N, device=device)                # network state (carried across segments)

    # ------------------------------------------------------------------ bodies
    def _obs_scale(self):
        """2 x the std of each observation under random torques (fixed, from a seeded run)."""
        d, rng, obs = mujoco.MjData(self.mj), np.random.default_rng(12345), []
        for i in range(3000):
            if i % 500 == 0:
                mujoco.mj_resetData(self.mj, d)
            d.ctrl[:] = rng.uniform(-1, 1, N_ACT)
            mujoco.mj_step(self.mj, d, FRAME_SKIP)
            obs.append(np.concatenate([d.qpos[1:], d.qvel]))
        return np.maximum(2 * np.std(obs, 0), 0.1)

    def _reset_bodies(self, layout_seed=None):
        rng = self.rng if layout_seed is None else np.random.default_rng(layout_seed + 7)
        m = self.mj
        for d in self.data:
            mujoco.mj_resetData(m, d)
            d.qpos[:] = m.qpos0 + rng.uniform(-RESET_NOISE, RESET_NOISE, m.nq)
            d.qvel[:] = RESET_NOISE * rng.standard_normal(m.nv)
            mujoco.mj_forward(m, d)
        self.x = torch.zeros(self.B, self.N, device=self.device)
        self.ep_sum = torch.zeros(self.B, device=self.device)               # summed G of the episode's segments
        self.ep_ret = torch.zeros(self.B, device=self.device)               # summed task reward (the usual return)
        self.ep_n = 0
        self.phi_G = torch.zeros(self.B, device=self.device)
        self.phi_own = torch.zeros(self.B, self.N, device=self.device)

    def _obs(self):
        o = np.stack([np.concatenate([d.qpos[1:], d.qvel]) for d in self.data])
        return torch.tanh(torch.as_tensor(o, dtype=torch.float32, device=self.device) / self.obs_scale)

    def _act(self, u):
        """Apply torques u (B, M), advance every body one control step; returns the rewards (B,)."""
        u = u.detach().cpu().numpy().astype(np.float64)
        r = np.empty(self.B)
        for b, d in enumerate(self.data):
            x0 = d.qpos[0]
            d.ctrl[:] = u[b]
            mujoco.mj_step(self.mj, d, FRAME_SKIP)
            r[b] = (d.qpos[0] - x0) / self.dt - CTRL_COST * float(np.square(u[b]).sum())
        return torch.as_tensor(r, dtype=torch.float32, device=self.device)

    # ------------------------------------------------------------------ the base class's hooks
    def _draw_trials(self, P, common=False):
        return None

    def reset(self, layout_seed: int | None = None) -> dict:
        self._reset_bodies(layout_seed)
        return super().reset(layout_seed)                                  # full or soft (persistent net)

    def _evaluate(self, final: bool = False, rewards: bool = True):
        """Run the next segment of the body on the current net; set G, credit and activity features."""
        cfg, B, N, S = self.cfg, self.B, self.N, self.S
        W, bias = self.W * self.E, self.bias
        wf, bf = W.reshape(-1), bias.reshape(-1)
        x = self.x
        xs, pres, us, rs, xo, ns = [], [], [], [], [], []
        for _ in range(self.seg):
            s = self._obs()
            xh = torch.cat([s, x[:, S:]], -1)
            msg = xh.reshape(-1)[self.src] * wf
            pre = torch.zeros(B * N, device=self.device).index_add(0, self.dst, msg) + bf
            drive = pre.reshape(B, N).clone()
            eps = torch.randn(B, self.M, generator=self.gen, device=self.device)
            if cfg.motor_noise > 0:                                        # noisy motors: the body explores
                drive[:, self.out_slice] += cfg.motor_noise * eps
            x = torch.cat([s, torch.tanh(drive)[:, S:]], -1)
            u = x[:, self.out_slice]
            r = self._act(u)
            xs.append(xh), pres.append(pre.reshape(B, N)), us.append(u), rs.append(r), xo.append(x), ns.append(eps)
        self.x = x
        xh, pre, u, r = torch.stack(xs), torch.stack(pres), torch.stack(us), torch.stack(rs)   # (k,B,...)
        self.score = r.mean(0)
        self.found = (r + CTRL_COST * u.pow(2).sum(-1)).mean(0)            # mean forward velocity
        self.u_rms = u.pow(2).mean((0, 2)).sqrt()
        self.credit = self.segment_credit(xh, pre, u, r, W, bias)
        self.cost = self.own_cost()
        self.G = self.score - self.cost.sum(-1)
        self.phi_G = self.phi_G + self.G                                   # flows: the base step's differences
        self.phi_own = self.phi_own + self.credit - self.cost
        if self.ep_n == 0:
            self._first_G = self.G                                         # the segment before the first growth step
        self.ep_sum, self.ep_ret, self.ep_n = self.ep_sum + self.G, self.ep_ret + r.sum(0), self.ep_n + 1
        # activity features
        xa = torch.stack([torch.cat([xh[t][:, :S], torch.tanh(pre[t])[:, S:]], -1) for t in range(self.seg)])
        self.act_mean, self.act_std = xa.mean(0), xa.std(0)
        z = xa.permute(1, 2, 0)                                            # (B,N,k)
        self.act_z = (z - z.mean(-1, keepdim=True)) / (z.std(-1, keepdim=True) + 1e-4)
        if cfg.grad_features:
            self._perturbation_grads(xh, torch.stack(xo), torch.stack(ns), r, wf)
        else:
            self.gW = self.gb = None

    def _future(self, r):
        """Discounted reward of the next few steps (pay_gamma), minus its segment mean. (k,B)"""
        ret, acc = torch.zeros_like(r), torch.zeros_like(r[0])
        for t in reversed(range(r.shape[0])):
            acc = r[t] + self.cfg.pay_gamma * acc
            ret[t] = acc
        return ret - ret.mean(0)

    def _perturbation_grads(self, xh, x, eps, r, wf):
        """Observed estimate of dR/dw for every candidate slot and dR/db (no weight is changed by it).
        The motors' own noise against the reward that follows estimates dR/d(motor drive)
        (node perturbation); one-step backpropagation through the net carries it to every neuron:
        d_j(t) = (1 - x_j(t)^2) sum_k w_jk d_k(t+1), and dR/dw_ij = sum_t xh_i(t) d_j(t).
        Averaged over segments (grad_ema) and scaled by the env's RMS."""
        cfg, B, N, S = self.cfg, self.B, self.N, self.S
        k = r.shape[0]
        A = self._future(r)                                                # (k,B)
        pert = eps / max(cfg.motor_noise, 1e-6) * A[..., None]             # (k,B,M)
        d = torch.zeros(B * N, device=self.device)
        gW = torch.zeros_like(wf)
        gb = torch.zeros(B * N, device=self.device)
        hid = (~self._is_input_flat).float()
        for t in reversed(range(k)):
            back = torch.zeros(B * N, device=self.device).index_add(0, self.src, wf * d[self.dst])
            d = (1 - x[t].reshape(-1) ** 2) * back * hid
            d = d.reshape(B, N)
            d[:, self.out_slice] += pert[t]
            d = d.reshape(-1)
            gW = gW + xh[t].reshape(-1)[self.src] * d[self.dst]
            gb = gb + d
        gW, gb = gW.reshape(B, N, self.K), gb.reshape(B, N) * hid.reshape(B, N)
        rms = (gW.pow(2).mean((1, 2)) + 1e-12).sqrt()[:, None]
        gW, gb = gW / rms[..., None], gb / rms
        if self.t == 0 and self.age == 0 or getattr(self, "gW_avg", None) is None:
            self.gW_avg, self.gb_avg = gW, gb
        else:
            self.gW_avg = self.gW_avg + cfg.grad_ema * (gW - self.gW_avg)
            self.gb_avg = self.gb_avg + cfg.grad_ema * (gb - self.gb_avg)
        self.gW, self.gb = self.gW_avg / cfg.grad_scale, self.gb_avg / cfg.grad_scale   # observe: tanh(avg)

    def segment_credit(self, xh, pre, u, r, W, bias):
        """Market over one segment. Motors: r_mean / M + (u - u_mean)(r - r_mean) per step; every neuron
        passes market_pass of its income to its suppliers one step back. (B,N), per step of the segment."""
        cfg, B, N, M = self.cfg, self.B, self.N, self.M
        k = xh.shape[0]
        rm = r.mean(0)
        if self.t == 0 and self.age == 0:                                  # a new net: its baseline starts here
            self.r_base = rm.clone()
        adv = rm - self.r_base                                             # better or worse than this net usually does
        self.r_base = self.r_base + cfg.base_rate * (rm - self.r_base)
        ret = self._future(r)                                              # a torque acts on the next few steps
        pay = adv[None, :, None] / M + (u - u.mean(0)) * ret[..., None] * (1 - cfg.pay_gamma)   # (k,B,M)
        wf, bf = W.reshape(-1), bias.reshape(-1)
        nz = (W != 0).reshape(-1)
        src, dst, wf = self.src[nz], self.dst[nz], wf[nz]
        carry = torch.zeros(B * N, device=self.device)
        kept = torch.zeros(B * N, device=self.device)
        for t in reversed(range(k)):
            R = carry.reshape(B, N).clone()
            R[:, self.out_slice] += pay[t]
            R = R.reshape(-1)
            z = xh[t].reshape(-1)[src] * wf
            denom = torch.zeros_like(R).index_add(0, dst, z.abs()) + 1e-6
            if not cfg.market_fixed_keep:
                denom = denom + bf.abs()
            if cfg.market_signed:
                share = z * torch.sign(pre[t].reshape(-1))[dst] / denom[dst]
            else:
                share = z.abs() / denom[dst]
            passed = cfg.market_pass * R[dst] * share
            carry = torch.zeros_like(R).index_add(0, src, passed)
            if cfg.market_fixed_keep:
                kept = kept + R * torch.where(self._is_input_flat, 1.0, 1.0 - cfg.market_pass)
            else:
                kept = kept + R - torch.zeros_like(R).index_add(0, dst, passed)
        kept = kept + carry
        return kept.reshape(B, N) / k

    def step(self, op, target, value):
        obs, rG, rown, done, info = super().step(op, target, value)
        n = max(self.ep_n, 1)
        info = {"G": self.ep_sum / n, "score": self.ep_ret / (n * self.seg), "found": self.found,
                "cost": self.cost.sum(-1), "ret": self.ep_ret, "u_rms": self.u_rms, "seg_G": self.G}
        return obs, rG, rown, done, info
