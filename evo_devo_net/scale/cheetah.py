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
* **Payments: local, signed, Hebbian, real time** (no backward pass, nothing global but dopamine).
  Dopamine d = reward - its running average. Motor m earns d * (a trace of its own noise: its fluctuation, not
  the part its inputs drive, which would confound), plus a steady growth factor (like a neurotrophin
  supply: being in a working supply chain pays on average; dopamine x noise says which way to change).
  The growth factor flows back by the size of each contribution |w x_pre|, the dopamine income signed. Each neuron passes hebb_pass of its income to its suppliers, split by each axon's eligibility trace
  of w x_pre, its signed contribution (three-factor: the income carries dopamine x post, the split the
  pre). An axon earns by having w on the side the signal points, so selfish agents move w that way,
  across 0 if need be. It keeps the rest. Money moves one hop per step.
  Memory: one trace per axon, one running mean per neuron.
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
        assert not cfg.grad_features, "cheetah: no backprop through the net (agents see local information only)"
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
        self.cand_dim = 2 + 1 + 3 + 3 + 2 + 2 + 1 + 2 + 2 + 1 + 1 + 1 + Mk + gf + pf + 1   # + what the axon earned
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

    def _new_bodies(self, layout_seed=None):
        rng = self.rng if layout_seed is None else np.random.default_rng(layout_seed + 7)
        m = self.mj
        for d in self.data:
            mujoco.mj_resetData(m, d)
            d.qpos[:] = m.qpos0 + rng.uniform(-RESET_NOISE, RESET_NOISE, m.nq)
            d.qvel[:] = RESET_NOISE * rng.standard_normal(m.nv)
            mujoco.mj_forward(m, d)
        self.x = torch.zeros(self.B, self.N, device=self.device)
        if hasattr(self, "m_trace"):
            self.m_trace.zero_()                                           # a new body: the torque history is gone
        self.body_ctr = 0
        self.ep_ret = torch.zeros(self.B, device=self.device)               # summed task reward (the usual return)

    def _reset_bodies(self, layout_seed=None):
        self._new_bodies(layout_seed)
        self.ep_sum = torch.zeros(self.B, device=self.device)               # summed G of the episode's segments
        self.ep_n = 0
        self.done_rets = []                                                # returns of the bodies' finished episodes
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

    def life_goes_on(self) -> bool:
        """Continuous life: the net (and body) run on after this chunk of growth steps."""
        return self.cfg.continuous and getattr(self, "age", None) is not None and self.age + 1 < self.cfg.persist_episodes

    def reset(self, layout_seed: int | None = None) -> dict:
        if layout_seed is None and self.life_goes_on():                    # continuous: a new chunk, nothing resets
            self.age += 1
            self.t = 0
            self.ep_sum, self.ep_n, self.done_rets = torch.zeros_like(self.ep_sum), 0, []
            return self.observe()
        if self.cfg.continuous:
            self.age = None                                                # a new life: a full reset
        self._reset_bodies(layout_seed)
        return super().reset(layout_seed)                                  # full or soft (persistent net)

    def _hebb_init(self):
        """Fresh payment state for a new net: per-axon traces, per-neuron running activity, the motors'
        torque traces, the dopamine baseline, and payments in transit."""
        B, N, dev = self.B, self.N, self.device
        self.trace = torch.zeros(B * N * self.K, device=dev)               # per axon: w x_pre (x_post - mean)
        self.x_mean = torch.zeros(B * N, device=dev)                       # per neuron: running activity
        self.m_trace = torch.zeros(B, self.M, device=dev)                  # per motor: torque deviation trace
        self.r_base = None                                                 # per env: running reward
        self.inbox = torch.zeros(B * N, device=dev)                        # payments arriving next step (dopamine)
        self.ginbox = torch.zeros(B * N, device=dev)                       # ... (growth factor)
        self.axon_earn = torch.zeros(B, N, self.K, device=dev)             # per axon: payments received last segment
        self.earn_avg = torch.zeros(B, N, self.K, device=dev)              # per axon: their slow average (observed)
        self.paid_in = torch.zeros(B, device=dev)                          # bookkeeping: all motor earnings
        self.kept_total = torch.zeros(B, device=dev)                       # bookkeeping: all income kept

    def _evaluate(self, final: bool = False, rewards: bool = True):
        """Run the next segment of the body on the current net, paying agents as it runs; set G,
        each agent's income and the activity features.

        Payments are local and real-time (no backward pass). Each control step:
          dopamine d = r - running reward (global);
          motor m earns d * e_m, e_m a trace of its own noise (node perturbation: the input-driven part
          of its activity follows the body state and would confound);
          neuron j's income = its motor earnings (if a motor) + payments that reached it this step;
          j pays each supplier i  hebb_pass * income_j * c_ij / sum_i |c_ij|, where c_ij is the axon's
          eligibility trace of w_ij x_i, its signed contribution (three-factor: income carries dopamine x post,
          the share the pre). Pay = income x w x pre, so an axon earns by having w on the side the signal
          points: when it says lower, w loses money above 0 and earns below it. Selfish agents that
          maximize their income move w the way the signal points, across 0 if need be;
          j keeps the rest; payments arrive at the suppliers on the next step (one hop per step)."""
        cfg, B, N, S, M = self.cfg, self.B, self.N, self.S, self.M
        if self.t == 0 and self.age == 0:
            self._hebb_init()
        W, bias = self.W * self.E, self.bias
        wf, bf = W.reshape(-1), bias.reshape(-1)
        src, dst = self.src, self.dst
        x = self.x
        xa_l, us, rs = [], [], []
        kept = torch.zeros(B * N, device=self.device)
        earn = torch.zeros_like(self.trace)
        motor = torch.zeros(B, N, dtype=torch.bool, device=self.device)
        motor[:, self.out_slice] = True
        motor = motor.reshape(-1)
        for _ in range(self.seg):
            s = self._obs()
            xh = torch.cat([s, x[:, S:]], -1)
            xin = xh.reshape(-1)[src]
            pre = torch.zeros(B * N, device=self.device).index_add(0, dst, xin * wf) + bf
            drive = pre.reshape(B, N).clone()
            noise = cfg.motor_noise * torch.randn(B, M, generator=self.gen, device=self.device)
            drive[:, self.out_slice] += noise                              # noisy motors: the body explores
            x = torch.cat([s, torch.tanh(drive)[:, S:]], -1)
            u = x[:, self.out_slice]
            r = self._act(u)
            # ---- local payments
            xf = x.reshape(-1)
            if self.r_base is None:
                self.r_base = r.clone()
            dop = r - self.r_base                                          # dopamine (global)
            self.r_base = self.r_base + cfg.base_rate * dop
            dev_post = xf - self.x_mean
            self.x_mean = self.x_mean + cfg.mean_rate * dev_post
            self.trace = cfg.trace_decay * self.trace + wf * xin               # eligibility: the axon's signed contribution
            self.m_trace = cfg.pay_gamma * self.m_trace + noise           # the motor's own fluctuation (not its input-driven part)
            income = self.inbox.clone()                                    # dopamine channel: signed
            income.view(B, N)[:, self.out_slice] += dop[:, None] * self.m_trace
            gincome = self.ginbox.clone()                                  # growth factor channel: unsigned
            gincome.view(B, N)[:, self.out_slice] += cfg.growth_factor
            self.paid_in = self.paid_in + cfg.growth_factor * M
            denom = torch.zeros(B * N, device=self.device).index_add(0, dst, self.trace.abs()) + 1e-6
            pay = cfg.hebb_pass * income[dst] * self.trace / denom[dst]   # signed, per axon (to its source)
            gpay = cfg.hebb_pass * gincome[dst] * self.trace.abs() / denom[dst]   # by the size of the contribution
            sent = torch.zeros(B * N, device=self.device).index_add(0, dst, pay + gpay)
            self.inbox = torch.zeros(B * N, device=self.device).index_add(0, src, pay)
            self.ginbox = torch.zeros(B * N, device=self.device).index_add(0, src, gpay)
            pay = pay + gpay
            income = income + gincome
            kept = kept + income - sent
            self.paid_in = self.paid_in + (dop[:, None] * self.m_trace).sum(-1)
            self.kept_total = self.kept_total + (income - sent).view(B, N).sum(-1)
            earn = earn + pay
            xa_l.append(x), us.append(u), rs.append(r)
        self.x = x
        u, r, xa = torch.stack(us), torch.stack(rs), torch.stack(xa_l)
        self.score = r.mean(0)
        self.found = (r + CTRL_COST * u.pow(2).sum(-1)).mean(0)            # mean forward velocity
        self.u_rms = u.pow(2).mean((0, 2)).sqrt()
        self.credit = kept.reshape(B, N) / self.seg                        # income kept, per step
        self.axon_earn = earn.reshape(B, N, self.K) / self.seg
        if self.t == 0 and self.age == 0:                                  # each synapse keeps a slow average of its earnings
            self.earn_avg = self.axon_earn.clone()
        else:
            self.earn_avg = self.earn_avg + cfg.earn_rate * (self.axon_earn - self.earn_avg)
        self.cost = self.own_cost()
        self.G = self.score - self.cost.sum(-1)
        self.phi_G = self.phi_G + self.G                                   # flows: the base step's differences
        self.phi_own = self.phi_own + self.credit - self.cost
        if self.ep_n == 0:
            self._first_G = self.G                                         # the segment before the first growth step
        self.ep_sum, self.ep_ret, self.ep_n = self.ep_sum + self.G, self.ep_ret + r.sum(0), self.ep_n + 1
        self.body_ctr += self.seg
        if self.cfg.continuous and self.body_ctr >= cfg.body_steps:       # the body's episode ends; the net lives on
            self.done_rets.append(self.ep_ret.clone())
            self._new_bodies()
        # activity features
        self.act_mean, self.act_std = xa.mean(0), xa.std(0)
        z = xa.permute(1, 2, 0)                                            # (B,N,k)
        self.act_z = (z - z.mean(-1, keepdim=True)) / (z.std(-1, keepdim=True) + 1e-4)
        self.gW = self.gb = None

    def observe(self) -> dict:
        obs = super().observe()
        e = self.earn_avg                                                  # what each own axon earned (slow average), scaled per env
        e = e / (e.pow(2).mean((1, 2), keepdim=True).sqrt() + 1e-12)
        obs["cand"] = torch.cat([obs["cand"], torch.tanh(e)[..., None]], -1)
        return obs

    def step(self, op, target, value):
        obs, rG, rown, done, info = super().step(op, target, value)
        n = max(self.ep_n, 1)
        ret = torch.stack(self.done_rets).mean(0) if self.done_rets else self.ep_ret * self.cfg.body_steps / max(self.body_ctr, 1)
        info = {"G": self.ep_sum / n, "score": self.ep_sum / n, "found": self.found,
                "cost": self.cost.sum(-1), "ret": ret, "u_rms": self.u_rms, "seg_G": self.G}
        return obs, rG, rown, done, info
