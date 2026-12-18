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
import time

import mujoco
import numpy as np
import torch

from .config import ScaleEnvConfig
from .env import OP_SET_B, OP_SET_W, OP_NOOP, ROLE_HID, ROLE_IN, ROLE_OUT, GLOB_DIM, ScaleEnv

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
        self.own_dim = 3 + 3 + 2 + 4 + Mk + 2 + 2 + 2 + 1 + gf + pf + 2                 # + savings, plasticity
        self.cand_dim = 2 + 1 + 3 + 3 + 2 + 2 + 1 + 2 + 2 + 1 + 1 + 1 + Mk + gf + pf + 3   # + what the axon earned (all, dopamine), target alive
        self.alpha = torch.full((n_envs,), cfg.alpha, device=device)
        self.glob_dim = GLOB_DIM
        # bodies
        self.mj = mujoco.MjModel.from_xml_path(_model_path())
        self.data = [mujoco.MjData(self.mj) for _ in range(n_envs)]
        self.dt = self.mj.opt.timestep * FRAME_SKIP
        self.rng = np.random.default_rng(seed)
        self.obs_scale = torch.as_tensor(self._obs_scale(), dtype=torch.float32, device=device)
        self.x = torch.zeros(n_envs, self.N, device=device)                # network state (carried across segments)
        ns = torch.zeros(self.N, device=device)
        ns[self.out_slice] = cfg.motor_noise
        ns[S + M:] = cfg.hidden_noise
        self.noise_scale = ns                                              # each neuron's own noise
        self.reset_timing()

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
        self._s_next = None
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
        self.elig = torch.zeros(B * N * self.K, device=dev)                # (diagnostic "elig" mode) post noise x pre
        if hasattr(self, "np_avg"):
            del self.np_avg
        self._g_rms = None
        self.x_mean = torch.zeros(B * N, device=dev)                       # per neuron: running activity
        self.m_trace = torch.zeros(B, N, device=dev)                       # per neuron: trace of its own noise
        self.r_base = None                                                 # per env: running reward
        self.v_pred = torch.zeros(B, self.S + 1, device=dev)               # per env: reward prediction weights (lms)
        self.inbox = torch.zeros(B * N, device=dev)                        # payments arriving next step (dopamine)
        self.ginbox = torch.zeros(B * N, device=dev)                       # ... (growth factor)
        self.axon_earn = torch.zeros(B, N, self.K, device=dev)             # per axon: payments received last segment
        self.earn_avg = torch.zeros(B, N, self.K, device=dev)              # per axon: their slow average (observed)
        self.earn_avg_d = torch.zeros(B, N, self.K, device=dev)            # ... of the dopamine channel
        self.paid_in = torch.zeros(B, device=dev)                          # bookkeeping: all motor earnings
        self.kept_total = torch.zeros(B, device=dev)                       # bookkeeping: all income kept
        self.lost_total = torch.zeros(B, device=dev)                       # bookkeeping: passed on but no supplier
        # life: hidden agents live on savings; a fraction start dormant (a pool of free places for births)
        cfg = self.cfg
        self.alive = torch.ones(B, N, dtype=torch.bool, device=dev)
        self.bank = torch.zeros(B, N, device=dev)
        self.births = self.deaths = 0
        if cfg.upkeep > 0:
            hid = torch.zeros(N, dtype=torch.bool, device=dev)
            hid[self.S + self.M:] = True
            dormant = hid & (torch.rand(B, N, generator=self.gen, device=dev) >= cfg.alive_frac)
            self._kill(dormant)
            self.bank = torch.where(self.alive & hid, cfg.bank_init, 0.0)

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
        kept_d = torch.zeros(B * N, device=self.device)
        kept_g = torch.zeros(B * N, device=self.device)
        kept_p = torch.zeros(B * N, device=self.device)
        earn = torch.zeros_like(self.trace)
        earn_d = torch.zeros_like(self.trace)
        own_d = torch.zeros(B * N, device=self.device)
        np_acc = torch.zeros_like(self.trace)
        if not hasattr(self, "elig") or self.elig.shape != self.trace.shape:
            self.elig = torch.zeros_like(self.trace)
        motor = torch.zeros(B, N, dtype=torch.bool, device=self.device)
        motor[:, self.out_slice] = True
        motor = motor.reshape(-1)
        local = cfg.money == "local"
        tm = self.tm if cfg.timing else None
        clk = time.perf_counter
        if local:
            self._local_init_check()
            if cfg.local_trace_reset:                                      # fresh, independent evidence each segment
                self.lq = torch.zeros_like(self.lq); self.lp = torch.zeros_like(self.lp)
            zb_acc = torch.zeros(B * N, device=self.device)
            live = self.E.reshape(-1).nonzero().squeeze(1)                 # the existing axons (W is fixed in a segment):
            src, dst, wf = src[live], dst[live], wf[live]                  # the forward pass runs over them only
            z_acc = torch.zeros(live.shape[0], device=self.device)
            noise_post = cfg.local_post == "noise"
            A, BN = live.shape[0], B * N
            if tm is not None:                                             # analytic op counts (multiply-adds count 2)
                ops = self.op_count
                ops["fwd"] += self.seg * (2 * A + 3 * BN)                  # gather x w, scatter-add, bias, tanh
                ops["hebb"] += self.seg * ((6 if noise_post else 9) * BN + 2 * BN) \
                    + len(range(0, self.seg, cfg.local_stride)) * 4 * A    # noise, traces, bias stat; sampled synapse stat
        for step_i in range(self.seg):
            t0 = clk() if tm is not None else 0.0
            s = self._s_next if getattr(self, "_s_next", None) is not None else self._obs()
            xh = torch.cat([s, x[:, S:]], -1)
            xin = xh.reshape(-1)[src]
            pre = torch.zeros(B * N, device=self.device).index_add(0, dst, xin * wf) + bf
            drive = pre.reshape(B, N).clone()
            if tm is not None:
                t1 = clk(); tm["fwd"] += t1 - t0
            noise = torch.randn(B, N, generator=self.gen, device=self.device) * self.noise_scale
            clean = torch.tanh(drive)
            drive = drive + noise                                          # noisy neurons: motors make the body explore
            x = torch.cat([s, torch.tanh(drive)[:, S:]], -1)
            if cfg.motor_noise_out:                                        # muscle noise: on the torque, not the drive, so a
                xm = (clean + noise)[:, self.out_slice].clamp(-1, 1)       # pinned motor's noise still moves it (inward)
                x = torch.cat([x[:, :S], xm, x[:, S + self.M:]], -1)
            if cfg.eff_noise:                                              # what each neuron is paid on: how much its own
                noise = torch.tanh(drive) - clean                          # output actually wobbled (0 when saturated)
            u = x[:, self.out_slice]
            if tm is not None:
                t2 = clk(); tm["fwd_noise"] += t2 - t1                     # tanh (forward) + own noise (Hebbian side)
            r = self._act(u)
            # ---- local payments
            xf = x.reshape(-1)
            if self.r_base is None:
                self.r_base = r.clone()
            self._s_next = self._obs()                                     # the body state after the action
            if cfg.dop_baseline == "td":                                   # dopamine = TD error of a value predicted from the
                one = torch.ones(B, 1, device=self.device)                 # body state (delta rule; part of the global signal)
                phi, phi2 = torch.cat([s, one], -1), torch.cat([self._s_next, one], -1)
                dop = r + cfg.td_gamma * (self.v_pred * phi2).sum(-1) - (self.v_pred * phi).sum(-1)
                self.v_pred = self.v_pred + cfg.lms_rate * dop[:, None] * phi / phi.pow(2).sum(-1, keepdim=True)
            elif cfg.dop_baseline == "lms":                                  # dopamine = reward prediction error: the reward
                phi = torch.cat([s, torch.ones(B, 1, device=self.device)], -1)   # predicted from the body state before
                dop = r - (self.v_pred * phi).sum(-1)                      # the action (delta rule; part of the global signal)
                self.v_pred = self.v_pred + cfg.lms_rate * dop[:, None] * phi / phi.pow(2).sum(-1, keepdim=True)
            else:
                dop = r - self.r_base                                      # dopamine (global)
                self.r_base = self.r_base + cfg.base_rate * dop
            if tm is not None:
                t3 = clk(); tm["body_dop"] += t3 - t2                      # MuJoCo step + dopamine (the game)
            if local and noise_post:                                       # post = the neuron's own injected noise
                post = noise.reshape(-1)                                   # (it knows it: local); no running mean needed
            else:
                dev_post = xf - self.x_mean
                self.x_mean = self.x_mean + cfg.mean_rate * dev_post
                post = dev_post
            if local:                                                      # strictly local three-factor statistics:
                ld = cfg.local_trace_decay or cfg.trace_decay
                self.lq = ld * self.lq + post                              # own post signal trace, O(N)
                self.lp = ld * self.lp + xf                   # own output (pre side of own axons), O(N)
                dflat = dop[:, None].expand(B, N).reshape(-1)
                zb_acc = zb_acc + dflat * self.lq                          # bias: dopamine x own post trace, O(N)
                if step_i % cfg.local_stride == 0:                         # synapse: dopamine x pre x post, sampled
                    z_acc = z_acc + dflat[dst] * self.lp[src] * self.lq[dst]   # O(axons) once every local_stride steps
                xa_l.append(x), us.append(u), rs.append(r)
                if tm is not None:
                    tm["hebb"] += clk() - t3
                continue
            self.trace = cfg.trace_decay * self.trace + wf * xin               # eligibility: the axon's signed contribution
            if cfg.plast_mode == "elig":                                   # diagnostic: exact REINFORCE eligibility
                self.elig = cfg.pay_gamma * self.elig + noise.reshape(-1)[dst] * xin
                np_acc = np_acc + (dop[:, None].expand(B, N).reshape(-1)[dst]) * self.elig
            self.m_trace = cfg.pay_gamma * self.m_trace + noise           # the motor's own fluctuation (not its input-driven part)
            income = self.inbox.clone()                                    # dopamine channel: signed
            kept_p = kept_p + (1 - cfg.hebb_pass) * income                 # received dopamine payments' share
            od_step = (dop[:, None] * self.m_trace).reshape(-1)
            own_d = own_d + od_step
            income = income + od_step                                      # each noisy neuron: dopamine x own noise trace
            gincome = self.ginbox.clone()                                  # growth factor channel: unsigned
            gincome.view(B, N)[:, self.out_slice] += cfg.growth_factor
            kept_g = kept_g + (1 - cfg.hebb_pass) * gincome                # the growth channel's share
            self.paid_in = self.paid_in + cfg.growth_factor * M
            denom = torch.zeros(B * N, device=self.device).index_add(0, dst, self.trace.abs()) + 1e-6
            pay = cfg.hebb_pass * income[dst] * self.trace / denom[dst]   # signed, per axon (to its source)
            gpay = cfg.hebb_pass * gincome[dst] * self.trace.abs() / denom[dst]   # by the size of the contribution
            sent_d = torch.zeros(B * N, device=self.device).index_add(0, dst, pay)
            kept_d = kept_d + (1 - cfg.hebb_pass) * income                 # the dopamine channel's share
            sent = sent_d + torch.zeros(B * N, device=self.device).index_add(0, dst, gpay)
            self.inbox = torch.zeros(B * N, device=self.device).index_add(0, src, pay)
            self.ginbox = torch.zeros(B * N, device=self.device).index_add(0, src, gpay)
            earn_d = earn_d + pay
            pay = pay + gpay
            income = income + gincome
            # every neuron passes hebb_pass of its income on, whoever its suppliers are; what finds no
            # supplier is lost (so dropping suppliers keeps no more money)
            lost = cfg.hebb_pass * income - sent
            kept = kept + income - sent - lost
            self.lost_total = self.lost_total + lost.view(B, N).sum(-1)
            self.paid_in = self.paid_in + (dop[:, None] * self.m_trace).sum(-1)
            self.kept_total = self.kept_total + (income - sent - lost).view(B, N).sum(-1)
            earn = earn + pay
            xa_l.append(x), us.append(u), rs.append(r)
        self.x = x
        u, r, xa = torch.stack(us), torch.stack(rs), torch.stack(xa_l)
        self.score = r.mean(0)
        self.found = (r + CTRL_COST * u.pow(2).sum(-1)).mean(0)            # mean forward velocity
        self.u_rms = u.pow(2).mean((0, 2)).sqrt()
        self.credit = kept.reshape(B, N) / self.seg                        # income kept, per step
        self.credit_dop = kept_d.reshape(B, N) / self.seg                  # ... of it, from dopamine
        if cfg.money == "growth":                                          # money (the agents' own reward) is the growth
            self.credit = kept_g.reshape(B, N) / self.seg                  # factor only; dopamine flows as a learning signal
        elif cfg.money == "paid":                                          # money = what its axons are paid (growth and dopamine
            self.credit = (kept_g + kept_p).reshape(B, N) / self.seg       # shares), not its own dopamine x noise
        elif cfg.money == "dop":                                           # money = only the signed dopamine shares its axons
            self.credit = kept_p.reshape(B, N) / self.seg                  # are paid downstream (no growth, no own noise)
            if cfg.motor_own_dop:                                          # motors (no downstream) keep their share of their
                mo = (1 - cfg.hebb_pass) * own_d.reshape(B, N) / self.seg  # own dopamine x noise: the signal for their bias
                self.credit[:, self.out_slice] = self.credit[:, self.out_slice] + mo[:, self.out_slice]
        if local:
            t4 = clk()
            self._local_credit(z_acc, zb_acc, live)
            if tm is not None:
                tm["credit"] += clk() - t4
                self.op_count["credit"] += 12 * A + 10 * BN                # per existing axon: normalize, score, observe
        else:
            self._market_stats(earn, earn_d, own_d)
        if cfg.plast_rate > 0 and rewards and hasattr(self, "eta"):        # own plasticity: follow own earnings
            lim = cfg.value_scale * cfg.w_max
            if cfg.plast_mode == "elig":
                self.np_avg = self.np_avg + cfg.earn_rate * (np_acc.reshape(B, N, self.K) / self.seg - self.np_avg) \
                    if hasattr(self, "np_avg") else np_acc.reshape(B, N, self.K) / self.seg
                g = self.np_avg * self.E
            elif cfg.plast_mode == "div":                                  # earnings per unit weight: dopamine x x_pre
                wsafe = torch.where(self.W >= 0, 1.0, -1.0) * self.W.abs().clamp(min=cfg.plast_wmin)
                g = self.earn_avg_d / wsafe * self.E
            else:                                                          # sign(w) x earnings
                g = torch.where(self.W >= 0, 1.0, -1.0) * self.earn_avg_d
            if cfg.plast_norm == "axons":                                  # signal size over existing axons only
                rms = (g.pow(2).sum((1, 2), keepdim=True) / self.E.sum((1, 2), keepdim=True).clamp(min=1)).sqrt()
            else:
                rms = g.pow(2).mean((1, 2), keepdim=True).sqrt()
            if cfg.plast_norm == "slow":                                   # scale by a slow running size of the signal,
                if getattr(self, "_g_rms", None) is None or self._g_rms.shape != rms.shape:   # so steps shrink as it fades
                    self._g_rms = rms.clone()
                self._g_rms = self._g_rms + cfg.plast_norm_rate * (rms - self._g_rms)
                rms = self._g_rms
            g = torch.tanh(g / (rms + 1e-12))
            W = self.W * (1 - cfg.plast_decay) if cfg.plast_decay > 0 else self.W
            self.W = ((W + cfg.plast_rate * self.eta[..., None] * g).clamp(-lim, lim)) * self.E
            gb = self.own_avg_d / (self.own_avg_d.pow(2).mean(1, keepdim=True).sqrt() + 1e-12)   # bias: own dopamine x noise
            self.bias = torch.where(self.is_input[None], self.bias,
                                    (self.bias + cfg.plast_rate * self.eta * torch.tanh(gb)).clamp(-lim, lim))
        self.cost = self.own_cost()
        if cfg.act_cost > 0:                                               # energy: each neuron pays for its own activity
            self.cost = self.cost + cfg.act_cost * xa.pow(2).mean(0) * ~self.is_input[None]
        if cfg.upkeep > 0:                                                 # living costs: every hidden agent alive pays
            self.cost = self.cost + cfg.upkeep * (self.alive & self.hidden)
        self.G = self.score - self.cost.sum(-1)
        self.phi_G = self.phi_G + self.G                                   # flows: the base step's differences
        self.phi_own = self.phi_own + self.credit - self.cost
        if cfg.upkeep > 0 and rewards:
            inc = self.credit_dop if cfg.life_currency == "dop" else self.credit
            self.bank = torch.where(self.alive & self.hidden, self.bank + self.seg * (inc - self.cost), 0.0)
            self._life()
        if self.ep_n == 0:
            self._first_G = self.G                                         # the segment before the first growth step
        self.ep_sum, self.ep_ret, self.ep_n = self.ep_sum + self.G, self.ep_ret + r.sum(0), self.ep_n + 1
        self.body_ctr += self.seg
        if self.cfg.continuous and self.body_ctr >= cfg.body_steps:       # the body's episode ends; the net lives on
            self.done_rets.append(self.ep_ret.clone())
            self._new_bodies()
        # activity features
        t5 = clk()
        self.act_mean, self.act_std = xa.mean(0), xa.std(0)
        z = xa.permute(1, 2, 0)                                            # (B,N,k)
        ks = min(cfg.corr_samples, z.shape[-1])                            # few sampled steps: corr costs << forward
        z = z[..., torch.linspace(0, z.shape[-1] - 1, ks, device=z.device).long()]
        self.act_z = (z - z.mean(-1, keepdim=True)) / (z.std(-1, keepdim=True) + 1e-4)
        if tm is not None:
            tm["corr"] += clk() - t5
            self.op_count["corr"] += 4 * B * N * self.seg + 6 * B * N * ks  # activity mean/std, normalized samples
        self.gW = self.gb = None

    def _market_stats(self, earn, earn_d, own_d):
        """Banned pass-on market only (money != local): per-axon earnings averages."""
        cfg, B, N = self.cfg, self.B, self.N
        self.axon_earn = earn.reshape(B, N, self.K) / self.seg
        if self.t == 0 and self.age == 0:
            self.earn_avg = self.axon_earn.clone()
        else:
            self.earn_avg = self.earn_avg + cfg.earn_rate * (self.axon_earn - self.earn_avg)
        ed = earn_d.reshape(B, N, self.K) / self.seg
        od = (own_d / self.seg).reshape(B, N)
        self.own_avg_d = od.clone() if self.t == 0 and self.age == 0 else self.own_avg_d + cfg.earn_rate * (od - self.own_avg_d)
        if self.t == 0 and self.age == 0:
            self.earn_avg_d = ed.clone()
        else:
            self.earn_avg_d = self.earn_avg_d + cfg.earn_rate * (ed - self.earn_avg_d)

    def _local_init_check(self):
        """Per-neuron traces and the agents' edit accumulators for the strictly local game."""
        B, N, dev = self.B, self.N, self.device
        if getattr(self, "lq", None) is None or self.lq.shape[0] != B * N or (self.t == 0 and self.age == 0):
            self.lq = torch.zeros(B * N, device=dev)
            self.lp = torch.zeros(B * N, device=dev)
            self.zb_sq = torch.ones(B, N, device=dev) * 1e-8
            self.z_obs = torch.zeros(B, N, self.K, device=dev)
            self.zb_obs = torch.zeros(B, N, device=dev)

    def _local_credit(self, z, zb_acc, live):
        """Strictly local game. Each neuron's statistics this segment: per own axon, dopamine x its own
        output (pre) x the target's post signal; for its bias, dopamine x its own post trace.
        Its own reward: the edits it made before this segment, scored by this fresh, independent evidence
        (did they point where reward went up?). Only its own synapses, its targets' post signal and the global
        dopamine: nothing is passed between neurons. Works on the existing axons only (z, live: (A,))."""
        cfg, B, N, K = self.cfg, self.B, self.N, self.K
        BN, dev = B * N, self.device
        own = self.src[live]                                               # owner neuron of each existing axon
        ss = torch.zeros(BN, device=dev).index_add(0, own, z * z)
        cnt = torch.zeros(BN, device=dev).index_add(0, own, torch.ones_like(z))
        rms = (ss / cnt.clamp(min=1)).sqrt()
        zn = z / (rms[own] + 1e-12)                                       # scaled by the neuron's own axons only
        zb = zb_acc.reshape(B, N)
        self.zb_sq = self.zb_sq + cfg.earn_rate * (zb.pow(2) - self.zb_sq)
        zbn = zb / (self.zb_sq.sqrt() + 1e-12)                            # scaled by its own running size
        dW = getattr(self, "_dW_acc", None)
        db = getattr(self, "_db_acc", None)
        scale = cfg.w_delta * cfg.w_max if cfg.w_delta > 0 else 1.0
        cr = torch.zeros(BN, device=dev)
        if dW is not None:
            cr = cr.index_add(0, own, dW.reshape(-1)[live] * zn) / scale
        cr = cr.view(B, N)
        if db is not None:
            cr = cr + db * zbn / scale
        if cfg.edit_cost > 0 and dW is not None:                           # game cost on the action itself: |own edits|
            cr = cr - cfg.edit_cost * (dW.abs().sum(-1) + (db.abs() if db is not None else 0)) / scale
        self.credit = cr / self.seg
        self.credit_dop = self.credit
        self._dW_acc = torch.zeros_like(self.W)
        self._db_acc = torch.zeros_like(self.bias)
        zo = self.z_obs.view(-1)
        a = zo[live]                                                       # diagnostic only (logged): is z consistent?
        self.zcorr = ((a - a.mean()) * (zn - zn.mean())).mean().item() / (a.std().item() * zn.std().item() + 1e-12)
        zo[live] = a + cfg.earn_rate * (zn - a)                            # what each agent observes of its own synapses
        self.zb_obs = self.zb_obs + cfg.earn_rate * (zbn - self.zb_obs)
        znf = torch.zeros(B * N * K, device=dev)
        znf[live] = zn
        self.earn_avg, self.earn_avg_d = self.z_obs, znf.view(B, N, K)    # (observation slots; read for deciders only)
        self.own_avg_d = self.zb_obs

    # ------------------------------------------------------------------ life
    @property
    def hidden(self):
        h = torch.zeros(self.N, dtype=torch.bool, device=self.device)
        h[self.S + self.M:] = True
        return h

    def _kill(self, dead):
        """dead (B,N): these agents die; their axons, in and out, go with them."""
        bidx = torch.arange(self.B, device=self.device)[:, None, None]
        self.alive = self.alive & ~dead
        keep = self.alive[..., None] & self.alive[bidx, self.nbr]
        self.E = self.E & keep
        self.W = self.W * self.E
        self.blocked = self.blocked & ~dead[..., None]
        self.bias = torch.where(dead, 0.0, self.bias)
        self.x = torch.where(dead, 0.0, self.x)
        self.trace = self.trace * self.E.reshape(-1)
        self.earn_avg = self.earn_avg * self.E
        self.earn_avg_d = self.earn_avg_d * self.E
        self.bank = torch.where(dead, 0.0, self.bank)

    def _life(self):
        """Death when broke; division when rich. A rich agent divides into a dormant place next to it:
        the child gets half the savings, the parent's bias, weaker copies of the parent's axons to the
        targets it can reach, and an axon from the parent. All local."""
        cfg, B, N, K, dev = self.cfg, self.B, self.N, self.K, self.device
        dead = self.alive & self.hidden & (self.bank < 0)
        if dead.any():
            self.deaths += int(dead.sum())
            self._kill(dead)
        rich = self.alive & self.hidden & (self.bank > cfg.div_bank)
        if not rich.any():
            return
        bidx = torch.arange(B, device=dev)[:, None, None]
        near = torch.zeros(K, dtype=torch.bool, device=dev)
        near[1:cfg.k_near] = True                                          # neighbours (slot 0 is self)
        free = ~self.alive[bidx, self.nbr] & self.hidden[self.nbr] & near
        free = free & rich[..., None]
        pick = (torch.rand(B, N, K, generator=self.gen, device=dev) * free).argmax(-1)
        has = free.gather(-1, pick[..., None]).squeeze(-1)
        b, p = has.nonzero(as_tuple=True)
        if len(p) == 0:
            return
        c = self.nbr[b, p, pick[b, p]]
        # one parent per free place: the first claim wins
        key = b * N + c
        order = torch.randperm(len(key), generator=self.gen, device=dev)
        b, p, c, key, pk = b[order], p[order], c[order], key[order], pick[b, p][order]
        first = torch.full((B * N,), len(key), device=dev).scatter_reduce(0, key, torch.arange(len(key), device=dev), "amin")
        win = first[key] == torch.arange(len(key), device=dev)
        b, p, c, pk = b[win], p[win], c[win], pk[win]
        self.births += len(c)
        self.alive[b, c] = True
        half = self.bank[b, p] / 2
        self.bank[b, p], self.bank[b, c] = half, half
        self.bias[b, c] = self.bias[b, p]
        self.blocked[b, c] = False
        # the child's axons: half-strength copies of the parent's, where the child can reach the target
        match = (self.nbr[b, c][:, :, None] == self.nbr[b, p][:, None, :]) & self.E[b, p][:, None, :]   # (n,K,K)
        has_m = match.any(-1) & self.alive[b[:, None], self.nbr[b, c]]
        src_k = match.float().argmax(-1)
        Wc = 0.5 * self.W[b, p].gather(-1, src_k)
        Wc[:, 0] = 0.0                                                     # no self-loop copies
        has_m[:, 0] = False
        Ec = has_m[:, :] & self.target_ok[b, c]
        Ec = Ec & (torch.cumsum(Ec.long(), -1) <= cfg.max_out)
        self.E[b, c], self.W[b, c] = Ec, Wc * Ec
        # the parent -> child axon (if the parent has room)
        outdeg = self.E[b, p].sum(-1)
        ok = outdeg < cfg.max_out
        self.E[b[ok], p[ok], pk[ok]] = True
        self.W[b[ok], p[ok], pk[ok]] = cfg.init_w * torch.randn(int(ok.sum()), generator=self.gen, device=dev).abs()
        # targets over max_in: drop the newest (the child's) axons there
        _, indeg = self.degrees()
        over = (indeg > cfg.max_in)[bidx, self.nbr]
        newc = torch.zeros_like(self.E)
        newc[b, c] = True
        self.E = self.E & ~(over & newc)
        self.W = self.W * self.E

    def masks(self):
        op_mask, set_mask, prune_mask, cut_mask = super().masks()
        if self.cfg.struct_only:                                           # agents decide wiring; plasticity sets weights
            set_mask = set_mask & ~self.E                                  # SET_W only makes new axons
            op_mask = op_mask.clone()
            op_mask[..., OP_SET_W] &= set_mask.any(-1)
            op_mask[..., OP_SET_B] = False
        if getattr(self, "alive", None) is not None and self.cfg.upkeep > 0:
            bidx = torch.arange(self.B, device=self.device)[:, None, None]
            set_mask = set_mask & self.alive[bidx, self.nbr] & self.alive[..., None]
            op_mask = op_mask & self.alive[..., None]
            op_mask[..., OP_SET_W] &= set_mask.any(-1)
            op_mask[..., OP_NOOP] = True
        return op_mask, set_mask, prune_mask, cut_mask

    def observe(self) -> dict:
        obs = super().observe()
        bidx = torch.arange(self.B, device=self.device)[:, None, None]
        e = self.earn_avg                                                  # what each own axon earned (slow average), scaled per env
        if self.cfg.money != "local":
            e = e / (e.pow(2).mean((1, 2), keepdim=True).sqrt() + 1e-12)
        sav = torch.tanh(self.bank / self.cfg.div_bank) if self.cfg.upkeep > 0 else torch.zeros_like(self.bank)
        obs["own"] = torch.cat([obs["own"], sav[..., None], self.eta[..., None]], -1)
        obs["pooled"] = torch.cat([obs["own"].mean(1), obs["own"].amax(1)], -1)
        ed = self.earn_avg_d if self.cfg.money == "local" else \
            self.earn_avg_d / (self.earn_avg_d.pow(2).mean((1, 2), keepdim=True).sqrt() + 1e-12)
        if self.cfg.lazy_cand:                                             # cand_obs() adds these for the deciders
            self._earn_obs = (e, ed)
        else:
            obs["cand"] = torch.cat([obs["cand"], torch.tanh(e)[..., None], torch.tanh(ed)[..., None], self.alive[bidx, self.nbr].float()[..., None]], -1)
        if "awake" in obs and self.cfg.upkeep > 0:
            obs["awake"] = obs["awake"] & self.alive
            self.awake = obs["awake"]
        return obs

    def _cand_extra(self, bb, ii, j):
        e, ed = self._earn_obs
        return [torch.tanh(e[bb, ii])[..., None], torch.tanh(ed[bb, ii])[..., None], self.alive[bb[:, None], j].float()[..., None]]

    def step(self, op, target, value):
        obs, rG, rown, done, info = super().step(op, target, value)
        n = max(self.ep_n, 1)
        ret = torch.stack(self.done_rets).mean(0) if self.done_rets else self.ep_ret * self.cfg.body_steps / max(self.body_ctr, 1)
        info = {"G": self.ep_sum / n, "score": self.ep_sum / n, "found": self.found,
                "cost": self.cost.sum(-1), "ret": ret, "u_rms": self.u_rms, "seg_G": self.G}
        return obs, rG, rown, done, info
