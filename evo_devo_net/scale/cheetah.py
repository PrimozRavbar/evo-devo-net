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
* **Payments: strictly local** (money = "local"; no backward pass, nothing global but dopamine).
  Each neuron's own reward scores its own past edits by dopamine x its own output (pre) x its targets'
  post signal (see _local_credit). Nothing is passed between neurons. (The earlier pass-on market, where
  each neuron paid a share of its income to its suppliers hop by hop, was removed: backprop-like credit.)
  Memory: one trace per axon, one running mean per neuron.
* **Lifetime.** The net lives persist_episodes episodes (1000 control steps each); between them only
  the body is reset. No external learner: the weights change only by the agents' actions.
* **Game "twins"** (germinal-centre twins, game = "twins"; see _twin_ops). A hidden agent with a dormant
  neighbour place may choose op TWIN: its latent edit gives delta_k = w_delta * w_max * clip(f_k . z) per own
  axon; it keeps w + delta, a daughter born in the free place gets w - delta (copies of the parent's out axons
  it can reach, its bias, and copies of the parent's incoming axons from senders that list it as a candidate).
  Turn-taking (fixed rule): one twin is active at a time, alternating every twin_period control steps; the
  inactive twin outputs 0, so the net computes the parent's function with the active twin's +-delta.
  Pay (fixed rule, inside the pair): after twin_window control steps each twin gets
  mean dopamine of its own active steps - mean dopamine of its sibling's (zero-sum). Then each twin may
  choose APOPTOSE (it dies; its savings go to its sibling); the pair dissolves either way.
* **Synaptic tagging and capture** (consolidate = T > 0; see _post_edit). Each axon has a working weight W
  (what the net runs on) and a consolidated weight w_c. An edit (SET_W, EDIT, TWIN) changes W only and tags
  the edited axons for T segments. Op CAPTURE (MAPPO action, masked unless the agent has tagged axons) sets
  w_c = W for its tagged axons and clears the tags. A tag that expires uncaptured reverts W to w_c. The agent
  observes its fraction of tagged axons, its oldest tag's age / T, and its pay since tagging minus its pay
  EMA at tagging. Cost: O(edits) per decision + O(tagged axons) per segment (a list of tagged axons).
* **Game "castes"** (explorer / consolidator; response-threshold division of labour, and birdsong LMAN -> RA
  learning, Fiete & Seung 2006; see _caste_*). Op SET_ROLE (MAPPO action, hidden agents): its scalar value v
  (in [-w_max, w_max]) picks the role: v > 0 explorer with amplitude a = caste_a_max * v / w_max, v <= 0 consolidator.
  An explorer adds its own noise xi = a * eps to its OUTPUT; eps ~ N(0, 1) is sampled and held for local_stride control
  steps (sample-and-hold; the explorer-driven input scatter is recomputed only when samples or weights change, over cached
  explorer axons; the held trace and pay sums are exact closed forms, O(explorers) per sample). Each step (every target gets
  w * xi). Hidden agents have no other injected noise in this game (hidden_noise is ignored; motors keep motor_noise).
  Every non-sensor neuron's post signal is the noise part of its drive: sum over explorer senders of w * xi (from the
  previous step's outputs, computed on the explorers' axons only) + its own injected drive noise (motors). Its
  edits are scored by this evidence as before (own edits x fresh evidence). Explorers: EDIT and SET_B are masked and
  SET_W only makes new axons (they explore, they do not tune). Explorer pay (fixed rule): with m a trace of its own
  eps and e = sum over the segment of dopamine x m, its pay per control step is a^2 (e^2 - v) / seg_steps, v its own
  running variance of e (the null expectation of e^2 when its noise does not move the reward; e is per unit
  amplitude, so the null does not change with a); energy cost explorer_cost * a^2 per control step.
* **Game "colonies"** (clonal colonies with policing; Michod & Roze, Ratnieks & Visscher 1989; see _colony_*). Each
  agent has a colony id (initially its own index: singletons). Op DIVIDE (hidden agent with a dormant neighbour place):
  a daughter is born there (the same birth as division by savings: weaker copies of the parent's out axons, a parent ->
  daughter axon) and keeps the parent's colony id. Pay pooling (fixed rule): each agent's own reward of the segment is
  the mean of its own credit and the credits of its axon neighbours (in or out, one hop, per axon) with the same colony
  id; computed once per segment from the raw credits (not iterated, nothing chained). Op POLICE (target: an incoming
  axon from a sender of another colony): cuts it (and blocks that sender's slot, as CUT), at police_cost. DIVIDE costs
  divide_cost. Simplification: no queen-chosen shared perturbation (too entangled with the latent edit).
* **Game "junctions"** (gap-junction ensembles; see _junc_*). Op JUNCTION (target: a near, live hidden candidate that also
  lists the agent) toggles the agent's own channel to it. One-sided: i and j are coupled if either holds a channel (counted
  once); the holder pays junction_cost per control step; at most junction_max partners each. Coupled HNs (fixed rules): output
  x_i += junction_g (mean of direct partners' x - x_i) each step (one hop, forward only); own noise = mean of own and direct
  partners' raw eps; own credit -> mean of own and direct partners' credits, once per segment from the raw credits. Op POLICE
  (target: a neighbour holding a channel to me) closes and blocks that channel, at police_cost.
* **Oscillator HNs** (neuron = "osc", osc_frac of hidden places; see _osc_*). th += dt (2 pi nu - kappa u sin th) + s_th eps,
  r += dt a (R - r) + s_r rho, x = r cos th (u: own drive). Op TUNE: Gaussian steps (dnu, dR, dkappa) x step sizes. Pay: own
  steps x fresh evidence z_nu = sum dop q_th, z_R = sum dop q_r, z_kappa = sum dop q_th (-u sin th) (q: own noise traces),
  each scaled by its running size. Post for axon credit: s_th eps (-kappa sin th) (osc_raw_trace: s_th eps).
  osc_frozen is a CONTROL (no TUNE / EDIT / SET_W / SET_B).
* **slow_obs**: own output minus its slow mean; tonic dopamine = slow G minus its decayed running max. O(N).
* **consolidate_choose**: with each tagging edit the agent picks the tag length from {2, 8, 32} segments (MAPPO categorical).
* **task csc** (Cued-Switching Cheetah; csc.py): 4 tasks (fwd, bwd, fwd 1.5 m/s, bwd 1.5 m/s), 4 one-hot cue sensors (21 sensors,
  scale 1, port kind 0.5); the task switches at segment boundaries (geometric intervals, mean csc_mean, min csc_min control
  steps); variant B shows the cue only for csc_cue_steps control steps after a switch. Logged: ret_fwd/bwd/f15/b15.
"""
from __future__ import annotations

import os
import time

import mujoco
import numpy as np
import torch

from . import fastk
from .config import ScaleEnvConfig
from .csc import CueSchedule, TaskReturns, csc_reward
from .ledger import LedgerMixin
from .env import (OP_APOPTOSE, OP_CAPTURE, OP_CONTEST, OP_CUT, OP_DIE, OP_DIVIDE, OP_EDIT, OP_JUNCTION, OP_NOOP, OP_POLICE, OP_SET_B,
                  OP_SET_ROLE, OP_SET_W, OP_TUNE, OP_TWIN, N_OPS, N_OPS_CLONAL, N_OPS_CONS, N_OPS_EXT, N_OPS_GAMES, N_OPS_TWINS,
                  ROLE_HID, ROLE_IN,
                  ROLE_OUT, GLOB_DIM, ScaleEnv)

FRAME_SKIP = 5
CTRL_COST = 0.1
RESET_NOISE = 0.1
N_OBS, N_ACT = 17, 6
N_CUE = 4                                                                  # task csc: one-hot cue sensors


def _model_path() -> str:
    import gymnasium
    return os.path.join(os.path.dirname(gymnasium.__file__), "envs", "mujoco", "assets", "half_cheetah.xml")


def _ports(device, csc: bool = False) -> torch.Tensor:
    """What each sensor / motor means: (part, side, kind). part: torso x / z / pitch = -1 / -2/3 / -1/3,
    thigh / shin / foot = 1/3 / 2/3 / 1; side: back -1, front +1, torso 0; kind: position -1,
    velocity +1, torque 0."""
    joints = [(1 / 3, -1), (2 / 3, -1), (1.0, -1), (1 / 3, 1), (2 / 3, 1), (1.0, 1)]
    pos = [(-2 / 3, 0), (-1 / 3, 0)] + joints                              # qpos[1:]: rootz, rooty, joints
    vel = [(-1.0, 0), (-2 / 3, 0), (-1 / 3, 0)] + joints                   # qvel: rootx, rootz, rooty, joints
    rows = [(p, s, -1.0) for p, s in pos] + [(p, s, 1.0) for p, s in vel] + [(p, s, 0.0) for p, s in joints]
    if csc:                                                                # cue sensors (after the body sensors): kind 0.5,
        cue = [(0.0, 1), (0.0, -1), (0.5, 1), (0.5, -1)]                   # part 0 run / 0.5 speed, side = direction
        rows = rows[:N_OBS] + [(p, s, 0.5) for p, s in cue] + rows[N_OBS:]
    return torch.tensor(rows, dtype=torch.float32, device=device)


class CheetahEnv(LedgerMixin, ScaleEnv):
    def __init__(self, cfg: ScaleEnvConfig, n_envs: int, device: torch.device, seed: int = 0):
        self.csc = cfg.task == "csc"
        if cfg.task not in ("cheetah", "csc"):
            raise ValueError(f"cheetah: unknown task {cfg.task}")
        S, M = N_OBS + (N_CUE if self.csc else 0), N_ACT
        assert cfg.n_sensors == S, f"cheetah: n_sensors must be {S}"
        assert cfg.n_agents >= S + M, "not enough agents for the sensors and motors"
        assert cfg.learn_steps == 0, "cheetah: no external learner"
        assert not cfg.grad_features, "cheetah: no backprop through the net (agents see local information only)"
        assert cfg.credit == "market"
        assert cfg.eval_every == 1, "cheetah: the net is run and scored every growth step"
        if cfg.money != "local":                                           # the pass-on market (paying suppliers hop by hop) is gone
            raise ValueError("cheetah: money must be 'local' (the pass-on market was removed: backprop-like credit)")
        if cfg.plast_mode == "elig":
            raise ValueError("cheetah: plast_mode 'elig' needed the removed market path")
        self.cfg, self.B, self.N, self.device = cfg, n_envs, cfg.n_agents, device
        self.S, self.M, self.K, self.T = S, M, cfg.k_near + cfg.k_far, cfg.growth_steps
        self.seg = cfg.seg_steps
        self.out_slice = slice(S, S + M)
        self.gen = torch.Generator(device=device)
        self.gen.manual_seed(seed)
        role = torch.full((self.N,), ROLE_HID, dtype=torch.long, device=device)
        role[:S] = ROLE_IN
        role[self.out_slice] = ROLE_OUT
        self.vp = cfg.value_port                                           # game B: value port (an output HN, no body part)
        self.n_vp = int(self.vp)
        if self.vp:
            assert cfg.n_agents > S + M, "value port: not enough agents"
            if cfg.dop_baseline != "td" or cfg.local_post != "noise" or cfg.game != "none" or cfg.neuron != "tanh" \
                    or cfg.eff_noise or cfg.task != "cheetah":
                raise ValueError("value port: needs dop_baseline td, local_post noise, game none, tanh neurons, no eff_noise")
            self.vp_idx = S + M
            role[self.vp_idx] = ROLE_OUT
        self.role = role
        self.role_oh = torch.nn.functional.one_hot(role, 3).float()
        self.is_input = role == ROLE_IN
        self._is_input_flat = self.is_input.repeat(n_envs)
        self.price_cap = cfg.price_max
        self.world = None
        port = torch.zeros(self.N, 3, device=device)
        port[: S + M] = _ports(device, self.csc)
        if self.vp:
            port[S + M, 2] = -0.5                                          # kind: value port
        self.port = port
        Mk, pf, gf = cfg.n_markers, 2 if cfg.path_features else 0, int(cfg.grad_features)
        self.own_dim = 3 + 3 + 2 + 4 + Mk + 2 + 2 + 2 + 1 + gf + pf + 2                 # + savings, plasticity
        self.cand_dim = 2 + 1 + 3 + 3 + 2 + 2 + 1 + 2 + 2 + 1 + 1 + 1 + Mk + gf + pf + 3   # + what the axon earned (all, dopamine), target alive
        if cfg.game not in ("none", "twins", "castes", "colonies", "junctions", "clonal", "trophic", "ledger"):
            raise ValueError(f"cheetah: unknown game {cfg.game}")
        self.castes, self.colonies = cfg.game == "castes", cfg.game == "colonies"
        self.games2 = self.castes or self.colonies                         # ops SET_ROLE, DIVIDE, POLICE (11..13)
        if self.castes and cfg.eff_noise:
            raise ValueError("game castes: post signal is the explorer-driven input (eff_noise not supported)")
        self.twins = cfg.game == "twins"
        if self.twins and cfg.w_delta <= 0:
            raise ValueError("game twins: needs w_delta > 0 (delta_k = w_delta * w_max * clip(f_k . z))")
        self.n_ops = N_OPS_TWINS if self.twins else N_OPS
        if self.twins:
            self.own_dim += 5                                              # in pair, active, time in window, pay trace, verdict
        self.cons = cfg.consolidate > 0
        if self.cons:
            self.n_ops = N_OPS_CONS                                        # ops 8, 9 (TWIN, APOPTOSE) masked without twins
            self.own_dim += 3                                              # fraction tagged, oldest tag age / T, pay change
        if self.games2:
            self.n_ops = N_OPS_GAMES                                       # ops 8..10 masked unless twins / consolidate
            self.own_dim += 4 if self.castes else 3                        # castes: role, amplitude, stimulus, explorer nbrs
        self.extra_agent_keys = ("police_mask",) if self.colonies else ()  # colonies: founder, colony nbrs, foreign inputs
        # game "junctions", oscillator HNs, slow observations, agent-chosen tag length (all off by default)
        self.junc = cfg.game == "junctions"
        if cfg.neuron not in ("tanh", "osc", "spike"):
            raise ValueError(f"cheetah: unknown neuron {cfg.neuron}")
        self.osc = cfg.neuron == "osc" and cfg.osc_frac > 0
        if self.osc and (cfg.local_post != "noise" or cfg.eff_noise or self.castes):
            raise ValueError("neuron osc: needs local_post noise (post = phase noise), no eff_noise, no castes")
        self.spike = cfg.neuron == "spike"                                 # metabolic stochastic-spiking HNs (spike.py)
        if self.spike and (cfg.local_post != "noise" or cfg.eff_noise or cfg.motor_noise_out or cfg.game != "none" or self.cons
                           or cfg.plast_rate > 0 or cfg.slow_obs or cfg.act_cost > 0 or self.vp):
            raise ValueError("neuron spike: needs local_post noise (post = s - p); not with eff_noise, motor_noise_out, games, "
                             "consolidate, plasticity, slow_obs, act_cost or value_port (yet)")
        if cfg.consolidate_choose and not self.cons:
            raise ValueError("consolidate_choose: needs consolidate > 0")
        self.cons_lens = (2, 8, 32) if cfg.consolidate_choose else ()
        self.n_extra = (3 if self.osc else 0) + (1 if self.cons_lens else 0)   # TUNE steps, tag choice (after the latent u)
        self.tune_cats = ()
        if self.spike:                                                     # TUNE: 3 Gaussian steps + burst, refractory choices
            self.n_extra += 5
            self.tune_cats = (3, 3)
        if self.junc or self.osc or self.spike:
            self.n_ops = N_OPS_EXT                                         # ops JUNCTION (14), TUNE (15)
            if self.junc:
                self.own_dim += 2                                          # junction degree, pay change from pooling
                self.extra_agent_keys = ("police_mask", "junc_mask", "junc_open")
            if self.osc:
                self.own_dim += 7                                          # is osc, nu, R, kappa, sin th, cos th, tune pay EMA
            if self.spike:
                self.own_dim += 9                                          # theta, log tau, log T, b, r, rate, s - p trace, burst in, tune pay
        if cfg.slow_obs:
            self.own_dim += 2                                              # own output - slow mean, tonic dopamine
        if self.osc:                                                       # which places are oscillators (fixed, hidden only)
            g = torch.Generator(device=device); g.manual_seed(seed + 11)
            r_ = torch.rand(self.N, generator=g, device=device)
            self.is_osc = (role == ROLE_HID) & (r_ < cfg.osc_frac)
            self.osc_c = torch.tensor([0.25, 0.1, 0.2], device=device)     # TUNE step sizes: dnu (Hz), dR, dkappa
        near = torch.zeros(self.K, dtype=torch.bool, device=device)
        near[1:cfg.k_near] = True
        self.near_slots = near                                             # junction candidates: near slots (physical contact)
        self._life_on = cfg.upkeep > 0 or self.twins or cfg.init_alive > 0   # alive / dormant places in use
        # latent edit factors in the candidate vector: [z_obs (tanh), own w / (value_scale w_max), target act mean, corr]
        self.fac_idx = [self.cand_dim - 3, 10, 16, 18]
        # game "clonal": clonal selection with frozen weights (ops NOOP, DIVIDE, DIE, CONTEST; no weight edits)
        self.clonal = cfg.game == "clonal"
        if self.clonal:
            if cfg.w_delta <= 0:
                raise ValueError("game clonal: needs w_delta > 0 (mutation / probation weight = w_delta * w_max * clip(f_k . z))")
            if self.cons or self.osc or cfg.consolidate_choose or cfg.plast_rate > 0:
                raise ValueError("game clonal: not with consolidate, osc or plasticity (weights are frozen)")
            if not (cfg.upkeep > 0 or cfg.init_alive > 0):
                raise ValueError("game clonal: needs dormant places (upkeep > 0 or init_alive > 0)")
            if cfg.clonal_death not in ("choose", "neglect"):
                raise ValueError("game clonal: clonal_death must be choose or neglect")
            if cfg.clonal_every < 1:
                raise ValueError("game clonal: clonal_every must be >= 1")
            if cfg.die_gift and cfg.clonal_death == "neglect":
                raise ValueError("game clonal: die_gift needs the DIE op (clonal_death choose)")
            self._life_on = True
            self.n_ops = N_OPS_CLONAL
            self.own_dim += 2                                              # tanh(L / w_ref), contests last segment
            self.cand_dim += 2                                             # target full, tanh(own e / w_ref)
            self.fac_idx = [self.cand_dim - 5, 10, 16, 18, self.cand_dim - 2, self.cand_dim - 1]
            self.extra_agent_keys = ("contest_mask",)
        # game "trophic": trophic economy (rent on useful inputs, upkeep, DIVIDE into twins, death by bankruptcy)
        self.tgame = cfg.game == "trophic"
        if self.tgame:
            if cfg.w_delta <= 0:
                raise ValueError("game trophic: needs w_delta > 0 (edits and the DIVIDE split delta = w_delta * w_max * clip(f_k . z))")
            if self.cons or self.osc or cfg.consolidate_choose or cfg.plast_rate > 0 or cfg.slow_obs:
                raise ValueError("game trophic: not with consolidate, osc, plasticity or slow_obs")
            if cfg.init_alive <= 0 or cfg.upkeep > 0:
                raise ValueError("game trophic: needs dormant places (--max-agents) and its own upkeep (no --upkeep)")
            if not cfg.edit_all:
                raise ValueError("game trophic: needs edit_all (op EDIT)")
            self._life_on = True
            self.n_ops = N_OPS_GAMES                                       # DIVIDE = 12; PRUNE, PRICE, PLAST, 8..11, 13 masked
            self.own_dim += 5                                              # bank, income EMA, trend, age, mean target stock
            self.cand_dim += 2                                             # target stock, own share of the target's budget
            self.fac_idx = [self.cand_dim - 5, 10, 16, 18, self.cand_dim - 2, self.cand_dim - 1]
        # game "ledger": ledger lineages (ledger.py): trials, private ledger, KEEP+-/REVERT/EXTEND/DIVIDE, bankruptcy
        self.lgame = cfg.game == "ledger"
        if self.lgame:
            self._led_check()
        self.alpha = torch.full((n_envs,), cfg.alpha, device=device)
        self.glob_dim = GLOB_DIM
        # bodies
        self.mj = mujoco.MjModel.from_xml_path(_model_path())
        self.data = [mujoco.MjData(self.mj) for _ in range(n_envs)]
        self.dt = self.mj.opt.timestep * FRAME_SKIP
        self.rng = np.random.default_rng(seed)
        osc_ = self._obs_scale()
        if self.csc:                                                       # cue sensors: scale 1; their own schedule rng
            osc_ = np.concatenate([osc_, np.ones(N_CUE)])
            self.cue = CueSchedule(n_envs, np.random.default_rng(seed + 101), cfg.csc_variant, cfg.csc_mean, cfg.csc_min,
                                   cfg.csc_cue_steps)
            self.csc_k = 0                                                 # control steps (segment boundaries: multiples of seg)
            self.csc_cur, self.csc_done = TaskReturns(), TaskReturns()
        self.obs_scale = torch.as_tensor(osc_, dtype=torch.float32, device=device)
        self.x = torch.zeros(n_envs, self.N, device=device)                # network state (carried across segments)
        ns = torch.zeros(self.N, device=device)
        ns[self.out_slice] = cfg.motor_noise
        ns[S + M:] = 0.0 if self.castes else cfg.hidden_noise              # castes: hidden noise only from explorers
        if self.spike:                                                     # spiking HNs: no injected hidden noise (eps = s - p)
            ns[S + M:] = 0.0
        if self.vp:
            ns[self.vp_idx] = cfg.motor_noise                              # the value port explores like a motor
        if cfg.snr_holders > 0 and cfg.snr_lic_amp > 0:                    # LICENCE pre-check CONTROL: only P licensed hidden
            gh = torch.Generator(device=device); gh.manual_seed(12345)     # HNs perturb, at a large amplitude
            H0 = S + M
            self._hold_idx = H0 + torch.randperm(self.N - H0, generator=gh)[:cfg.snr_holders].to(device)
            ns[H0:] = 0.0
            ns[self._hold_idx] = cfg.snr_lic_amp
        self.noise_scale = ns                                              # each neuron's own noise
        if self.spike:
            from .spike import SpikeNet
            self._spk = SpikeNet(self)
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
        self.vp_prev = None                                                # value port: no TD error across a body reset
        self.ep_ret = torch.zeros(self.B, device=self.device)               # summed task reward (the usual return)
        if self.csc:
            self.csc_cur = TaskReturns()
            self.cue.new_body()                                            # the net state was cleared: cue on again (B)

    def _reset_bodies(self, layout_seed=None):
        self._new_bodies(layout_seed)
        self.ep_sum = torch.zeros(self.B, device=self.device)               # summed G of the episode's segments
        self.ep_n = 0
        self.done_rets = []                                                # returns of the bodies' finished episodes
        if self.csc:
            self.csc_done = TaskReturns()
        self.phi_G = torch.zeros(self.B, device=self.device)
        self.phi_own = torch.zeros(self.B, self.N, device=self.device)

    def _obs(self):
        o = np.stack([np.concatenate([d.qpos[1:], d.qvel]) for d in self.data])
        if self.csc:
            o = np.concatenate([o, self.cue.cue()], -1)
        return torch.tanh(torch.as_tensor(o, dtype=torch.float32, device=self.device) / self.obs_scale)

    def _act(self, u):
        """Apply torques u (B, M), advance every body one control step; returns the rewards (B,)."""
        u = u.detach().cpu().numpy().astype(np.float64)
        r = np.empty(self.B)
        if self.csc:                                                       # CSC: the current task's reward, then the schedule
            for b, d in enumerate(self.data):
                x0 = d.qpos[0]
                d.ctrl[:] = u[b]
                mujoco.mj_step(self.mj, d, FRAME_SKIP)
                r[b] = (d.qpos[0] - x0) / self.dt
            task = self.cue.task.copy()
            r = csc_reward(task, r, u)
            self.csc_cur.add(task, r)
            self.cue.tick()
            self.csc_k += 1
            if self.csc_k % self.seg == 0:                                 # a segment boundary: due switches happen
                self.cue.boundary()
            return torch.as_tensor(r, dtype=torch.float32, device=self.device)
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
            if self.csc:
                self.csc_done = TaskReturns()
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
        self.vp_prev, self.vp_ema, self.vp_buf, self.vp_ev = None, None, None, {}   # value port: last (V, r), EMA delta^2
        self.axon_earn = torch.zeros(B, N, self.K, device=dev)             # per axon: payments received last segment
        self.earn_avg = torch.zeros(B, N, self.K, device=dev)              # per axon: their slow average (observed)
        self.earn_avg_d = torch.zeros(B, N, self.K, device=dev)            # ... of the dopamine channel
        # life: hidden agents live on savings; a fraction start dormant (a pool of free places for births)
        cfg = self.cfg
        self.alive = torch.ones(B, N, dtype=torch.bool, device=dev)
        self.bank = torch.zeros(B, N, device=dev)
        self.births = self.deaths = 0
        hid = torch.zeros(N, dtype=torch.bool, device=dev)
        hid[self.S + self.M + self.n_vp:] = True
        if cfg.upkeep > 0:
            dormant = hid & (torch.rand(B, N, generator=self.gen, device=dev) >= cfg.alive_frac)
            self._kill(dormant)
            self.bank = torch.where(self.alive & hid, cfg.bank_init, 0.0)
        if cfg.init_alive > 0:                                             # preallocated slots: the first init_alive live,
            self._kill(hid & (torch.arange(N, device=dev) >= cfg.init_alive)[None])   # the rest are places for births
        if self.clonal:                                                    # clonal: L, contests in transit, counters
            self.bank = torch.where(self.alive & hid, cfg.bank_init, 0.0)
            self.cl_L = torch.zeros(B, N, device=dev)                      # own e (w zn over own axons), slow average
            self.cl_pr = torch.zeros(B, N, device=dev)                     # contests I was in last segment (either side)
            self.pr_ch = torch.zeros(0, dtype=torch.long, device=dev)      # flat slots: challenger axons on probation
            self.pr_inc = torch.zeros(0, dtype=torch.long, device=dev)     # ... and their incumbents
            self.n_contest = self.n_won = self.n_lost = self.n_cdiv = self.n_die = 0
            self._cl_dsum = torch.zeros(B, device=dev)                     # trophic: dopamine summed over the segment(s)
            self._cl_seg = 0                                               # segments since reset (clonal_every)
            self._cl_pay = torch.zeros(B, N, device=dev)                   # income per agent per step, last recompute
        if self.tgame:                                                     # trophic: banks, stocks, income averages, age
            T = cfg.tr_T
            keep = self.E & (torch.cumsum(self.E.long(), -1) <= cfg.max_out)   # initial wiring (to live targets) within
            self.E, self.W = keep, self.W * keep                           # max_out: overgrow with init_out, keep the first
            self.E_ver += 1
            self.bank = torch.where(self.alive & hid, cfg.tr_bank0 * T, 0.0)
            self.tr_S = torch.zeros(B, N, device=dev)                      # demand stock (capped state variable)
            self.tr_inc_s = torch.zeros(B, N, device=dev)                  # own income per step: slow / fast average
            self.tr_inc_f = torch.zeros(B, N, device=dev)
            self.tr_age = torch.zeros(B, N, device=dev)                    # segments since birth
            self.tr_mts = torch.zeros(B, N, device=dev)                    # mean stock / cap of own out targets
            self.tr_fee = torch.zeros(B, N, device=dev)                    # DIVIDE fees paid since the last segment (reward)
            self.tr_born = torch.zeros(B, N, dtype=torch.bool, device=dev)  # born since the last wake (a local event)
            self.tr_share = torch.zeros(B * N * self.K, device=dev)        # per own axon: share of the target's budget
            self._tr_lv = torch.zeros(0, dtype=torch.long, device=dev)     # the axons whose share is set
            self.tr_claim = 0.0
            self.n_tdiv = self.n_tdeath = 0
            self.tr_wk = [0, 0, 0, 0, 0, 0]                               # wakes by cause: income, axon lost, bank, born, dop, chance
            self._tev = None
        if self.lgame:                                                     # ledger: trials, ledgers, gains, savings
            self._led_init()
        # twins game: per agent its sibling (-1: none), role (0 parent, 1 daughter: who is active first), control
        # steps since the pair formed, dopamine summed over its own active steps and their count, verdict reached
        self.tw_sib = torch.full((B, N), -1, dtype=torch.long, device=dev)
        self.tw_role = torch.zeros(B, N, dtype=torch.long, device=dev)
        self.tw_t = torch.zeros(B, N, dtype=torch.long, device=dev)
        self.tw_dsum = torch.zeros(B, N, device=dev)
        self.tw_n = torch.zeros(B, N, device=dev)
        self.tw_verdict = torch.zeros(B, N, dtype=torch.bool, device=dev)
        self.tw_trace = torch.zeros(B, N, device=dev)                      # own pay so far (observed), final at the verdict
        self.twin_births = self.apoptoses = 0
        if self.castes:                                                    # castes: everyone starts a consolidator
            self.explorer = torch.zeros(B, N, dtype=torch.bool, device=dev)
            self.amp = torch.zeros(B, N, device=dev)
            self.xi_last = torch.zeros(B * N, device=dev)                  # explorers' output noise of the last step
            self.ex_m = torch.zeros(B * N, device=dev)                     # own trace of eps (xi / a), at the last flush
            self.eps_h = torch.zeros(B * N, device=dev)                    # own held noise sample (sample-and-hold)
            self.a_last = torch.zeros(B * N, device=dev)
            self.ex_clock = 0
            self.ex_mu = torch.zeros(B, N, device=dev)                     # running mean / variance of own e
            self.ex_var = torch.zeros(B, N, device=dev)
            self.ex_n = torch.zeros(B, N, device=dev)                      # explorer segments seen
            self.ex_pay = torch.zeros(B, N, device=dev)
            self.stim = torch.zeros(B, N, device=dev)                      # mean square of own post signal (last segment)
        if self.colonies:                                                  # colonies: singletons
            self.colony = torch.arange(N, device=dev)[None].repeat(B, 1)
            self.game_cost = torch.zeros(B, N, device=dev)                 # POLICE / DIVIDE costs due next segment
            self.n_police = self.n_divide = 0
        if self.cons:                                                      # tagging and capture: the initial weights are consolidated
            self.Wc = self.W.clone()
            self.tag_start = torch.full((B * N * self.K,), -1, dtype=torch.long, device=dev)   # segment of the tag, -1: none
            self.tag_in = torch.zeros(B * N * self.K, dtype=torch.bool, device=dev)           # in the list
            self.tag_list = torch.zeros(0, dtype=torch.long, device=dev)   # flat indices of tagged axons
            self.cons_clock = 0
            self.pay_ema = torch.zeros(B * N, device=dev)                  # own pay (credit - cost), slow average
            self.pay_snap = torch.zeros(B * N, device=dev)                 # ... at the last tagging
            self.pay_since = torch.zeros(B * N, device=dev)                # own pay summed since the last tagging
            self.pay_n = torch.zeros(B * N, device=dev)
            self.n_captures = self.n_reverts = self.n_tags = 0
            if self.cons_lens:                                             # per tagged axon: its chosen tag length
                self.tag_len = torch.full((B * N * self.K,), cfg.consolidate, dtype=torch.long, device=dev)
                self.n_len = [0] * len(self.cons_lens)                     # tags made with each length
        if self.junc:                                                      # no channels at the start
            self.jopen = torch.zeros(B, N, self.K, dtype=torch.bool, device=dev)   # dense lookup, changed in place only
            self.jlist = torch.zeros(0, dtype=torch.long, device=dev)      # flat slots of the open channels (sparse list)
            self.jblock = torch.zeros(B, N, self.K, dtype=torch.bool, device=dev)
            self.j_gain = torch.zeros(B, N, device=dev)                    # pooled minus raw credit (observed)
            self.game_cost = torch.zeros(B, N, device=dev)
            self.n_police = self.n_jopen = self.n_jclose = 0
            self._junc_edges()
        if self.osc:                                                       # random oscillators (also the frozen CONTROL)
            g = self.gen
            self.nu = 0.5 + 3.5 * torch.rand(B, N, generator=g, device=dev)
            self.R = torch.full((B, N), 0.5, device=dev)
            self.kappa = torch.ones(B, N, device=dev)
            self.th = 2 * np.pi * torch.rand(B, N, generator=g, device=dev)
            self.r = self.R.clone()
            self.q_th = torch.zeros(B * N, device=dev)                     # own phase-noise / amplitude-noise traces
            self.q_r = torch.zeros(B * N, device=dev)
            self.z_sq = torch.full((B, N, 3), 1e-8, device=dev)            # running size of own evidence (z_nu, z_R, z_kappa)
            self.tune_acc = torch.zeros(B, N, 3, device=dev)               # own TUNE steps (in units of the step size) to score
            self.tune_ema = torch.zeros(B, N, device=dev)                  # own TUNE pay, slow average (observed)
        if self.spike:                                                     # per-HN parameters and membrane state
            self._spk.init_state(self.gen)
        if cfg.slow_obs:
            self.x_slow = torch.zeros(B * N, device=dev)                   # own output, slow mean
            self.G_slow = None                                             # per env: slow G and its decayed running max
            self.G_max = None

    # ------------------------------------------------------------------ tagging and capture (consolidate > 0)
    def _cons_tag(self, f, start=None, snap=True, length=None):
        """Tag the axons at flat indices f (start: their tag segments, default now); snapshot the owners' pay
        (snap: the owners chose the edit). consolidate_choose: length (per f) the tag lengths, default each owner's
        choice with this decision (cons_lens[choice])."""
        if f.numel() == 0:
            return
        if self.cons_lens:
            if length is None:
                ch = getattr(self, "_cons_choice", None)
                lens = torch.as_tensor(self.cons_lens, device=self.device)
                length = lens[ch.reshape(-1)[f // self.K]] if ch is not None else torch.full_like(f, self.cfg.consolidate)
            for i, L in enumerate(self.cons_lens):
                self.n_len[i] += int((length == L).sum())
        if start is None:
            if self.cons_lens:
                f, inv = f.unique(return_inverse=True)
                length = torch.empty_like(f).scatter_(0, inv, length)
            else:
                f = f.unique()
        else:
            f, inv = f.unique(return_inverse=True)
            start = torch.empty_like(f).scatter_(0, inv, start)
            if self.cons_lens:
                length = torch.empty_like(f).scatter_(0, inv, length)
        if self.cons_lens:
            self.tag_len[f] = length
        self.tag_start[f] = self.cons_clock if start is None else start
        new = f[~self.tag_in[f]]
        self.tag_in[new] = True
        self.tag_list = torch.cat([self.tag_list, new])
        if snap:
            own = f // self.K
            self.pay_snap[own] = self.pay_ema[own]
            self.pay_since[own] = 0.0
            self.pay_n[own] = 0.0
        self.n_tags += int(f.numel())

    def _post_edit(self, op, W_before, E_old):
        """Tagging and capture, once per decision step (before the segment runs). The edits are already in W
        (and in _dW_acc, the edit scored by the agent's own credit). All on the tagged-axon list and the edit
        deciders' rows: O(tagged + deciders x K), no dense pass over the net."""
        if self.spike and getattr(self._spk, "sdW", None) is not None:      # spiking HNs: own edits, deciders' rows only
            self._spk.post_edit(self, op, W_before)
        if not self.cons or getattr(self, "tag_start", None) is None:
            return
        cfg, B, N, K, dev = self.cfg, self.B, self.N, self.K, self.device
        t0 = time.perf_counter()
        T, BN = cfg.consolidate, B * N
        # 1) own pay of the last segment: slow average; summed since tagging (agents with tags)
        r = (self.credit - self.cost).reshape(-1)
        self.pay_ema = self.pay_ema + cfg.earn_rate * (r - self.pay_ema)
        lst = self.tag_list
        has = torch.zeros(BN, dtype=torch.bool, device=dev)
        has[lst // K] = True
        self.pay_since = self.pay_since + r * has
        self.pay_n = self.pay_n + has.float()
        # 2) tags of axons that no longer exist (pruned, cut, owner or target died) or were cleared go
        ok = self.E.reshape(-1)[lst] & (self.tag_start[lst] >= 0)
        gone = lst[~ok]
        self.tag_start[gone], self.tag_in[gone] = -1, False
        lst = lst[ok]
        n0 = lst.numel()
        Wf = self.W.reshape(-1).clone()
        Wcf = self.Wc.view(-1)
        # 3) CAPTURE: w_c = W for the agent's tagged axons; tags cleared
        cap = (op.reshape(-1) == OP_CAPTURE)[lst // K]
        fc = lst[cap]
        Wcf[fc] = Wf[fc]
        self.tag_start[fc], self.tag_in[fc] = -1, False
        lst = lst[~cap]
        self.n_captures += int(fc.numel())
        self.tag_list = lst
        # 4) new tags: the axons the edit deciders changed (SET_W, EDIT); a new axon's w_c is 0
        dec = ((op == OP_SET_W) | (op == OP_EDIT)).reshape(-1).nonzero().squeeze(1)
        nd = dec.numel()
        if nd:
            rows = (dec[:, None] * K + torch.arange(K, device=dev)).reshape(-1)
            ch = rows[(Wf[rows] != W_before.reshape(-1)[rows]) & self.E.reshape(-1)[rows]]
            Wcf[ch] = torch.where(E_old.reshape(-1)[ch], Wcf[ch], 0.0)
            self._cons_tag(ch)
            n_ch = ch.numel()
        else:
            n_ch = 0
        # 5) expiry: uncaptured tags T segments old revert W to w_c
        lst = self.tag_list
        ex = (self.cons_clock - self.tag_start[lst]) >= (self.tag_len[lst] if self.cons_lens else T)
        fe = lst[ex]
        Wf[fe] = Wcf[fe]
        self.tag_start[fe], self.tag_in[fe] = -1, False
        self.tag_list = lst[~ex]
        self.n_reverts += int(fe.numel())
        self.W = Wf.view(B, N, K)
        self.cons_clock += 1
        if cfg.timing:
            self.tm["cons"] += time.perf_counter() - t0
            # pay average and sums O(N); list check (exists, capture, age) O(tagged); deciders' rows compare O(dec K);
            # copies on capture / revert / tag
            self.op_count["cons"] += 6 * BN + 6 * n0 + 3 * nd * K + 2 * (fc.numel() + fe.numel()) + 4 * n_ch

    def _cons_obs(self):
        """(B,N,3): own fraction of tagged axons, oldest tag age / T, tanh(pay since tagging - pay EMA at tagging)."""
        B, N, K, dev = self.B, self.N, self.K, self.device
        if getattr(self, "tag_start", None) is None:
            return torch.zeros(B, N, 3, device=dev)
        lst = self.tag_list
        lst = lst[(self.tag_start[lst] >= 0) & self.E.reshape(-1)[lst]]
        own = lst // K
        n = torch.zeros(B * N, device=dev).index_add(0, own, torch.ones(own.shape[0], device=dev))
        age = (self.cons_clock - self.tag_start[lst]).float()
        if self.cons_lens:                                                 # chosen lengths: age as a fraction of own length
            age = age / self.tag_len[lst].float()
        old = torch.zeros(B * N, device=dev).scatter_reduce(0, own, age, "amax", include_self=True)
        frac = n.view(B, N) / self.E.sum(-1).clamp(min=1)
        gs = self.cfg.grad_scale
        dpay = torch.where(n > 0, self.pay_since / self.pay_n.clamp(min=1) - self.pay_snap, 0.0).view(B, N)
        return torch.stack([frac.clamp(max=1), (old.view(B, N) / (1 if self.cons_lens else self.cfg.consolidate)).clamp(max=1),
                            torch.tanh(gs * N / 16 * dpay)], -1)

    def _evaluate(self, final: bool = False, rewards: bool = True):
        """Run the next segment of the body on the current net, paying agents as it runs; set G,
        each agent's income and the activity features.

        Payments are strictly local (no backward pass, nothing passed between neurons): see _local_credit."""
        if self.spike:                                                     # spiking HNs: event-driven segment (spike.py)
            return self._spk.segment(self, final, rewards)
        cfg, B, N, S, M = self.cfg, self.B, self.N, self.S, self.M
        if self.t == 0 and self.age == 0:
            self._hebb_init()
        tm = self.tm if cfg.timing else None
        clk = time.perf_counter
        ta0 = clk()
        fast = self._fast_ok()                                         # (engineering: same numbers, fewer passes)
        bias = self.bias
        bf = bias.reshape(-1)
        x = self.x
        xa_l, us, rs = [], [], []
        self._local_init_check()
        if cfg.local_trace_reset:                                      # fresh, independent evidence each segment
            self.lq = torch.zeros_like(self.lq); self.lp = torch.zeros_like(self.lp)
        zb_acc = torch.zeros(B * N, device=self.device)
        if fast:                                                       # the forward matrix, kept in place: only the rows
            Mw = self._fast_forward()                                  # the decisions changed are touched
            live = src = dst = wf = crow_s = Ms = None
            A = self._fcsr.A
        else:
            Mw, live, src, dst, wf, crow_s, Ms = self._slow_structs()
            A = live.shape[0]
        if tm is not None:
            tm["apply"] += clk() - ta0                                 # (the decisions' changes reach the forward matrix)
        P_s, Q_s, Qv_s, vp_l = [], [], [], []                          # sampled pre / dopamine x post / value x post
        noise_post = cfg.local_post == "noise"
        hfast = fast and noise_post and not self.osc and not self.castes and self.device.type == "cpu"
        if hfast:                                                          # (in place below: own copies)
            self.lq, self.lp, dlq_buf = self.lq.clone(), self.lp.clone(), torch.empty(B * N)
        BN = B * N
        if tm is not None:                                             # analytic op counts (multiply-adds count 2)
            ops = self.op_count
            ops["fwd"] += self.seg * (2 * A + 3 * BN)                  # gather x w, scatter-add, bias, tanh
            ops["hebb"] += self.seg * ((6 if noise_post else 9) * BN + 2 * BN) \
                + len(range(0, self.seg, cfg.local_stride)) * 4 * A    # noise, traces, bias stat; sampled synapse stat
            if self.vp:                                                # value port: V, TD error, EMA (O(B) per step);
                ops["hebb"] += self.seg * 12 * B + len(range(0, self.seg, cfg.local_stride)) * (BN + 2 * A)   # z_v samples
        tw_on = self.twins and bool((self.tw_sib >= 0).any())             # twins: turn-taking and pair pay sums, O(N)/step
        if tw_on:
            in_pair, tw_k = self.tw_sib >= 0, cfg.twin_period
            if tm is not None:
                ops["twins"] += self.seg * 8 * BN                          # turn (div, mod, compare), gate x and noise, sums
        junc_on = self.junc and getattr(self, "jopen", None) is not None
        if junc_on:                                                        # junctions fixed within a segment
            te0 = clk()
            if getattr(self, "_j_dirty", True):                            # channels changed since the last build
                self._junc_edges()
            junc_on = self._jn > 0
            if tm is not None:
                J = self._jn
                if junc_on:                                                # mixing activity: forward (electrical synapses);
                    ops["fwd"] += self.seg * (4 * J + 5 * BN)              # sharing noise: the game (edges: _junc_edges)
                    ops["ext"] += self.seg * (4 * J + 3 * BN)
                tm["ext"] += clk() - te0
        osc_on = self.osc and getattr(self, "nu", None) is not None
        if osc_on:
            oscm = self.is_osc[None].expand(B, N)
            oscf = oscm.reshape(-1).float()
            z_osc = torch.zeros(B * N, 3, device=self.device)              # this segment's evidence z_nu, z_R, z_kappa
            if cfg.local_trace_reset:
                self.q_th, self.q_r = torch.zeros_like(self.q_th), torch.zeros_like(self.q_r)
            if tm is not None:
                n_o = B * int(self.is_osc.sum())
                ops["fwd"] += self.seg * 20 * n_o                          # phase / amplitude update, sin, cos, r cos th
                ops["ext"] += self.seg * 14 * n_o + 30 * n_o               # traces, evidence; pay once per segment
        slow_on = cfg.slow_obs and getattr(self, "x_slow", None) is not None
        lg_on = self.lgame
        if lg_on:
            led_D = torch.zeros(B, device=self.device)
            if tm is not None:                                             # gain x output (all HNs), dopamine sum; LMS dopamine
                ops["ledger"] += self.seg * (BN + B)
                ops["dop"] += self.seg * B * (6 * (S + 1) + 4)
        if slow_on and tm is not None:
            ops["ext"] += self.seg * 3 * BN
        if self.castes:                                                    # explorers (roles fixed within a segment)
            tg0 = clk()
            ex = self.explorer & self.alive
            a_ex = (self.amp * ex).reshape(-1)
            exf = ex.reshape(-1).float()
            c = getattr(self, "_ex_cache", None)                           # the explorers' existing axons (index into live):
            if c is None or c[0] != self.E_ver or getattr(self, "_ex_full", False):   # wiring changed: rebuilt
                sel = ex.reshape(-1)[src].nonzero().squeeze(1)
                self._ex_cache = (self.E_ver, ex, sel, src[sel], dst[sel])
                if tm is not None:
                    ops["games"] += 2 * A + 2 * sel.numel()                # gather role per axon, select; src, dst
            elif not torch.equal(c[1], ex):                                # roles changed: drop leavers, add joiners' rows
                _, ex0, sel, src_e, dst_e = c
                leave, join = (ex0 & ~ex).reshape(-1), (ex & ~ex0).reshape(-1)
                keep = ~leave[src_e]
                sel, src_e, dst_e = sel[keep], src_e[keep], dst_e[keep]
                jr = join.nonzero().squeeze(1)
                add = self._row_axons(live, jr)
                self._ex_cache = (self.E_ver, ex, torch.cat([sel, add]), torch.cat([src_e, src[add]]), torch.cat([dst_e, dst[add]]))
                if tm is not None:
                    ops["games"] += 2 * BN + 2 * sel.numel() + 2 * jr.numel() * int(np.log2(max(A, 2))) + 3 * add.numel()
            _, _, sel, src_e, dst_e = self._ex_cache
            w_e = wf[sel]
            ch_rows = (a_ex != self.a_last).nonzero().squeeze(1)           # roles / amplitudes changed (few)
            if tm is not None:
                ops["games"] += 2 * BN + sel.numel()                       # role compare, weight gather
            ex_e = torch.zeros(B * N, device=self.device)
            stim = torch.zeros(B * N, device=self.device)
            ld_c = cfg.local_trace_decay or cfg.trace_decay
            exi = ex.reshape(-1).nonzero().squeeze(1)                      # explorers only (traces, pay sums)
            dop_i = exi // N
            self.ex_m = self.ex_m * exf                                    # a former explorer's trace is gone
            hold = max(1, cfg.local_stride)                                # sample-and-hold: a new eps every hold steps, drawn
            xi = a_ex * self.eps_h                                         # at the last step of each hold (clock % hold == hold-1)
            amp_ch = ch_rows.numel() > 0                                   # a role changed: the targets see it from step 1
            self.a_last = a_ex
            S1, S2, nj = torch.zeros(B, device=self.device), torch.zeros(B, device=self.device), 0
            n_ex, n_samp, n_scat = exi.numel(), 0, 0
            if tm is not None:
                tm["games"] += clk() - tg0
        for step_i in range(self.seg):
            t0 = clk() if tm is not None else 0.0
            s = self._s_next if getattr(self, "_s_next", None) is not None else self._obs()
            xh = torch.cat([s, x[:, S:]], -1)
            pre = torch.mv(Mw, xh.reshape(-1)) + bf                    # sum over own existing incoming axons
            drive = pre.view(B, N)                                     # (pre is fresh: no copy)
            if tm is not None:
                t1 = clk(); tm["fwd"] += t1 - t0
            eps0 = torch.randn(B, N, generator=self.gen, device=self.device)
            if cfg.snr_groups > 0:                                         # SNRDIAG-G CONTROL: hidden noise shared per group
                H0 = S + self.M
                gid = (torch.arange(N - H0, device=self.device) * cfg.snr_groups) // (N - H0)
                eps0 = torch.cat([eps0[:, :H0], eps0[:, H0:H0 + cfg.snr_groups][:, gid]], -1)
            if junc_on:                                                    # shared noise: mean of own and partners' raw eps
                eps0 = self._junc_mix(eps0)
            noise = eps0 * self.noise_scale
            clean = torch.tanh(drive) if cfg.motor_noise_out or cfg.eff_noise else None
            u_in = drive
            drive = drive + noise                                          # noisy neurons: motors make the body explore
            x = torch.cat([s, torch.tanh(drive)[:, S:]], -1)
            if lg_on:                                                      # ledger: own output gain (sensors: 1)
                x = x * self.gain
            if osc_on:                                                     # oscillators: x = r cos th (own phase noise)
                te0 = clk()
                x, post_osc = self._osc_forward(u_in, noise, x, oscm)
                if tm is not None:
                    tm["ext"] += clk() - te0
            if junc_on:                                                    # gap junctions: one hop of activity per step
                te0 = clk()
                xf_ = x.reshape(-1)
                ms = torch.zeros_like(xf_).index_add_(0, self._jA, xf_[self._jB]).index_add_(0, self._jB, xf_[self._jA])
                dg = self._jdeg
                x = torch.where(dg > 0, xf_ + cfg.junction_g * (ms / dg.clamp(min=1) - xf_), xf_).view(B, N)
                if tm is not None:
                    tm["ext"] += clk() - te0
            if cfg.motor_noise_out:                                        # muscle noise: on the torque, not the drive, so a
                xm = (clean + noise)[:, self.out_slice].clamp(-1, 1)       # pinned motor's noise still moves it (inward)
                x = torch.cat([x[:, :S], xm, x[:, S + self.M:]], -1)
            if cfg.eff_noise:                                              # what each neuron is paid on: how much its own
                noise = torch.tanh(drive) - clean                          # output actually wobbled (0 when saturated)
            if tw_on:                                                      # the inactive twin outputs 0 (its noise has no effect)
                ttw = clk()
                tw_act = in_pair & ((self.tw_t // tw_k) % 2 == self.tw_role)
                g_tw = (~in_pair | tw_act).float()
                x, noise = x * g_tw, noise * g_tw
                if tm is not None:
                    tm["twins"] += clk() - ttw
            if self.castes:                                                # explorers: own held noise on the output
                tg0 = clk()
                if step_i == 0 or self._xi_changed or getattr(self, "_ex_full", False):   # explorer-driven input: when it changes
                    ncomp = torch.zeros(B * N, device=self.device).index_add(0, dst_e, self.xi_last[src_e] * w_e)
                    n_scat += 1
                    xi0 = self.xi_last
                elif step_i == 1 and amp_ch:                               # changed roles: correct their axons only
                    ca = self._row_axons(live, ch_rows)
                    ncomp = ncomp.index_add(0, dst[ca], (self.xi_last - xi0)[src[ca]] * wf[ca])
                    if tm is not None:
                        ops["games"] += 5 * ca.numel() + 2 * ch_rows.numel() * int(np.log2(max(A, 2)))
                new_s = self.ex_clock % hold == hold - 1
                if new_s:                                                  # a new sample, held for hold control steps
                    ex_e = self._ex_flush(ex_e, exi, dop_i, S1, S2, nj, ld_c)
                    S1, S2, nj = torch.zeros_like(S1), torch.zeros_like(S2), 0
                    self.eps_h = torch.randn(B * N, generator=self.gen, device=self.device)
                    xi = a_ex * self.eps_h
                    n_samp += 1
                self.ex_clock += 1
                xf_ = x.reshape(-1).clone()                                # held noise on the explorers' outputs only
                xf_[exi] += xi[exi]
                x = xf_.view(B, N)
                self._xi_changed = new_s
                self.xi_last = xi                                          # (reaches the targets' drive next step)
                if tm is not None:
                    tm["games"] += clk() - tg0
            u = x[:, self.out_slice]
            if lg_on:                                                      # torque limit (a motor's gain may exceed 1)
                u = u.clamp(-1, 1)
            if cfg.snr_holders > 0 and cfg.snr_lic_amp <= 0:               # ENDPLATE pre-check CONTROL: holders -> own motor
                if getattr(self, "_hold_idx", None) is None:
                    gh = torch.Generator(device=self.device); gh.manual_seed(12345)
                    H0 = S + self.M
                    self._hold_idx = H0 + torch.randperm(N - H0, generator=gh)[:cfg.snr_holders].to(self.device)
                    self._hold_mot = torch.randint(0, self.M, (cfg.snr_holders,), generator=gh).to(self.device)
                u = (u + cfg.snr_holder_g * torch.zeros_like(u).index_add_(1, self._hold_mot, x[:, self._hold_idx])).clamp(-1, 1)
            if tm is not None:
                t2 = clk(); tm["fwd_noise"] += t2 - t1                     # tanh (forward) + own noise (Hebbian side)
            r = self._act(u)
            # ---- local payments
            xf = x.reshape(-1)
            if self.r_base is None:
                self.r_base = r.clone()
            if getattr(self, "rec", None) is not None:                     # RESERVOIR pre-check CONTROL: record states
                self._rec_t = getattr(self, "_rec_t", 0) + 1
                if self._rec_t % 5 == 0:
                    self.rec.append((x.half().clone(), r.clone(), s.clone()))
            self._s_next = self._obs()                                     # the body state after the action
            if cfg.dop_baseline == "td":                                   # dopamine = TD error of a value predicted from the
                one = torch.ones(B, 1, device=self.device)                 # body state (delta rule; part of the global signal)
                phi, phi2 = torch.cat([s, one], -1), torch.cat([self._s_next, one], -1)
                vl_s = (self.v_pred * phi).sum(-1)
                dop = r + cfg.td_gamma * (self.v_pred * phi2).sum(-1) - vl_s
                self.v_pred = self.v_pred + cfg.lms_rate * dop[:, None] * phi / phi.pow(2).sum(-1, keepdim=True)
                if self.vp:                                                # value port: V = mix V_lin + V_port; the port's
                    dop, g_v = self._vp_td(vl_s, x[:, self.vp_idx], r)     # V(s_t) is known after step t's forward, so
                    vp_l.append(torch.stack([r, vl_s, x[:, self.vp_idx]], -1))   # dopamine lags one step (V_lin fit as before)
            elif cfg.dop_baseline == "lms":                                  # dopamine = reward prediction error: the reward
                phi = torch.cat([s, torch.ones(B, 1, device=self.device)], -1)   # predicted from the body state before
                dop = r - (self.v_pred * phi).sum(-1)                      # the action (delta rule; part of the global signal)
                self.v_pred = self.v_pred + cfg.lms_rate * dop[:, None] * phi / phi.pow(2).sum(-1, keepdim=True)
            else:
                dop = r - self.r_base                                      # dopamine (global)
                self.r_base = self.r_base + cfg.base_rate * dop
            if self.clonal and cfg.trophic > 0:                            # clonal trophic budget: segment dopamine (O(B))
                self._cl_dsum = self._cl_dsum + dop
            if lg_on:                                                      # ledger: segment dopamine sum (O(B))
                led_D = led_D + dop
            if tw_on:                                                      # each twin sums the dopamine of its own active steps
                ttw = clk()
                self.tw_dsum = self.tw_dsum + dop[:, None] * tw_act
                self.tw_n = self.tw_n + tw_act
                self.tw_t = self.tw_t + in_pair
                if tm is not None:
                    tm["twins"] += clk() - ttw
            if tm is not None:
                t3 = clk(); tm["body_dop"] += t3 - t2                      # MuJoCo step + dopamine (the game)
            if self.castes:                                                # post = the noise part of the own drive:
                post = ncomp + noise.reshape(-1)                           # explorer-driven input (+ motors' own noise)
                tg0 = clk()
                S1 = S1 + dop * ld_c ** (nj + 1)                           # per env: dopamine sums for the held trace (O(B))
                S2 = S2 + dop * (1 - ld_c ** (nj + 1)) / (1 - ld_c)
                nj += 1
                if step_i % hold == 0:                                     # own input noise power, sampled
                    stim = stim + post * post
                if tm is not None:
                    tm["games"] += clk() - tg0
            elif noise_post:                                     # post = the neuron's own injected noise
                post = noise.reshape(-1)                                   # (it knows it: local); no running mean needed
                if osc_on:                                                 # oscillators: phase noise x d(th)/du (or raw)
                    post = torch.where(oscm.reshape(-1), post_osc, post)
            else:
                dev_post = xf - self.x_mean
                self.x_mean = self.x_mean + cfg.mean_rate * dev_post
                post = dev_post
            ld = cfg.local_trace_decay or cfg.trace_decay
            if osc_on:                                                     # oscillators' own evidence for TUNE
                te0 = clk()
                z_osc = z_osc + self._osc_evidence(dop, ld, oscf)
                if tm is not None:
                    tm["ext"] += clk() - te0
            if slow_on:
                self.x_slow = self.x_slow + cfg.slow_rate * (xf - self.x_slow)
            if hfast:                                                  # (the same four lines below, one fused pass)
                dlq = torch.empty(B * N) if step_i % cfg.local_stride == 0 else dlq_buf
                fastk.hebb_step(self.lq, self.lp, post, xf, dop, N, ld, zb_acc, dlq)
            else:
                self.lq = ld * self.lq + post                          # own post signal trace, O(N)
                self.lp = ld * self.lp + xf               # own output (pre side of own axons), O(N)
                dlq = (dop[:, None] * self.lq.view(B, N)).view(-1)     # dopamine x own post trace, O(N)
                zb_acc = zb_acc + dlq                                  # (bias statistic)
            if step_i % cfg.local_stride == 0:                         # synapse: dopamine x pre x post, sampled
                P_s.append(self.lp.clone() if hfast else self.lp); Q_s.append(dlq)   # (summed over axons once per segment)
                if self.vp:                                            # value stat: -(delta^2 - EMA) x own post trace
                    Qv_s.append((g_v[:, None] * self.lq.view(B, N)).view(-1))
            xa_l.append(x), us.append(u), rs.append(r)
            if tm is not None:
                tm["hebb"] += clk() - t3
        self.x = x
        if getattr(self, "snr_rec", None) is not None:                     # SNRDIAG (CONTROL, diagnostic): per-target sampled
            self.snr_rec.append((torch.stack(Q_s).sum(0).clone() if Q_s else torch.zeros_like(zb_acc), zb_acc.clone()))
        u, r, xa = torch.stack(us), torch.stack(rs), torch.stack(xa_l)
        self.score = r.mean(0)
        self.found = (r + CTRL_COST * u.pow(2).sum(-1)).mean(0)            # mean forward velocity
        self.u_rms = u.pow(2).mean((0, 2)).sqrt()
        t4 = clk()
        if fast and 0 < len(P_s) <= 7 and not self.vp:                 # fused: synapse stat + own credit, one pass per row
            self._local_credit_fast(torch.stack(P_s, 0), torch.stack(Q_s, 0), zb_acc)
        else:
            if fast:
                live, src, dst, wf, crow_s, Ms = self._fc_live()
            if P_s:                                                    # synapse stat: sum_s dop lq[dst] lp[src], O(axons) per sample
                z_acc = torch.sparse.sampled_addmm(Ms, torch.stack(P_s, 1), torch.stack(Q_s, 0), beta=0.0).values()
            else:
                z_acc = torch.zeros(A, device=self.device)
            z_v = None
            if self.vp:                                                # same pattern, same samples: z_v per existing axon
                z_v = torch.sparse.sampled_addmm(Ms, torch.stack(P_s, 1), torch.stack(Qv_s, 0), beta=0.0).values() \
                    if P_s else torch.zeros(A, device=self.device)
                self._vp_diag(torch.stack(vp_l))                       # diagnostic only (logged): explained variance
            self._local_credit(z_acc, zb_acc, live, own=src, cnt=(crow_s[1:] - crow_s[:-1]).float(), z_v=z_v)
        if tm is not None:
            tm["credit"] += clk() - t4
            self.op_count["credit"] += 12 * A + 10 * BN                    # per existing axon: normalize, score, observe
            if self.vp:
                self.op_count["credit"] += 6 * A + 2 * BN                  # z_v: own rms, normalize, z_r + beta z_v
        if self.clonal:                                                    # contests resolved; L and slot income (once per segment)
            tc0 = clk()
            n_pr = self._clonal_resolve()
            full = self._cl_seg % cfg.clonal_every == 0                    # income recomputed every clonal_every segments
            self._cl_seg += 1
            if full:
                self._clonal_income(live)
            else:                                                          # the cached pay per agent (newborns: 0)
                self.credit = self.credit + self._cl_pay * (self.alive & self.hidden)
                self.credit_dop = self.credit
            if tm is not None:
                tm["clonal"] += clk() - tc0
                self.op_count["clonal"] += 6 * n_pr + (2 * BN + 5 * A + 8 * BN if full else 3 * BN)   # compare, cut; e, L, pay
                if cfg.trophic > 0 and full:
                    self.op_count["clonal"] += 8 * A + 4 * BN              # trophic: relu(w zn), sums, shares, pay per axon
        tr_up = None
        if self.tgame:                                                     # trophic pay and upkeep (once per segment)
            tc0 = clk()
            tr_up = self._tr_pay(live if live is not None else self._fc_live()[0])
            if tm is not None:
                tm["clonal"] += clk() - tc0
        if lg_on:                                                          # ledger update, pay, energy, upkeep (once per segment)
            tl0 = clk()
            self._led_post(led_D)
            if tm is not None:
                tm["ledger"] += clk() - tl0
        if osc_on:
            te0 = clk()
            self._osc_pay(z_osc.view(B, N, 3))
            if tm is not None:
                tm["ext"] += clk() - te0
        if junc_on:                                                        # pay pooled over direct partners (once, raw credits)
            te0 = clk()
            raw = self.credit
            self.credit = self._junc_mix(raw)
            self.credit_dop = self.credit
            self.j_gain = self.credit - raw
            if tm is not None:
                tm["ext"] += clk() - te0
                self.op_count["ext"] += 4 * self._jn + 4 * BN
        elif self.junc and getattr(self, "j_gain", None) is not None:
            self.j_gain = torch.zeros_like(self.j_gain)
        if self.castes:
            tg0 = clk()
            ex_e = self._ex_flush(ex_e, exi, dop_i, S1, S2, nj, ld_c)
            self.stim = (stim / len(range(0, self.seg, hold))).view(B, N)
            if tm is not None:                                             # per step x + xi, post; samples; scatters; flushes;
                self.op_count["games"] += self.seg * (BN + 2 * n_ex + 4 * B) + n_samp * 2 * BN + n_scat * (2 * sel.numel() + BN) \
                    + (n_samp + 1) * 10 * n_ex + len(range(0, self.seg, hold)) * 2 * BN + 3 * BN   # stim; setup
            self._caste_pay(ex_e.view(B, N), ex)
            if tm is not None:
                tm["games"] += clk() - tg0
                self.op_count["games"] += 14 * BN
        if self.colonies:
            tg0 = clk()
            self._colony_pool(live)
            if tm is not None:
                tm["games"] += clk() - tg0
                self.op_count["games"] += 8 * A + 4 * BN
        if tw_on:
            ttw = clk()
            self._twin_verdict()
            if tm is not None:
                tm["twins"] += clk() - ttw
                self.op_count["twins"] += 6 * BN
        if cfg.plast_rate > 0 and rewards and hasattr(self, "eta"):        # own plasticity: follow own earnings
            lim = cfg.value_scale * cfg.w_max
            if cfg.plast_mode == "div":                                  # earnings per unit weight: dopamine x x_pre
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
        if self.castes and cfg.explorer_cost > 0:                          # explorers' energy: explorer_cost x a^2 per step
            self.cost = self.cost + cfg.explorer_cost * (self.amp * (self.explorer & self.alive)).pow(2)
        if self.clonal and cfg.axon_cost > 0:                              # clonal: constant cost per own out axon
            self.cost = self.cost + cfg.axon_cost * self.E.sum(-1) * (self.alive & self.hidden)
        if self.colonies:                                                  # POLICE / DIVIDE costs, spread over the segment
            self.cost = self.cost + self.game_cost / self.seg
            self.game_cost = torch.zeros_like(self.game_cost)
        if self.junc and getattr(self, "jopen", None) is not None:          # channel upkeep (holder pays), POLICE costs
            held = self._jheld_out.view(B, N)                              # own open channels (from the list)
            self.cost = self.cost + cfg.junction_cost * held + self.game_cost / self.seg
            self.game_cost = torch.zeros_like(self.game_cost)
        self.G = self.score - self.cost.sum(-1)
        if tr_up is not None:                                              # trophic upkeep: in the banks, not in G
            self.cost = self.cost + tr_up
        if slow_on:                                                        # tonic dopamine: slow G minus its decayed max
            rs = min(1.0, cfg.slow_rate * self.seg)
            if self.G_slow is None:
                self.G_slow, self.G_max = self.G.clone(), self.G.clone()
            else:
                self.G_slow = self.G_slow + rs * (self.G - self.G_slow)
                self.G_max = torch.maximum(self.G_slow, self.G_max - rs * (self.G_max - self.G_slow))
        self.phi_G = self.phi_G + self.G                                   # flows: the base step's differences
        if self.tgame:                                                     # own reward: net income per step / T (DIVIDE fee incl.)
            self.phi_own = self.phi_own + (self.credit - self.cost - self.tr_fee / self.seg) / cfg.tr_T
            self.tr_fee = torch.zeros_like(self.tr_fee)
        elif self.lgame:                                                   # own reward: net savings change per step / T (fees incl.)
            self.phi_own = self.phi_own + (self.credit - self.cost - self.led_fee / self.seg) / cfg.tr_T
            self.led_fee = torch.zeros_like(self.led_fee)
        else:
            self.phi_own = self.phi_own + self.credit - self.cost
        if (cfg.upkeep > 0 or self.twins or self.clonal or self.tgame) and rewards:     # savings (twins: they go to the sibling on apoptosis)
            inc = self.credit_dop if cfg.life_currency == "dop" else self.credit
            self.bank = torch.where(self.alive & self.hidden, self.bank + self.seg * (inc - self.cost), 0.0)
            if cfg.upkeep > 0 or self.clonal or self.tgame:
                self._life()
                if self.junc:
                    self._jfresh()                                         # deaths / births change the junctions
                if self.twins:
                    self._twin_dissolve(self._twin_broken())               # a twin died broke: its pair ends, unpaid
        elif self.lgame and rewards:                                       # ledger: savings set in _led_post; bankruptcy
            self._life()
        if self.ep_n == 0:
            self._first_G = self.G                                         # the segment before the first growth step
        self.ep_sum, self.ep_ret, self.ep_n = self.ep_sum + self.G, self.ep_ret + r.sum(0), self.ep_n + 1
        self.body_ctr += self.seg
        if self.cfg.continuous and self.body_ctr >= cfg.body_steps:       # the body's episode ends; the net lives on
            self.done_rets.append(self.ep_ret.clone())
            if self.csc:
                self.csc_done.s += self.csc_cur.s
                self.csc_done.n += self.csc_cur.n
            self._new_bodies()
        # activity features
        t5 = clk()
        ks = min(cfg.corr_samples, xa.shape[0])                            # few sampled steps: corr costs << forward
        ix = torch.linspace(0, xa.shape[0] - 1, ks, device=xa.device).long()
        if ks <= 4 and fastk.HAVE_NUMBA:                                   # (one pass, the same numbers)
            self.act_mean, self.act_std, self.act_z = fastk.act_stats(xa, ix)
        else:
            self.act_mean, self.act_std = xa.mean(0), xa.std(0)
            z = xa.permute(1, 2, 0)[..., ix]                               # (B,N,k)
            self.act_z = (z - z.mean(-1, keepdim=True)) / (z.std(-1, keepdim=True) + 1e-4)
        if tm is not None:
            tm["corr"] += clk() - t5
            self.op_count["corr"] += 4 * B * N * self.seg + 6 * B * N * ks  # activity mean/std, normalized samples
        self.gW = self.gb = None

    def _dopamine(self, s, r):
        """The global dopamine of a control step (s: body state before the action, r: reward; self._s_next: after)."""
        cfg, B = self.cfg, self.B
        if cfg.dop_baseline == "td":                                       # dopamine = TD error of a value predicted from the
            one = torch.ones(B, 1, device=self.device)                     # body state (delta rule; part of the global signal)
            phi, phi2 = torch.cat([s, one], -1), torch.cat([self._s_next, one], -1)
            dop = r + cfg.td_gamma * (self.v_pred * phi2).sum(-1) - (self.v_pred * phi).sum(-1)
            self.v_pred = self.v_pred + cfg.lms_rate * dop[:, None] * phi / phi.pow(2).sum(-1, keepdim=True)
        elif cfg.dop_baseline == "lms":                                      # dopamine = reward prediction error: the reward
            phi = torch.cat([s, torch.ones(B, 1, device=self.device)], -1)   # predicted from the body state before
            dop = r - (self.v_pred * phi).sum(-1)                          # the action (delta rule; part of the global signal)
            self.v_pred = self.v_pred + cfg.lms_rate * dop[:, None] * phi / phi.pow(2).sum(-1, keepdim=True)
        else:
            dop = r - self.r_base                                          # dopamine (global)
            self.r_base = self.r_base + cfg.base_rate * dop
        return dop

    def _fast_ok(self):
        """The kept forward matrix and the fused credit serve the plain game (the games below read the live-axon list)."""
        return fastk.HAVE_NUMBA and self.cfg.money == "local" and self.cfg.edit_cost == 0 and not (self.castes or self.colonies
                                                                                                    or self.clonal)

    def degrees(self):
        """(outdeg, indeg): from the kept matrix's counts when it matches E (no dense pass), else the base."""
        c = getattr(self, "_deg_cache", None)
        if c is not None and self.same_wiring(c[0]):
            return c[1], c[2]
        fc = getattr(self, "_fcsr", None)
        if fc is not None and fc.current(self.E):
            od = torch.from_numpy(fc.nrow.astype(np.int64)).view(self.B, self.N)
            idg = torch.from_numpy(fc.cnt.astype(np.float32)).view(self.B, self.N)
            self._deg_cache = (self.wiring_key(), od, idg)
            return od, idg
        return super().degrees()

    def _touch(self, *rows):
        """Rows (flat b*N+i) whose W / E a game op changed (reported to the kept forward matrix by _rows_op)."""
        if getattr(self, "_touched", None) is not None:
            self._touched.extend(r.reshape(-1) for r in rows)

    def _rows_op(self, fn, *a):
        """Run a game op that edits W / E on a few rows (cloning or in place) and report those rows to the kept matrix;
        an op that changes W / E without reporting its rows makes the next update compare all rows."""
        fc = getattr(self, "_fcsr", None)
        if fc is None:
            return fn(*a)
        E0, W0, v0 = self.E, self.W, (self.W._version, self.E._version)
        self._touched = []
        try:
            out = fn(*a)
        finally:
            rows, self._touched = self._touched, None
        if self.E is E0 and self.W is W0 and (self.W._version, self.E._version) == v0:
            return out
        k = fc.known
        if rows and k is not None and k[0] is W0 and k[2] is E0 and (k[1], k[3]) == v0:
            r = torch.unique(torch.cat(rows)).numpy().astype(np.int64)
            fc.known = (self.W, self.W._version, self.E, self.E._version, np.union1d(k[4], r))
        else:
            fc.known = None
        return out

    def _fast_apply_ok(self):
        return self._fast_ok() and not (self.cons or self.junc or self.osc or self.spike)   # (spike: W_before is read)

    def _fast_forward(self):
        """The forward matrix (CSR by target) of the existing axons, updated in place (fastk.FastCSR)."""
        fc = getattr(self, "_fcsr", None)
        Ef, Wf = self.E.reshape(-1), self.W.reshape(-1)
        if fc is None or fc.dst_t is not self.dst or fc.Ec.shape[0] != Ef.shape[0]:
            fc = self._fcsr = fastk.FastCSR(self.E, self.dst, self.W, self.K)
            fc.known = (self.W, self.W._version, self.E, self.E._version, np.zeros(0, np.int64))
        else:
            fc.update(self.E, self.W)
        return fc.matrix()

    def _fc_live(self):
        """The live-axon list (flat order), sources, targets, weights, owner CSR and the sampled-statistic pattern, from the
        kept owner lists (O(axons), no dense pass)."""
        fc, B, N = self._fcsr, self.B, self.N
        live = fastk.live_list(fc)
        src, dst = live // self.K, torch.from_numpy(fastk.live_dst(fc)).long()
        wf = self.W.reshape(-1).index_select(0, live)
        crow_s = torch.zeros(B * N + 1, dtype=torch.int64)
        crow_s[1:] = torch.from_numpy(fc.nrow).long().cumsum(0)
        Ms = torch.sparse_csr_tensor(crow_s.to(torch.int32), dst.to(torch.int32), wf, size=(B * N, B * N), check_invariants=False)
        return live, src, dst, wf, crow_s, Ms

    def _slow_structs(self, need_mw=True):
        """The live-axon list (flat order), its sources / targets / weights, the owner CSR (sampled statistic) and the
        forward matrix, built from E (the games that read them)."""
        B, N = self.B, self.N
        wf = (self.W * self.E).reshape(-1)
        Mw = self._csr_forward(wf) if need_mw else None                # the existing axons (W is fixed in a segment), CSR by
        live = self.E.reshape(-1).nonzero().squeeze(1)                 # target: the forward pass runs over them only
        src, dst, wf = self.src.index_select(0, live), self.dst.index_select(0, live), wf.index_select(0, live)
        crow_s = torch.zeros(B * N + 1, dtype=torch.int64, device=self.device)
        crow_s[1:] = self.E.reshape(B * N, -1).sum(-1).cumsum(0)       # the same axons by owner (flat order of live): the
        Ms = torch.sparse_csr_tensor(crow_s.to(torch.int32), dst.to(torch.int32), wf, size=(B * N, B * N),
                                     check_invariants=False)           # pattern of the sampled synapse statistic
        return Mw, live, src, dst, wf, crow_s, Ms

    def _csr_forward(self, wf_full):
        """The segment's weight matrix over the existing axons in CSR form (rows = targets, int32 indices).
        The structure (existing axons grouped by target) is kept and updated only where the wiring changed (removed
        axons dropped, new ones appended to their target's row); the values are gathered once per segment (W is fixed
        within a segment)."""
        BN, dev = self.B * self.N, self.device
        Ef = self.E.reshape(-1)
        c = getattr(self, "_csr_cache", None)
        if c is None or c["wk"][0] is not self.dst or c["wk"][3].shape != Ef.shape:
            cf = Ef.nonzero().squeeze(1)                                   # full build: sort the existing axons by target
            _, order = torch.sort(self.dst.index_select(0, cf), stable=True)
            cf = cf.index_select(0, order)
            cnt = torch.bincount(self.dst.index_select(0, cf), minlength=BN)
            c = {"wk": self.wiring_key(), "cf": cf, "cnt": cnt}
            self._csr_cache = c
        elif not self.same_wiring(c["wk"]):                                # wiring changed: update in place
            ch = (c["wk"][3] ^ Ef).nonzero().squeeze(1)
            new = Ef.index_select(0, ch)
            added, removed = ch[new], ch[~new]
            cf, cnt = c["cf"], c["cnt"]
            if removed.numel():
                cf = cf[Ef.index_select(0, cf)]
                cnt = cnt - torch.bincount(self.dst.index_select(0, removed), minlength=BN)
            if added.numel():
                ak, order = torch.sort(self.dst.index_select(0, added), stable=True)
                added = added.index_select(0, order)
                end = torch.cumsum(cnt, 0)                                 # end of each target's row (after removals)
                pos = end.index_select(0, ak) + torch.arange(ak.numel(), device=dev)
                is_new = torch.zeros(cf.numel() + ak.numel(), dtype=torch.bool, device=dev)
                is_new[pos] = True
                cf2 = torch.empty(is_new.numel(), dtype=cf.dtype, device=dev)
                cf2[pos] = added
                cf2[~is_new] = cf
                cf = cf2
                cnt = cnt + torch.bincount(ak, minlength=BN)
            c.update(wk=self.wiring_key(), cf=cf, cnt=cnt)
            c.pop("crow", None)
        if "crow" not in c:
            crow = torch.zeros(BN + 1, dtype=torch.int64, device=dev)
            crow[1:] = torch.cumsum(c["cnt"], 0)
            c["crow"], c["col"] = crow.to(torch.int32), (c["cf"] // self.K).to(torch.int32)   # source = flat index // K
        return torch.sparse_csr_tensor(c["crow"], c["col"], wf_full.index_select(0, c["cf"]), size=(BN, BN),
                                       check_invariants=False)

    def _out_price(self, p):
        """Sum of the targets' posted prices over each agent's existing axons: only the priced targets' incoming axons
        (from the CSR by target, when it matches the current wiring), else the dense pass."""
        if self.spike:
            return self._spk.out_price(self, p)
        fc = getattr(self, "_fcsr", None)
        if fc is not None and self._fast_ok() and fc.current(self.E):     # the kept matrix: same order as below
            return fc.out_price(p.reshape(-1).contiguous()).view(self.B, self.N)
        c = getattr(self, "_csr_cache", None)
        if c is None or not self.same_wiring(c["wk"]):
            return super()._out_price(p)
        BN, dev = self.B * self.N, self.device
        pf = p.reshape(-1)
        t = pf.nonzero().squeeze(1)
        out = torch.zeros(BN, device=dev)
        if t.numel():
            crow = c["crow"].long()
            lo, n = crow[t], crow[t + 1] - crow[t]
            off = torch.arange(int(n.sum()), device=dev) - torch.repeat_interleave(torch.cumsum(n, 0) - n, n)
            idx = torch.repeat_interleave(lo, n) + off
            out.index_add_(0, c["cf"][idx] // self.K, torch.repeat_interleave(pf[t], n))
        return out.view(self.B, self.N)

    def _local_init_check(self):
        """Per-neuron traces and the agents' edit accumulators for the strictly local game."""
        B, N, dev = self.B, self.N, self.device
        if getattr(self, "lq", None) is None or self.lq.shape[0] != B * N or (self.t == 0 and self.age == 0):
            self.lq = torch.zeros(B * N, device=dev)
            self.lp = torch.zeros(B * N, device=dev)
            self.zb_sq = torch.ones(B, N, device=dev) * 1e-8
            self.z_obs = torch.zeros(B, N, self.K, device=dev)
            self.zb_obs = torch.zeros(B, N, device=dev)

    def _vp_td(self, vl_s, xp, r):
        """Value port: V_t = mix V_lin(s_t) + scale x_port(t); returns the TD error of the previous step
        delta = r_{t-1} + gamma V_t - V_{t-1} (dopamine, (B,)) and -(delta^2 - EMA delta^2) (B,). Global (per env)."""
        cfg = self.cfg
        v_now = cfg.value_port_mix * vl_s + cfg.value_port_scale * xp
        if self.vp_prev is None:                                           # first step of a body: no TD error yet
            dop = torch.zeros_like(r)
        else:
            dop = self.vp_prev[1] + cfg.td_gamma * v_now - self.vp_prev[0]
        self.vp_prev = (v_now, r)
        d2 = dop * dop
        if self.vp_ema is None:
            self.vp_ema = d2.clone()
        g = -(d2 - self.vp_ema)
        self.vp_ema = self.vp_ema + cfg.value_ema * (d2 - self.vp_ema)
        return dop, g

    def _vp_diag(self, new, H=400, K=200):
        """Diagnostic only (never used by the game): explained variance of V, V_lin and the port (on the residual
        of mix V_lin) vs the discounted return over K steps + gamma^K V_lin, on a rolling window of H steps."""
        cfg = self.cfg
        buf = new if self.vp_buf is None else torch.cat([self.vp_buf, new], 0)
        self.vp_buf = buf = buf[-H:]
        if buf.shape[0] < H:
            return
        r, vl, vp = buf[..., 0], buf[..., 1], cfg.value_port_scale * buf[..., 2]
        T = H - K
        disc = cfg.td_gamma ** torch.arange(K, dtype=r.dtype, device=r.device)
        idx = torch.arange(T, device=r.device)[:, None] + torch.arange(K, device=r.device)[None]
        G = (r[idx] * disc[None, :, None]).sum(1) + cfg.td_gamma ** K * vl[K:K + T]
        mvl = cfg.value_port_mix * vl[:T]
        ev = lambda y, p: 1.0 - ((y - p).var() / (y.var() + 1e-12)).item()
        self.vp_ev = {"ev_v": ev(G, mvl + vp[:T]), "ev_lin": ev(G, vl[:T]), "ev_port": ev(G - mvl, vp[:T]),
                      "vp_std": vp.std().item()}

    def _local_credit(self, z, zb_acc, live, own=None, cnt=None, z_v=None):
        """Strictly local game. Each neuron's statistics this segment: per own axon, dopamine x its own
        output (pre) x the target's post signal; for its bias, dopamine x its own post trace.
        Its own reward: the edits it made before this segment, scored by this fresh, independent evidence
        (did they point where reward went up?). Only its own synapses, its targets' post signal and the global
        dopamine: nothing is passed between neurons. Works on the existing axons only (z, live: (A,))."""
        cfg, B, N, K = self.cfg, self.B, self.N, self.K
        BN, dev = B * N, self.device
        if own is None:
            own = self.src.index_select(0, live)                           # owner neuron of each existing axon
        ss = torch.zeros(BN, device=dev).index_add(0, own, z * z)
        if cnt is None:                                                    # (own axon counts)
            cnt = torch.zeros(BN, device=dev).index_add(0, own, torch.ones_like(z))
        rms = (ss / cnt.clamp(min=1)).sqrt()
        zn = z / (rms.index_select(0, own) + 1e-12)                        # scaled by the neuron's own axons only
        if z_v is not None:                                                # value port: the value statistic, scaled the same
            rv = (torch.zeros(BN, device=dev).index_add(0, own, z_v * z_v) / cnt.clamp(min=1)).sqrt()   # way, added
            zn = zn + cfg.value_beta * z_v / (rv.index_select(0, own) + 1e-12)
        zb = zb_acc.reshape(B, N)
        self.zb_sq = self.zb_sq + cfg.earn_rate * (zb.pow(2) - self.zb_sq)
        zbn = zb / (self.zb_sq.sqrt() + 1e-12)                            # scaled by its own running size
        dW = getattr(self, "_dW_acc", None)
        db = getattr(self, "_db_acc", None)
        scale = cfg.w_delta * cfg.w_max if cfg.w_delta > 0 else 1.0
        cr = torch.zeros(BN, device=dev)
        if dW is not None:
            cr = cr.index_add(0, own, dW.reshape(-1).index_select(0, live) * zn) / scale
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
        a = zo.index_select(0, live)                                       # diagnostic only (logged): is z consistent?
        self.zcorr = ((a - a.mean()) * (zn - zn.mean())).mean().item() / (a.std().item() * zn.std().item() + 1e-12)
        zo.index_copy_(0, live, a + cfg.earn_rate * (zn - a))              # what each agent observes of its own synapses
        self.zb_obs = self.zb_obs + cfg.earn_rate * (zbn - self.zb_obs)
        znf = torch.zeros(B * N * K, device=dev)
        znf.index_copy_(0, live, zn)
        self.earn_avg, self.earn_avg_d = self.z_obs, znf.view(B, N, K)    # (observation slots; read for deciders only)
        self.own_avg_d = self.zb_obs

    def _local_credit_fast(self, P, Q, zb_acc):
        """_local_credit with the synapse statistic fused in (fastk.credit_rows): the same numbers, one pass over each
        neuron's own axons. P, Q: (S, BN) sampled pre / dopamine x post."""
        cfg, B, N, K = self.cfg, self.B, self.N, self.K
        BN, dev = B * N, self.device
        dW = getattr(self, "_dW_acc", None)
        db = getattr(self, "_db_acc", None)
        if dW is not None and not dW.is_contiguous():
            dW = dW.contiguous()
        if not self.z_obs.is_contiguous():
            self.z_obs = self.z_obs.contiguous()
        ed = getattr(self, "earn_avg_d", None)                             # kept in place (zero off the axons): written on
        if ed is None or not ed.is_contiguous() or ed.shape != (B, N, K) or ed.dtype != torch.float32 \
                or ed.data_ptr() == self.z_obs.data_ptr() or getattr(self, "_ed_fast", None) is not ed:
            ed = (self.earn_avg_d * self.E).contiguous() if ed is not None and ed.shape == (B, N, K) \
                else torch.zeros(B, N, K, device=dev)                      # the existing axons only from here on
        self._fcsr.all_dirty = self.tgame                                  # (trophic edits dW outside the decisions' rows)
        cr_raw, st = fastk.credit_rows(self._fcsr, P.contiguous(), Q.contiguous(), dW, self.z_obs, cfg.earn_rate,
                                       ed.reshape(-1))                     # (dW zeroed, z_obs, ed updated in place)
        znf = ed
        self._ed_fast = ed
        zb = zb_acc.reshape(B, N)
        self.zb_sq = self.zb_sq + cfg.earn_rate * (zb.pow(2) - self.zb_sq)
        zbn = zb / (self.zb_sq.sqrt() + 1e-12)                            # scaled by its own running size
        scale = cfg.w_delta * cfg.w_max if cfg.w_delta > 0 else 1.0
        cr = cr_raw / scale if dW is not None else torch.zeros(BN, device=dev)
        cr = cr.view(B, N)
        if db is not None:
            cr = cr + db * zbn / scale
        if cfg.edit_cost > 0 and dW is not None:
            raise NotImplementedError("edit_cost: slow path")              # (never reached: _fast_ok excludes it)
        self.credit = cr / self.seg
        self.credit_dop = self.credit
        self._dW_acc = dW if dW is not None else torch.zeros_like(self.W)
        self._db_acc = torch.zeros_like(self.bias)
        n, sa, sz, saa, szz, saz = st                                      # diagnostic only (logged): is z consistent?
        if n > 1:
            ma, mz = sa / n, sz / n
            sda = max((saa - n * ma * ma) / (n - 1), 0.0) ** 0.5
            sdz = max((szz - n * mz * mz) / (n - 1), 0.0) ** 0.5
            self.zcorr = (saz / n - ma * mz) / (sda * sdz + 1e-12)
        else:
            self.zcorr = float("nan")
        self.zb_obs = self.zb_obs + cfg.earn_rate * (zbn - self.zb_obs)
        self.earn_avg, self.earn_avg_d = self.z_obs, znf                  # (observation slots; read for deciders only)
        self.own_avg_d = self.zb_obs

    # ------------------------------------------------------------------ life
    @property
    def hidden(self):
        h = torch.zeros(self.N, dtype=torch.bool, device=self.device)
        h[self.S + self.M + self.n_vp:] = True
        return h

    def _kill(self, dead):
        """dead (B,N): these agents die; their axons, in and out, go with them."""
        bidx = torch.arange(self.B, device=self.device)[:, None, None]
        self.E_ver += 1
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
        if self.castes and getattr(self, "explorer", None) is not None:
            self.explorer = self.explorer & ~dead
            self.amp = torch.where(dead, 0.0, self.amp)
        if self.junc and getattr(self, "jopen", None) is not None:          # channels of and to the dead go
            self._jfilter()
        if self.osc and getattr(self, "tune_acc", None) is not None:
            self.tune_acc = torch.where(dead[..., None], 0.0, self.tune_acc)
        if self.spike and getattr(self._spk, "tune_acc", None) is not None:
            self._spk.kill(dead)

    def _life(self):
        """Death when broke; division when rich. A rich agent divides into a dormant place next to it:
        the child gets half the savings, the parent's bias, weaker copies of the parent's axons to the
        targets it can reach, and an axon from the parent. All local."""
        cfg, B, N, K, dev = self.cfg, self.B, self.N, self.K, self.device
        dead = self.alive & self.hidden & (self.bank < 0)
        if self.lgame:                                                     # ledger: death at savings <= 0 (sparse); DIVIDE only
            dead = self.alive & self.hidden & (self.bank <= 0)
            if dead.any():
                self.deaths += int(dead.sum())
                self._rows_op(self._led_kill, dead)
            return
        if self.tgame:                                                     # trophic: sparse death; division only by DIVIDE
            if dead.any():
                self.deaths += int(dead.sum())
                self._rows_op(self._tr_kill, dead)
            return
        if dead.any():
            self.deaths += int(dead.sum())
            self._kill(dead)
        if self.clonal:                                                    # clonal: division only by the agent's op DIVIDE
            return
        rich = self.alive & self.hidden & (self.bank > cfg.div_bank)
        if not rich.any():
            return
        bidx = torch.arange(B, device=dev)[:, None, None]
        cl = self._claim(rich)
        if cl is None:
            return
        b, p, c, pk = cl
        self.births += len(c)
        self._spawn(b, p, c, pk)
        if self.colonies:                                                  # a daughter stays in the parent's colony
            self.colony[b, c] = self.colony[b, p]

    def _spawn(self, b, p, c, pk):
        """Birth of children c from parents p (env b; pk: the parent's slot of the child) in dormant places: half the
        parent's savings, its bias, half-strength copies of its axons to targets the child can reach, a parent -> child
        axon. (Division by savings, and op DIVIDE in the colonies game.)"""
        cfg, B, N, K, dev = self.cfg, self.B, self.N, self.K, self.device
        bidx = torch.arange(B, device=dev)[:, None, None]
        self.E_ver += 1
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
        if self.cons:                                                      # born axons (a game rule, not an edit): consolidated
            self.Wc[b, c] = self.W[b, c]
            self.Wc[b[ok], p[ok], pk[ok]] = self.W[b[ok], p[ok], pk[ok]]
            self.tag_start.view(B, N, K)[b, c] = -1                        # no stale tags from a dead agent in this place
        if self.castes:                                                    # a newborn is a consolidator
            self.explorer[b, c] = False
            self.amp[b, c] = 0.0
        if self.junc and getattr(self, "jopen", None) is not None:          # a newborn holds no channels
            self.jopen[b, c] = False
            self.jblock[b, c] = False
            self._jfilter()
        if self.osc and getattr(self, "nu", None) is not None:              # an oscillator place starts a fresh random oscillator
            n = len(c)
            self.nu[b, c] = 0.5 + 3.5 * torch.rand(n, generator=self.gen, device=dev)
            self.R[b, c], self.kappa[b, c], self.r[b, c] = 0.5, 1.0, 0.5
            self.th[b, c] = 2 * np.pi * torch.rand(n, generator=self.gen, device=dev)
            self.q_th.view(B, N)[b, c] = 0.0
            self.q_r.view(B, N)[b, c] = 0.0
            self.tune_acc[b, c] = 0.0
        if self.spike and getattr(self._spk, "tune_acc", None) is not None:   # a newborn spiking HN starts fresh
            self._spk.reset_places(b, c)

    def _free_near(self, rows=None):
        """(B,N,K): candidate k of agent i is a dormant hidden place among its neighbours (slot 0 is self).
        rows = (bb, ii): (n,K) for those agents only."""
        near = torch.zeros(self.K, dtype=torch.bool, device=self.device)
        near[1:self.cfg.k_near] = True
        if rows is not None:
            bb, ii = rows
            j = self.nbr[bb, ii]
            return ~self.alive[bb[:, None], j] & self.hidden[j] & near
        bidx = torch.arange(self.B, device=self.device)[:, None, None]
        return ~self.alive[bidx, self.nbr] & self.hidden[self.nbr] & near

    def _claim(self, want):
        """want (B,N): agents that place a child. Each picks a random dormant neighbour place; one parent per
        place (the first claim wins). Returns (b, parent, child, parent's slot of the child) or None."""
        B, N, K, dev = self.B, self.N, self.K, self.device
        bb, ii = want.nonzero(as_tuple=True)                              # free places of the wanting rows only
        if self.tgame or self.lgame:                                       # trophic / ledger: random numbers for the rows only
            rnd = torch.rand(len(bb), K, generator=self.gen, device=dev)
        else:
            rnd = torch.rand(B, N, K, generator=self.gen, device=dev)[bb, ii]
        free = self._free_near((bb, ii))
        pick = (rnd * free).argmax(-1)
        has = free.gather(-1, pick[:, None]).squeeze(-1)
        b, p, pick = bb[has], ii[has], pick[has]
        if self.cfg.timing and (self.clonal or self.tgame or self.lgame):
            self.op_count["clonal"] += 4 * len(bb) * K
        if len(p) == 0:
            return None
        c = self.nbr[b, p, pick]
        key = b * N + c
        order = torch.randperm(len(key), generator=self.gen, device=dev)
        b, p, c, key, pk = b[order], p[order], c[order], key[order], pick[order]
        first = torch.full((B * N,), len(key), device=dev).scatter_reduce(0, key, torch.arange(len(key), device=dev), "amin")
        win = first[key] == torch.arange(len(key), device=dev)
        return b[win], p[win], c[win], pk[win]

    # ------------------------------------------------------------------ game "twins"
    def _twin_mask(self):
        """(B,N) who may choose TWIN: a live hidden agent, not in a pair, with an own axon and a dormant neighbour place."""
        if not self.twins or getattr(self, "tw_sib", None) is None:
            return torch.zeros(self.B, self.N, dtype=torch.bool, device=self.device)
        return self.alive & self.hidden & (self.tw_sib < 0) & self.E.any(-1) & self._free_near().any(-1)

    def _twin_active(self):
        in_pair = self.tw_sib >= 0
        return in_pair & ((self.tw_t // self.cfg.twin_period) % 2 == self.tw_role)

    def _twin_broken(self):
        """Pairs where a twin is dead (e.g. broke, with upkeep)."""
        in_pair = self.tw_sib >= 0
        return in_pair & (~self.alive | ~self.alive.gather(1, self.tw_sib.clamp(min=0)))

    def _twin_dissolve(self, m):
        """m (B,N): these agents leave their pairs and become normal agents."""
        if not m.any():
            return
        self.tw_sib = torch.where(m, -1, self.tw_sib)
        self.tw_role = torch.where(m, 0, self.tw_role)
        self.tw_t = torch.where(m, 0, self.tw_t)
        self.tw_dsum = torch.where(m, 0.0, self.tw_dsum)
        self.tw_n = torch.where(m, 0.0, self.tw_n)
        self.tw_trace = torch.where(m, 0.0, self.tw_trace)
        self.tw_verdict = self.tw_verdict & ~m

    def _twin_verdict(self):
        """Pay inside each pair (fixed game rule): own mean dopamine over own active steps minus the sibling's.
        Zero-sum within the pair; paid once, when the pair has lived twin_window control steps."""
        in_pair = self.tw_sib >= 0
        mean = self.tw_dsum / self.tw_n.clamp(min=1)
        pay = torch.where(in_pair, mean - mean.gather(1, self.tw_sib.clamp(min=0)), 0.0)
        self.tw_trace = pay                                                # observed: own pay so far
        done = in_pair & (self.tw_t >= self.cfg.twin_window) & ~self.tw_verdict
        if done.any():
            self.credit = self.credit + torch.where(done, pay, 0.0)        # (per control step, like the rest of own reward)
            self.credit_dop = self.credit
            self.tw_verdict = self.tw_verdict | done

    def _twin_ops(self, op, value):
        """Apply APOPTOSE and TWIN decisions (before the base step applies the other ops)."""
        cfg, B, N, K, dev = self.cfg, self.B, self.N, self.K, self.device
        t0 = time.perf_counter()
        # 1) apoptosis at the verdict: the twin dies, its savings go to its sibling (kin). Both chose it: one dies, at random
        ap = (op == OP_APOPTOSE) & self.tw_verdict & self.alive & (self.tw_sib >= 0)
        if ap.any():
            sib = self.tw_sib.clamp(min=0)
            r = torch.rand(B, N, generator=self.gen, device=dev)
            both = ap & ap.gather(1, sib)
            ap = ap & ~(both & (r > r.gather(1, sib)))
            gift = torch.where(ap, self.bank, 0.0)
            self.bank = self.bank + torch.zeros_like(self.bank).scatter_add(1, sib, gift)
            self.apoptoses += int(ap.sum())
            self._kill(ap)
        # 2) every pair past its verdict dissolves: the survivors become normal agents
        self._twin_dissolve(self.tw_verdict | self._twin_broken())
        # 3) TWIN: parent keeps w + delta, a daughter in a free neighbour place gets w - delta
        tw = (op == OP_TWIN) & self._twin_mask()
        cl = self._claim(tw) if tw.any() else None
        if cl is None:
            if cfg.timing:
                self.tm["apply"] += time.perf_counter() - t0
            return
        b, p, c, _ = cl
        vk = value[..., 1:] if value.dim() == 3 else torch.zeros(B, N, K, device=dev)
        lim = cfg.value_scale * cfg.w_max
        E_before = self.E
        self.E_ver += 1
        self.E, self.W = self.E.clone(), self.W.clone()
        self.alive, self.bank, self.bias = self.alive.clone(), self.bank.clone(), self.bias.clone()
        Ep, Wp = E_before[b, p], self.W[b, p]
        delta = cfg.w_delta * vk[b, p] * Ep                                # vk = w_max * clip(f_k . z): the latent edit
        self.W[b, p] = (Wp + delta).clamp(-lim, lim) * Ep
        Wd = (Wp - delta).clamp(-lim, lim)
        # the daughter's out axons: the parent's (minus delta), to the targets it can reach (no self-loops)
        Epo = Ep & ~self.is_self[b, p]
        match = (self.nbr[b, c][:, :, None] == self.nbr[b, p][:, None, :]) & Epo[:, None, :]   # (n,K,K)
        has_m = match.any(-1) & self.alive[b[:, None], self.nbr[b, c]] & self.target_ok[b, c] & ~self.is_self[b, c]
        src_k = match.float().argmax(-1)
        Ec = has_m & (torch.cumsum(has_m.long(), -1) <= cfg.max_out)
        self.alive[b, c] = True
        self.E[b, c], self.W[b, c] = Ec, Wd.gather(-1, src_k) * Ec
        self.blocked[b, c] = False
        self.bias[b, c] = self.bias[b, p]
        self.eta[b, c], self.price[b, c] = self.eta[b, p], self.price[b, p]
        half = self.bank[b, p] / 2
        self.bank[b, p], self.bank[b, c] = half, half
        self.z_obs[b, c] = self.z_obs[b, p].gather(-1, src_k) * Ec
        self.lq.view(B, N)[b, c] = 0.0
        self.lp.view(B, N)[b, c] = 0.0
        self.x[b, c] = 0.0
        # the daughter's in axons: copies of the parent's (same weight), from senders that list the daughter as a candidate
        pmap = torch.full((B * N,), -1, dtype=torch.long, device=dev)
        pmap[b * N + p] = b * N + c
        ax = (E_before.reshape(-1) & (pmap[self.dst] >= 0) & (self.src != self.dst)).nonzero().squeeze(1)
        if ax.numel():
            jg, cg = self.src[ax], pmap[self.dst[ax]]
            jb, jl = jg // N, jg % N
            hit = self.nbr[jb, jl] == (cg % N)[:, None]                    # (n_in, K): the sender's slot of the daughter
            kk = hit.float().argmax(-1)
            ok = hit.any(-1) & ~self.blocked[jb, jl, kk] & self.alive[jb, jl]
            jb, jl, kk, ax = jb[ok], jl[ok], kk[ok], ax[ok]
            self.E[jb, jl, kk] = True
            self.W[jb, jl, kk] = self.W.view(-1)[ax]
            self._touch(jb * N + jl)
        self._touch(b * N + p, b * N + c)
        # caps: senders over max_out or targets over max_in drop the new copies
        newE = self.E & ~E_before
        outdeg, indeg = self.degrees()
        bidx = torch.arange(B, device=dev)[:, None, None]
        over = (outdeg > cfg.max_out)[..., None] | (indeg > cfg.max_in)[bidx, self.nbr]
        self.E = self.E & ~(newE & over)
        self.W = self.W * self.E
        # the pair
        for t_, v_p, v_c in ((self.tw_sib, c, p), (self.tw_role, 0, 1)):
            t_[b, p], t_[b, c] = v_p, v_c
        for t_ in (self.tw_t, self.tw_dsum, self.tw_n, self.tw_trace):
            t_[b, p] = 0
            t_[b, c] = 0
        self.tw_verdict[b, p] = False
        self.tw_verdict[b, c] = False
        if self.cons:                                                      # TWIN is an edit: both twins' axons are tagged
            ts = self.tag_start.view(B, N, K)
            self.Wc[b, c] = self.Wc[b, p].gather(-1, src_k) * Ec           # the daughter inherits the parent's w_c
            ts[b, c] = -1
            if ax.numel():                                                 # in-axon copies keep the original's w_c and tag
                fi = (jb * N + jl) * K + kk
                self.Wc.view(-1)[fi] = self.Wc.view(-1)[ax]
                tg = self.tag_start[ax] >= 0
                self.tag_start[fi] = -1
                self._cons_tag(fi[tg], self.tag_start[ax[tg]], snap=False,
                               length=self.tag_len[ax[tg]] if self.cons_lens else None)
            bk = torch.arange(K, device=dev)
            fp = ((b * N + p)[:, None] * K + bk)[Ep]
            fcd = ((b * N + c)[:, None] * K + bk)[self.E[b, c]]
            ln = None
            if self.cons_lens and getattr(self, "_cons_choice", None) is not None:   # both twins: the parent's choice
                lens = torch.as_tensor(self.cons_lens, device=dev)[self._cons_choice[b, p]]
                ln = torch.cat([lens[:, None].expand(-1, K)[Ep], lens[:, None].expand(-1, K)[self.E[b, c]]])
            self._cons_tag(torch.cat([fp, fcd]), length=ln)
        self.twin_births += len(c)
        if cfg.timing:
            self.tm["apply"] += time.perf_counter() - t0

    # ------------------------------------------------------------------ game "clonal"
    def _w_ref(self):
        return max(self.cfg.w_delta * self.cfg.w_max, 1e-12)

    def _contest_mask(self, rows=None):
        """(B,N,K), or (n,K) for rows = (bb, ii): a live hidden agent with room for an out axon (max_out + growth_cone)
        may contest its empty, unblocked slot k when the target j = nbr[k] is live, not a sensor, and has all max_in
        incoming slots full. Degrees are cached (recounted only when the wiring changes); per decider row O(K)."""
        cfg, B, N, K = self.cfg, self.B, self.N, self.K
        if rows is None:
            bb, ii = (t.reshape(-1) for t in torch.meshgrid(torch.arange(B, device=self.device),
                                                             torch.arange(N, device=self.device), indexing="ij"))
        else:
            bb, ii = rows
        n = bb.numel()
        if getattr(self, "cl_L", None) is None:
            z = torch.zeros(n, K, dtype=torch.bool, device=self.device)
            return z.view(B, N, K) if rows is None else z
        outdeg, indeg = self.degrees()
        j = self.nbr[bb, ii]
        bj = bb[:, None]
        full = (indeg[bj, j] >= cfg.max_in) & self.alive[bj, j] & ~self.is_input[j]
        m = full & ~self.E[bb, ii] & self.target_ok[bb, ii] & ~self.blocked[bb, ii] & ~self.is_self[bb, ii]
        if cfg.timing:
            self.op_count["clonal"] += 6 * n * K + 2 * n
        m = m & (self.alive[bb, ii] & self.hidden[ii] & (outdeg[bb, ii] < cfg.max_out + cfg.growth_cone))[:, None]
        return m.view(B, N, K) if rows is None else m

    def _contest_ok(self, b, i, k):
        """The contest mask at one slot per row (b, i, k): O(1) per row, the same values as _contest_mask."""
        cfg = self.cfg
        outdeg, indeg = self.degrees()
        j = self.nbr[b, i, k]
        m = (indeg[b, j] >= cfg.max_in) & self.alive[b, j] & ~self.is_input[j]
        m = m & ~self.E[b, i, k] & self.target_ok[b, i, k] & ~self.blocked[b, i, k] & ~self.is_self[b, i, k]
        if cfg.timing:
            self.op_count["clonal"] += 10 * b.numel()
        return m & self.alive[b, i] & self.hidden[i] & (outdeg[b, i] < cfg.max_out + cfg.growth_cone)

    def _contest_room(self, rows):
        """CONTEST allowed (clonal_lazy): a live hidden agent with room for an out axon. O(1) per row."""
        bb, ii = rows
        outdeg, _ = self.degrees()
        if self.cfg.timing:
            self.op_count["clonal"] += 6 * bb.numel()
        return self.alive[bb, ii] & self.hidden[ii] & (outdeg[bb, ii] < self.cfg.max_out + self.cfg.growth_cone)

    def _clonal_divide_mask(self, rows=None):
        """(B,N), or (n,) for rows = (bb, ii): free neighbour places are looked up only for rich live agents."""
        cfg = self.cfg
        if rows is None:
            bb, ii = (t.reshape(-1) for t in torch.meshgrid(torch.arange(self.B, device=self.device),
                                                             torch.arange(self.N, device=self.device), indexing="ij"))
        else:
            bb, ii = rows
        out = torch.zeros(bb.numel(), dtype=torch.bool, device=self.device)
        if getattr(self, "cl_L", None) is not None:
            rich = self.alive[bb, ii] & self.hidden[ii] & (self.bank[bb, ii] > cfg.div_bank)
            r = rich.nonzero().squeeze(1)
            out[r] = self._free_near((bb[r], ii[r])).any(-1)
            if cfg.timing:
                self.op_count["clonal"] += 3 * bb.numel() + 3 * r.numel() * self.K
        return out.view(self.B, self.N) if rows is None else out

    def _nbr_index(self):
        """Sorted keys of the (static) candidate lists, cached: (row * N + target) for every slot, and the global
        target of every slot; each with the slot order (stable: ties keep slot order)."""
        c = getattr(self, "_nbr_idx", None)
        if c is not None and c[0] is self.nbr:
            return c[1:]
        B, N, K, dev = self.B, self.N, self.K, self.device
        rk = (torch.arange(B * N, device=dev)[:, None] * N + self.nbr.reshape(B * N, K)).reshape(-1)
        sk, si = torch.sort(rk, stable=True)
        dk, di = torch.sort(self.dst, stable=True)
        self._nbr_idx = (self.nbr, sk, si, dk, di)
        return sk, si, dk, di

    def _first_slot(self, row, tgt):
        """First slot k of target tgt in the candidate list of flat agent row (-1: none). O(log BNK) per query."""
        sk, si, _, _ = self._nbr_index()
        q = row * self.N + tgt
        pos = torch.searchsorted(sk, q).clamp(max=sk.numel() - 1)
        return torch.where(sk[pos] == q, si[pos] - row * self.K, -1)

    def _ranges(self, keys, q):
        """All positions in sorted keys equal to each q: (index of q, position), q order then position order."""
        lo = torch.searchsorted(keys, q)
        hi = torch.searchsorted(keys, q, right=True)
        cnt = hi - lo
        qi = torch.repeat_interleave(torch.arange(q.numel(), device=q.device), cnt)
        off = torch.arange(qi.numel(), device=q.device) - torch.repeat_interleave(torch.cumsum(cnt, 0) - cnt, cnt)
        return qi, lo[qi] + off

    def _in_slots(self, g, E=None):
        """Flat slots (ascending) of every existing axon (in E, default self.E) into the flat agents g (any sender).
        O(sum of in-candidates)."""
        _, _, dk, di = self._nbr_index()
        _, pos = self._ranges(dk, g)
        f = di[pos]
        return torch.sort(f[(self.E if E is None else E).reshape(-1)[f]])[0]

    def _clonal_ops(self, op, target, value):
        """DIE, DIVIDE, then CONTEST (before the base step, where every other op is masked). value (B,N,1+K):
        [..., 1:] = w_max * clip(f_k . z), the latent head."""
        cfg, B, N, K, dev = self.cfg, self.B, self.N, self.K, self.device
        t0 = time.perf_counter()
        vk = value[..., 1:] if value.dim() == 3 else torch.zeros(B, N, K, device=dev)
        n_ops = 0
        # DIE: the agent's own choice; its savings are lost (die_gift: shared equally by its live direct neighbours)
        die = (op == OP_DIE) & self.alive & self.hidden
        if cfg.clonal_death == "neglect":                                  # no DIE op: death only by bankruptcy
            die = torch.zeros_like(die)
        if die.any():
            nd = int(die.sum())
            self.n_die += nd
            self.deaths += nd
            if cfg.die_gift:
                n_ops += self._die_gift(die)
            self._kill(die)
        # DIVIDE: a clone in a free neighbour place, w + w_delta * w_max * clip(f_k . z); parent unchanged; savings split
        dv = op == OP_DIVIDE
        if dv.any():                                                       # the mask at the dividers' rows only
            b, i = dv.nonzero(as_tuple=True)
            ok = self._clonal_divide_mask((b, i))
            dv = torch.zeros_like(dv)
            dv[b[ok], i[ok]] = True
        cl = self._claim(dv) if dv.any() else None
        if cl is not None:
            b, p, c, _ = cl
            self._clonal_clone(b, p, c, vk)
            self.n_cdiv += len(c)
            self.births += len(c)
        # CONTEST: the challenger's axon enters target j on probation (weight set once from z) against a random incumbent
        ct = op == OP_CONTEST
        if ct.any():                                                       # mask rows of the contesting agents only
            b, i = ct.nonzero(as_tuple=True)
            okc = self._contest_ok(b, i, target[b, i])                     # the chosen slot only (lazy: an invalid one is a NOOP)
            ct = torch.zeros_like(ct)
            ct[b[okc], i[okc]] = True
        if ct.any():
            b, i = ct.nonzero(as_tuple=True)
            k = target[b, i]
            key = b * N + self.nbr[b, i, k]
            order = torch.randperm(len(key), generator=self.gen, device=dev)   # one probation slot per target: a random claim wins
            b, i, k, key = b[order], i[order], k[order], key[order]
            ar = torch.arange(len(key), device=dev)
            first = torch.full((B * N,), len(key), device=dev).scatter_reduce(0, key, ar, "amin")
            win = first[key] == ar
            b, i, k, key = b[win], i[win], k[win], key[win]
            n = len(key)
            tmap = torch.full((B * N,), -1, dtype=torch.long, device=dev)
            tmap[key] = torch.arange(n, device=dev)
            lv = self._in_slots(key)                                       # existing axons into the targets (ascending)
            ci = tmap[self.dst[lv]]
            nd = lv.numel()
            ok = self.src[lv] != (b * N + i)[ci]                           # incumbents: the target's other incoming axons
            lv, ci = lv[ok], ci[ok]
            r = torch.randperm(len(lv), generator=self.gen, device=dev).float()   # uniform pick per target (unique keys)
            best = torch.full((n,), -1.0, device=dev).scatter_reduce(0, ci, r, "amax")
            pk = r == best[ci]
            inc = torch.full((n,), -1, dtype=torch.long, device=dev)
            inc[ci[pk]] = lv[pk]
            has = inc >= 0
            b, i, k, inc = b[has], i[has], k[has], inc[has]
            fc = (b * N + i) * K + k
            lim = cfg.value_scale * cfg.w_max
            self.E_ver += 1
            self.E, self.W = self.E.clone(), self.W.clone()
            self.E.view(-1)[fc] = True
            self.W.view(-1)[fc] = (cfg.w_delta * vk[b, i, k]).clamp(-lim, lim)
            self.pr_ch, self.pr_inc = fc, inc
            self.n_contest += len(fc)
            L2 = max(1, (B * N * K - 1).bit_length())
            n_ops += 2 * L2 * n + 3 * nd + 6 * len(lv) + 10 * len(order)   # in-axon ranges; incumbent pick; claims
        if cfg.timing:
            self.tm["clonal"] += time.perf_counter() - t0
            self.op_count["clonal"] += n_ops + 6 * op.numel()

    def _clonal_clone(self, b, p, c, vk, sign: float = 1.0):
        """Clones c of parents p (env b): out axons = the parent's (to targets the clone can reach) + w_delta * vk (the
        latent mutation), its bias; in axons copied from senders that list the clone (same weight); caps drop new copies.
        sign = -1 (game trophic): the clone gets w - w_delta * vk (the caller sets the parent's w + w_delta * vk)."""
        cfg, B, N, K, dev = self.cfg, self.B, self.N, self.K, self.device
        lim = cfg.value_scale * cfg.w_max
        n, L2 = len(c), max(1, (B * N * K - 1).bit_length())
        outdeg0, indeg0 = self.degrees()                                   # before the clones (cached)
        E_before = self.E
        self.E_ver += 1
        self.E, self.W = self.E.clone(), self.W.clone()
        self.alive, self.bank, self.bias = self.alive.clone(), self.bank.clone(), self.bias.clone()
        Ep, Wp = E_before[b, p], self.W[b, p]
        if sign == 1.0:
            Wd = (Wp + cfg.w_delta * vk[b, p] * Ep).clamp(-lim, lim)       # the parent keeps Wp
        else:
            Wd = (Wp + sign * cfg.w_delta * vk[b, p] * Ep).clamp(-lim, lim)
        Epo = Ep & ~self.is_self[b, p]
        # clone slot k copies the parent's first own axon (lowest slot) to the same target: lookups in sorted keys
        rr, mm = Epo.nonzero(as_tuple=True)
        sk, si, _, _ = self._nbr_index()
        crow = b * N + c
        qi, pos = self._ranges(sk, crow[rr] * N + self.nbr[b[rr], p[rr], mm])
        kc = si[pos] - crow[rr[qi]] * K
        src_k = torch.full((n * K,), K, dtype=torch.long, device=dev).scatter_reduce(
            0, rr[qi] * K + kc, mm[qi], "amin").view(n, K)
        has_m = src_k < K
        src_k = torch.where(has_m, src_k, 0)
        has_m = has_m & self.alive[b[:, None], self.nbr[b, c]] & self.target_ok[b, c] & ~self.is_self[b, c]
        Ec = has_m & (torch.cumsum(has_m.long(), -1) <= cfg.max_out)
        self.alive[b, c] = True
        self.E[b, c], self.W[b, c] = Ec, Wd.gather(-1, src_k) * Ec
        self.blocked[b, c] = False
        self.bias[b, c] = self.bias[b, p]
        self.eta[b, c], self.price[b, c] = self.eta[b, p], self.price[b, p]
        half = self.bank[b, p] / 2
        self.bank[b, p], self.bank[b, c] = half, half
        self.z_obs[b, c] = self.z_obs[b, p].gather(-1, src_k) * Ec
        self.lq.view(B, N)[b, c] = 0.0
        self.lp.view(B, N)[b, c] = 0.0
        self.x[b, c] = 0.0
        if self.clonal:
            self.cl_L[b, c] = self.cl_L[b, p]
            self.cl_pr[b, c] = 0.0
        if getattr(self, "_cl_pay", None) is not None:                     # no cached income until the next recompute
            self._cl_pay[b, c] = 0.0
        pmap = torch.full((B * N,), -1, dtype=torch.long, device=dev)
        pmap[b * N + p] = b * N + c
        ax = self._in_slots(b * N + p, E_before)                           # existing axons into the parents (ascending)
        n_in = ax.numel()
        ax = ax[self.src[ax] != self.dst[ax]]
        n_ax = ax.numel()
        if ax.numel():
            jg, cg = self.src[ax], pmap[self.dst[ax]]
            jb, jl = jg // N, jg % N
            kk = self._first_slot(jg, cg % N)                              # the sender's first slot to the clone
            ok = (kk >= 0) & self.alive[jb, jl]
            kk = kk.clamp(min=0)
            ok = ok & ~self.blocked[jb, jl, kk]
            jb, jl, kk, ax = jb[ok], jl[ok], kk[ok], ax[ok]
            self.E[jb, jl, kk] = True
            self.W[jb, jl, kk] = self.W.view(-1)[ax]
            p2 = (jb * N + jl) * K + kk
            self._touch(jb * N + jl)
        else:
            p2 = torch.zeros(0, dtype=torch.long, device=dev)
        # caps: new axons dropped where the sender's out or the target's in count exceeds its cap (exact counts:
        # the counts before plus the changes at the touched slots)
        T = torch.unique(torch.cat([(crow[:, None] * K + torch.arange(K, device=dev)).reshape(-1), p2]))
        e0, e1 = E_before.reshape(-1)[T], self.E.reshape(-1)[T]
        dl = e1.float() - e0.float()
        outdeg = outdeg0.reshape(-1).double().index_add(0, self.src[T], dl.double())
        indeg = indeg0.reshape(-1).double().index_add(0, self.dst[T], dl.double())
        nw = T[e1 & ~e0]
        drop = nw[(outdeg[self.src[nw]] > cfg.max_out) | (indeg[self.dst[nw]] > cfg.max_in)]
        if drop.numel():
            self.E.view(-1)[drop] = False
            self.W.view(-1)[drop] = self.W.view(-1)[drop] * 0.0
            one = torch.ones(drop.numel(), dtype=torch.float64, device=dev)
            outdeg = outdeg.index_add(0, self.src[drop], -one)
            indeg = indeg.index_add(0, self.dst[drop], -one)
        self._touch(b * N + p, b * N + c)
        self._deg_cache = (self.wiring_key(), outdeg.view(B, N).to(outdeg0.dtype), indeg.view(B, N).to(indeg0.dtype))
        if cfg.timing:
            self.op_count["clonal"] += 16 * n * K + 2 * L2 * (rr.numel() + n_ax) + 3 * n_in + 8 * T.numel()

    def _clonal_resolve(self):
        """End of the probation segment (fixed game rule): challenger and incumbent compare e = w zn of this segment
        (zn: own normalized synapse evidence); the lower e loses its axon (a tie: the challenger). Returns the number of
        contests. O(contests)."""
        B, N, K = self.B, self.N, self.K
        ch, inc = self.pr_ch, self.pr_inc
        self.cl_pr = torch.zeros(B, N, device=self.device)
        if ch.numel() == 0:
            return 0
        Ef, Wf, zf = self.E.reshape(-1), self.W.reshape(-1), self.earn_avg_d.reshape(-1)
        e_ch, e_inc = Wf[ch] * zf[ch], Wf[inc] * zf[inc]
        both = Ef[ch] & Ef[inc]                                            # (an axon may be gone: its owner died)
        lose_ch, lose_inc = both & (e_ch <= e_inc), both & (e_ch > e_inc)
        gone = torch.cat([ch[lose_ch], inc[lose_inc]])
        if gone.numel():
            self.E_ver += 1
            self.E, self.W = self.E.clone(), self.W.clone()
            self.E.view(-1)[gone] = False
            self.W.view(-1)[gone] = 0.0
            self.z_obs.view(-1)[gone] = 0.0
            self.earn_avg_d.reshape(-1)[gone] = 0.0
        self.cl_pr.view(-1).index_add_(0, torch.cat([ch // K, inc // K]), torch.ones(2 * ch.numel(), device=self.device))
        self.n_won += int(lose_inc.sum())
        self.n_lost += int(lose_ch.sum())
        n = ch.numel()
        self.pr_ch = self.pr_inc = torch.zeros(0, dtype=torch.long, device=self.device)
        return n

    def _clonal_income(self, live):
        """Once per segment, O(axons): own e = mean over own axons of w zn; L = EMA of e (rate earn_rate); income per own
        out axon per control step = slot_pay tanh(L) (live hidden agents)."""
        cfg, B, N = self.cfg, self.B, self.N
        BN, dev = B * N, self.device
        lv = live[self.E.reshape(-1)[live]]                                # the axons left after the contests
        own = self.src[lv]
        es = torch.zeros(BN, device=dev).index_add_(0, own, self.W.reshape(-1)[lv] * self.earn_avg_d.reshape(-1)[lv])
        cnt = torch.zeros(BN, device=dev).index_add_(0, own, torch.ones(lv.numel(), device=dev))
        e = (es / cnt.clamp(min=1)).view(B, N)
        self.cl_L = self.cl_L + cfg.earn_rate * (e - self.cl_L)
        if cfg.trophic > 0:                                                # trophic support replaces slot_pay tanh(L)
            pay = self._clonal_trophic(lv) * (self.alive & self.hidden)
        else:
            pay = cfg.slot_pay * cnt.view(B, N) * torch.tanh(self.cl_L) * (self.alive & self.hidden)
        if cfg.clonal_every > 1:
            self._cl_pay = pay
        self.credit = self.credit + pay
        self.credit_dop = self.credit

    def _die_gift(self, die):
        """DIE with die_gift: the dying agent's bank is split equally among its live hidden direct neighbours (own out
        targets and own in senders, existing axons). O(dying x K). Returns the op count."""
        B, N, K, dev = self.B, self.N, self.K, self.device
        b, i = die.nonzero(as_tuple=True)
        j = self.nbr[b, i]                                                 # (n,K)
        bj = b[:, None].expand_as(j)
        conn = (self.E[b, i] | self.incoming((b, i))) & ~self.is_self[b, i]
        recv = conn & self.alive[bj, j] & self.hidden[j] & ~die[bj, j]
        cnt = recv.sum(-1)
        share = torch.where(cnt > 0, self.bank[b, i].clamp(min=0) / cnt.clamp(min=1), 0.0)
        bank = self.bank.clone()
        bank.view(-1).index_add_(0, (bj * N + j)[recv], share[:, None].expand_as(j)[recv])
        bank[b, i] = 0.0
        self.bank = bank
        return 6 * len(b) * K

    def _clonal_trophic(self, lv):
        """Trophic support (fixed game rule, once per segment, O(axons)): each live agent j hands out a fixed budget
        trophic (1 + mean segment dop)+ per control step to its own input axons, split by relu(w zn) (zn: the axon's
        normalized synapse evidence at j), equally if all are 0. One hop: paid to the axon's owner, never passed on.
        Returns the pay per agent (B,N) per control step."""
        cfg, B, N = self.cfg, self.B, self.N
        BN, dev = B * N, self.device
        src, dst = self.src[lv], self.dst[lv]
        pos = (self.W.reshape(-1)[lv] * self.earn_avg_d.reshape(-1)[lv]).clamp(min=0)
        s = torch.zeros(BN, device=dev).index_add_(0, dst, pos)
        c = torch.zeros(BN, device=dev).index_add_(0, dst, torch.ones(lv.numel(), device=dev))
        share = torch.where(s[dst] > 0, pos / s[dst].clamp(min=1e-30), 1.0 / c[dst].clamp(min=1))
        bud = cfg.trophic * (1 + self._cl_dsum / (self.seg * cfg.clonal_every)).clamp(min=0)   # per env, per control step
        bud_j = (bud[:, None] * self.alive).reshape(-1)
        pay = torch.zeros(BN, device=dev).index_add_(0, src, bud_j[dst] * share)
        self._cl_dsum = torch.zeros_like(self._cl_dsum)
        return pay.view(B, N)

    def _clonal_cand(self, bb, ii, j, indeg):
        """Per candidate of deciders (bb, ii): target full (indeg >= max_in), tanh(own e of that slot / w_ref)."""
        bj = bb[:, None]
        full = (indeg[bj, j] >= self.cfg.max_in).float()
        e = torch.tanh(self.W[bb, ii] * self.earn_avg_d[bb, ii] / self._w_ref())
        return [full[..., None], e[..., None]]

    # ------------------------------------------------------------------ game "trophic"
    def _tr_ops(self, op, value):
        """DIVIDE (before the base step, which applies EDIT, SET_W, CUT, SET_B). Checked once at the op: a live hidden HN
        with bank > tr_div_bank T and a dormant near place (else a NOOP). Fee tr_div_fee T, then bank 50/50; twins: the
        parent keeps w + delta, the child gets w - delta, delta_k = w_delta * vk_k (the decision's latent edit)."""
        cfg, B, N, K, dev = self.cfg, self.B, self.N, self.K, self.device
        t0 = time.perf_counter()
        T = cfg.tr_T
        vk = value[..., 1:] if value.dim() == 3 else torch.zeros(B, N, K, device=dev)
        dv = (op == OP_DIVIDE) & self.alive & self.hidden & (self.bank > cfg.tr_div_bank * T)
        n_ops = 6 * op.numel()
        cl = self._claim(dv) if dv.any() else None
        if cl is not None:
            b, p, c, _ = cl
            fee = cfg.tr_div_fee * T
            self.bank = self.bank.clone()
            self.bank[b, p] -= fee                                         # fee first; the clone splits the rest 50/50
            self.tr_fee[b, p] += fee
            lim = cfg.value_scale * cfg.w_max
            Ep, Wp = self.E[b, p], self.W[b, p]
            d = cfg.w_delta * vk[b, p] * Ep
            self._clonal_clone(b, p, c, vk, sign=-1.0)                     # child: w - delta (E, W cloned inside)
            self.W[b, p] = (Wp + d).clamp(-lim, lim) * Ep                  # parent: w + delta
            if getattr(self, "_dW_acc", None) is not None:                 # the parent's +delta is its own edit
                self._dW_acc[b, p] += self.W[b, p] - Wp
                self._dW_acc[b, c] = 0.0
                self._db_acc[b, c] = 0.0
            self.tr_age[b, c] = 0.0
            self.tr_S[b, c] = 0.0
            self.tr_inc_s[b, c], self.tr_inc_f[b, c] = self.tr_inc_s[b, p], self.tr_inc_f[b, p]
            self.tr_mts[b, c] = self.tr_mts[b, p]
            self.tr_born[b, c] = True
            fl = ((b * N + c)[:, None] * K + torch.arange(K, device=dev)).reshape(-1)
            self.tr_share[fl] = 0.0
            self.n_tdiv += len(c)
            self.births += len(c)
            n_ops += 14 * len(c) * K
        if cfg.timing:
            self.tm["clonal"] += time.perf_counter() - t0
            self.op_count["clonal"] += n_ops

    def _tr_kill(self, dead):
        """Death by bankruptcy, sparse: the dead rows and the existing axons into them go (O(dead x K + their in-axons));
        degrees updated from the removed axons."""
        cfg, B, N, K, dev = self.cfg, self.B, self.N, self.K, self.device
        b, i = dead.nonzero(as_tuple=True)
        n = len(b)
        if n == 0:
            return
        outdeg, indeg = self.degrees()
        r = b * N + i
        rows = (r[:, None] * K + torch.arange(K, device=dev)).reshape(-1)
        Ef = self.E.reshape(-1)
        out_ax = rows[Ef[rows]]
        in_ax = self._in_slots(r)
        gone = torch.unique(torch.cat([out_ax, in_ax]))
        self.E_ver += 1
        if getattr(self, "_fcsr", None) is not None:                       # (in place: rows reported to the kept matrix)
            E, W = self.E, self.W
            self._touch(gone // K)
        else:
            E, W = self.E.clone(), self.W.clone()
        E.view(-1)[gone] = False
        W.view(-1)[gone] = 0.0
        one = torch.ones(gone.numel(), device=dev)
        od = outdeg.reshape(-1).to(torch.float32).index_add(0, self.src[gone], -one)
        idg = indeg.reshape(-1).index_add(0, self.dst[gone], -one)
        self.E, self.W = E, W
        self._deg_cache = (self.wiring_key(), od.view(B, N).round().to(outdeg.dtype), idg.view(B, N))
        self.trace[gone] = 0.0
        self.z_obs.view(-1)[gone] = 0.0
        self.earn_avg_d.reshape(-1)[gone] = 0.0
        if getattr(self, "tr_share", None) is not None:
            self.tr_share[gone] = 0.0
        self.blocked = self.blocked.clone()
        self.blocked[b, i] = False
        self.alive = self.alive.clone()
        self.alive[b, i] = False
        for nm in ("bias", "x", "bank", "tr_S"):
            if getattr(self, nm, None) is None:
                continue
            t = getattr(self, nm).clone()
            t[b, i] = 0.0
            setattr(self, nm, t)
        self.n_tdeath += n
        if cfg.timing:
            L2 = max(1, (B * N * K - 1).bit_length())
            self.op_count["clonal"] += 3 * n * K + 2 * L2 * n + 3 * in_ax.numel() + 12 * gone.numel() + 8 * n

    def _tr_pay(self, live):
        """Once per segment (fixed game rule, O(axons)): each live non-sensor HN j issues T seg, split over its existing input
        axons by s_ij = |w| relu(sign(w) zhat - theta) (zhat: the axon's own synapse evidence, slow average); paid to the
        axon's owner, never passed on. No claim: the budget goes to j's demand stock (capped); a claimed segment adds
        tr_release of the stock to the payout. Sets credit (income per step); upkeep per step returned (B,N)."""
        cfg, B, N, K, dev = self.cfg, self.B, self.N, self.K, self.device
        BN, T, seg = B * N, cfg.tr_T, self.seg
        cap = cfg.tr_stock_cap * T * seg
        w = self.W.reshape(-1)[live]
        zh = self.z_obs.reshape(-1)[live]
        src, dst = self.src[live], self.dst[live]
        s = w.abs() * torch.relu(torch.sign(w) * zh - cfg.tr_theta)
        ssum = torch.zeros(BN, device=dev).index_add_(0, dst, s)
        issuer = (self.alive & ~self.is_input[None]).reshape(-1)
        claimed = issuer & (ssum > 0)
        S = self.tr_S.reshape(-1)
        rel = cfg.tr_release * S * claimed
        payout = issuer * T * seg + rel
        S = torch.where(issuer & ~claimed, (S + T * seg).clamp(max=cap), S - rel) * issuer
        self.tr_S = S.view(B, N)
        share = s / ssum[dst].clamp(min=1e-30)
        pay = torch.zeros(BN, device=dev).index_add_(0, src, payout[dst] * share) / seg
        self.tr_share.index_fill_(0, self._tr_lv, 0.0)                     # per own axon (observed): zero the old, set the new
        self.tr_share.index_copy_(0, live, share)
        self._tr_lv = live
        cnt = torch.zeros(BN, device=dev).index_add_(0, src, torch.ones_like(s))
        mts = torch.zeros(BN, device=dev).index_add_(0, src, S[dst] / cap)
        self.tr_mts = (mts / cnt.clamp(min=1)).view(B, N)
        wsum = torch.zeros(BN, device=dev).index_add_(0, src, w.abs())
        self.tr_claim = (claimed.sum() / issuer.sum().clamp(min=1)).item()
        inc = pay.view(B, N)
        if cfg.tr_plus_edit:                                               # variant: + T x the edit x z pay
            inc = inc + T * self.credit
        self.credit = inc
        self.credit_dop = inc
        self.tr_inc_s = self.tr_inc_s + 0.05 * (inc - self.tr_inc_s)
        self.tr_inc_f = self.tr_inc_f + 0.3 * (inc - self.tr_inc_f)
        h = self.alive & self.hidden
        self.tr_age = torch.where(h, self.tr_age + 1, 0.0)
        upkeep = T * (cfg.tr_upkeep + cfg.tr_axon * cnt.view(B, N) + cfg.tr_wsum * wsum.view(B, N)) * h
        if cfg.timing:
            A = live.numel()
            self.op_count["clonal"] += 30 * A + 30 * BN
        return upkeep

    def _tr_own(self):
        """Own observations: tanh(bank / div bank), tanh(income EMA / T), tanh(5 trend / T), tanh(age / 100), target stock."""
        cfg, T = self.cfg, self.cfg.tr_T
        if getattr(self, "tr_S", None) is None:
            return torch.zeros(self.B, self.N, 5, device=self.device)
        return torch.stack([torch.tanh(self.bank / (cfg.tr_div_bank * T)), torch.tanh(self.tr_inc_s / T),
                            torch.tanh(5 * (self.tr_inc_f - self.tr_inc_s) / T), torch.tanh(self.tr_age / 100), self.tr_mts], -1)

    def _tr_cand(self, bb, ii, j):
        """Per candidate of deciders (bb, ii): target stock / cap, own share of the target's budget (own axon)."""
        cfg = self.cfg
        if getattr(self, "tr_S", None) is None:
            z = torch.zeros(*j.shape, 1, device=self.device)
            return [z, z]
        cap = cfg.tr_stock_cap * cfg.tr_T * self.seg
        st = self.tr_S[bb[:, None], j] / cap
        sh = self.tr_share.view(self.B, self.N, self.K)[bb, ii]
        return [st[..., None], sh[..., None]]

    def _tr_wake(self):
        """Fixed local event rule, the same for all: own income surprise, own out axon lost, own bank crossing the
        division threshold, own birth; dopamine surprise (with prob wake_dop) and chance (wake_bg). No wake from a
        neighbour's degree."""
        cfg, B, N, dev = self.cfg, self.B, self.N, self.device
        outdeg, _ = self.degrees()
        thr = cfg.tr_div_bank * cfg.tr_T
        st = self._tev
        if cfg.timing:
            self.op_count["clonal"] += 25 * B * N
        if st is None or self.t == 0 and self.age == 0:
            self._tev = {"c_mean": self.credit.clone(), "c_var": torch.full_like(self.credit, cfg.tr_T ** 2),
                         "g_mean": self.G.clone(), "g_var": torch.full_like(self.G, 1e-6),
                         "outdeg": outdeg.clone(), "bank": self.bank.clone()}
            self.tr_born = torch.zeros_like(self.tr_born)
            return torch.ones(B, N, dtype=torch.bool, device=dev)
        r = cfg.wake_rate
        z = (self.credit - st["c_mean"]) / (st["c_var"].sqrt() + 1e-12)
        zg = (self.G - st["g_mean"]) / (st["g_var"].sqrt() + 1e-6)
        rnd = torch.rand(B, N, generator=self.trial_gen, device=dev)
        cause = [z.abs() > cfg.wake_z, outdeg < st["outdeg"], (self.bank > thr) & (st["bank"] <= thr), self.tr_born,
                 (zg.abs() > cfg.wake_z)[:, None] & (rnd < cfg.wake_dop),
                 torch.rand(B, N, generator=self.trial_gen, device=dev) < cfg.wake_bg]
        if cfg.tr_wake == "lean":                                          # no income-surprise / axon-lost wakes
            cause[0], cause[1] = torch.zeros_like(cause[0]), torch.zeros_like(cause[1])
        wake = cause[0]
        for c_ in cause[1:]:
            wake = wake | c_
        for q, c_ in enumerate(cause):                                     # (logged; live agents only)
            self.tr_wk[q] += int((c_ & self.alive).sum())
        dc, dg = self.credit - st["c_mean"], self.G - st["g_mean"]
        st["c_mean"], st["c_var"] = st["c_mean"] + r * dc, (1 - r) * (st["c_var"] + r * dc * dc)
        st["g_mean"], st["g_var"] = st["g_mean"] + r * dg, (1 - r) * (st["g_var"] + r * dg * dg)
        st["outdeg"], st["bank"] = outdeg.clone(), self.bank.clone()
        self.tr_born = torch.zeros_like(self.tr_born)
        return wake

    # ------------------------------------------------------------------ game "castes"
    def _caste_pay(self, e, ex):
        """Explorer pay (fixed game rule), once per segment, O(N). e (B,N): dopamine x own eps trace summed over the
        segment (per unit amplitude). Pay per control step: a^2 (e^2 - v) / seg, v the explorer's own running variance
        of e (the null expectation of e^2); then its running mean and variance follow e. Added to own credit."""
        cfg = self.cfg
        old = ex & (self.ex_n > 0)                                         # the first segment only sets the statistics
        pay = torch.where(old, self.amp.pow(2) * (e.pow(2) - self.ex_var), 0.0) / self.seg
        r = cfg.earn_rate
        first = ex & (self.ex_n == 0)
        d = e - self.ex_mu
        mu = torch.where(first, e, self.ex_mu + r * d)
        var = torch.where(first, e.pow(2), (1 - r) * (self.ex_var + r * d * d))
        self.ex_mu, self.ex_var = torch.where(ex, mu, self.ex_mu), torch.where(ex, var, self.ex_var)
        self.ex_n = self.ex_n + ex.float()
        self.ex_pay = pay
        self.credit = self.credit + pay
        self.credit_dop = self.credit

    def _row_axons(self, live, rows):
        """Indices into live (sorted flat slots of existing axons) of the axons owned by the given flat agent rows.
        O(rows log A + result)."""
        K = self.K
        if rows.numel() == 0:
            return torch.zeros(0, dtype=torch.long, device=self.device)
        lo = torch.searchsorted(live, rows * K)
        hi = torch.searchsorted(live, (rows + 1) * K)
        n = hi - lo
        start = torch.repeat_interleave(lo, n)
        off = torch.arange(int(n.sum()), device=self.device) - torch.repeat_interleave(torch.cumsum(n, 0) - n, n)
        return start + off

    def _ex_flush(self, e, exi, dop_i, S1, S2, nj, ld):
        """Explorers' pay sum e += sum_t dop_t m_t over the nj steps since the last flush, exactly, with the held eps:
        m_t = ld^(j+1) M + eps (1 - ld^(j+1)) / (1 - ld), M the trace at the last flush; S1 = sum dop_t ld^(j+1),
        S2 = sum dop_t (1 - ld^(j+1)) / (1 - ld) per env. Then M <- m at the last step. O(explorers) per flush."""
        if nj == 0 or exi.numel() == 0:
            return e
        M, eps = self.ex_m[exi], self.eps_h[exi]
        e = e.clone()
        e[exi] += M * S1[dop_i] + eps * S2[dop_i]
        self.ex_m[exi] = ld ** nj * M + eps * (1 - ld ** nj) / (1 - ld)
        return e

    def _nbr_frac(self, m):
        """(B,N): fraction of an agent's live candidate neighbours (self excluded) where m (B,N,K) is set. O(N K)."""
        bidx = torch.arange(self.B, device=self.device)[:, None, None]
        ok = self.alive[bidx, self.nbr] & ~self.is_self
        return (m & ok).sum(-1) / ok.sum(-1).clamp(min=1)

    # ------------------------------------------------------------------ game "colonies"
    def _colony_pool(self, live):
        """Pay pooling (fixed game rule), once per segment, O(axons): own credit -> mean of own credit and the credits
        of axon neighbours (in or out, one hop, counted per axon) in the same colony. From the raw credits only."""
        B, N = self.B, self.N
        cf = self.credit.reshape(-1)
        col = (self.colony + torch.arange(B, device=self.device)[:, None] * N).reshape(-1)
        s_, d_ = self.src[live], self.dst[live]
        same = (col[s_] == col[d_]) & (s_ != d_)
        s_, d_ = s_[same], d_[same]
        tot = cf.clone().index_add_(0, s_, cf[d_]).index_add_(0, d_, cf[s_])
        cnt = torch.ones_like(cf).index_add_(0, s_, torch.ones_like(cf[d_])).index_add_(0, d_, torch.ones_like(cf[s_]))
        self.credit = (tot / cnt).view(B, N)
        self.credit_dop = self.credit

    def _police_mask(self):
        """(B,N,K): candidate k sends an axon to agent i and belongs to another colony (both alive)."""
        bidx = torch.arange(self.B, device=self.device)[:, None, None]
        m = self.incoming() & (self.colony[bidx, self.nbr] != self.colony[..., None])
        if getattr(self, "alive", None) is not None:
            m = m & self.alive[bidx, self.nbr] & self.alive[..., None]
        return m & ~self.is_input[None, :, None]

    def _game_ops(self, op, target, value):
        """SET_ROLE (castes), POLICE and DIVIDE (colonies), before the base step applies the other ops."""
        cfg, B, N, K, dev = self.cfg, self.B, self.N, self.K, self.device
        t0 = time.perf_counter()
        v = value[..., 0] if value.dim() == 3 else value
        n_ops = 0
        if self.castes and getattr(self, "explorer", None) is not None:
            m = (op == OP_SET_ROLE) & self._role_mask()
            frac = (v / cfg.w_max).clamp(-1, 1)
            self.explorer = torch.where(m, frac > 0, self.explorer)
            self.amp = torch.where(m, cfg.caste_a_max * frac.clamp(min=0), self.amp)
            n_ops += 6 * B * N
        if self.colonies and getattr(self, "colony", None) is not None:
            pm = self._police_mask()
            tk = target[..., None]
            po = (op == OP_POLICE) & pm.gather(-1, tk).squeeze(-1)
            if po.any():                                                   # cut, and block that sender's slot (as CUT)
                self.E_ver += 1
                idx = self.in_flat.reshape(self.E.shape).gather(-1, tk).squeeze(-1)[po]
                E = self.E.reshape(-1).clone(); E[idx] = False
                self.E = E.view(B, N, K)
                bl = self.blocked.reshape(-1).clone(); bl[idx] = True
                self.blocked = bl.view(B, N, K)
                self.W = self.W * self.E
                if getattr(self, "z_obs", None) is not None:
                    self.z_obs.view(-1)[idx] = 0.0
                self.game_cost = self.game_cost + cfg.police_cost * po
                self.n_police += int(po.sum())
            dv = (op == OP_DIVIDE) & self._divide_mask()
            cl = self._claim(dv) if dv.any() else None
            if cl is not None:
                b, p, c, pk = cl
                self._spawn(b, p, c, pk)
                self.colony[b, c] = self.colony[b, p]
                self.game_cost[b, p] += cfg.divide_cost
                self.n_divide += len(c)
            n_ops += 4 * B * N * K + 4 * B * N                             # police mask (colony of each candidate)
        if cfg.timing:
            self.tm["games"] += time.perf_counter() - t0
            self.op_count["games"] += n_ops

    def _role_mask(self):
        m = self.hidden[None].expand(self.B, -1)
        return m & self.alive if getattr(self, "alive", None) is not None else m

    def _divide_mask(self):
        if getattr(self, "alive", None) is None:
            return torch.zeros(self.B, self.N, dtype=torch.bool, device=self.device)
        return self.alive & self.hidden & self._free_near().any(-1)

    def _game_obs(self):
        """castes (B,N,4): explorer, amplitude / a_max, tanh(rms of own post signal), fraction of explorer neighbours.
        colonies (B,N,3): founder (colony id = own index), fraction of same-colony neighbours, foreign inputs / max_in."""
        B, N, dev = self.B, self.N, self.device
        if self.castes:
            if getattr(self, "explorer", None) is None:
                return torch.zeros(B, N, 4, device=dev)
            return torch.stack([self.explorer.float(), self.amp / max(self.cfg.caste_a_max, 1e-12),
                                torch.tanh(self.stim.sqrt()), self._nbr_frac(self.explorer[torch.arange(B, device=dev)[:, None, None], self.nbr])], -1)
        if getattr(self, "colony", None) is None:
            return torch.zeros(B, N, 3, device=dev)
        bidx = torch.arange(B, device=dev)[:, None, None]
        same = self.colony[bidx, self.nbr] == self.colony[..., None]
        founder = (self.colony == torch.arange(N, device=dev)[None]).float()
        return torch.stack([founder, self._nbr_frac(same),
                            self._police_mask().sum(-1) / self.cfg.max_in], -1)

    def game_stats(self) -> dict:
        """Logged: castes (explorer fraction of live hidden agents, mean explorer amplitude); colonies (colonies
        among live non-sensor agents, mean / max colony size, POLICE cuts and DIVIDE births so far)."""
        if self.castes and getattr(self, "explorer", None) is not None:
            h = self.alive & self.hidden
            ex = self.explorer & h
            return {"ex_frac": (ex.sum() / h.sum().clamp(min=1)).item(),
                    "ex_amp": ((self.amp * ex).sum() / ex.sum().clamp(min=1)).item()}
        if self.colonies and getattr(self, "colony", None) is not None:
            live = (self.alive & ~self.is_input[None]).float()
            size = torch.zeros_like(live).scatter_add_(1, self.colony, live)
            n_col = (size > 0).sum(1).float()
            return {"colonies": n_col.mean().item(), "col_size": (live.sum(1) / n_col.clamp(min=1)).mean().item(),
                    "col_max": size.amax(1).float().mean().item(), "police": self.n_police, "divides": self.n_divide}
        if self.clonal and getattr(self, "cl_L", None) is not None:
            h = self.alive & self.hidden
            return {"contests": self.n_contest, "c_won": self.n_won, "c_lost": self.n_lost, "c_div": self.n_cdiv,
                    "c_die": self.n_die, "c_L": (self.cl_L[h].mean().item() if h.any() else 0.0),
                    "c_live": h.sum().item() / self.B}
        if self.lgame:
            return self._led_stats()
        if self.tgame and getattr(self, "tr_S", None) is not None:
            h = self.alive & self.hidden
            nh = h.sum().clamp(min=1)
            T = self.cfg.tr_T
            nb = (self.alive & ~self.is_input[None]).sum().clamp(min=1)
            return {"t_live": h.sum().item() / self.B, "t_div": self.n_tdiv, "t_death": self.n_tdeath,
                    "t_bank": ((self.bank * h).sum() / nh).item() / T, "t_inc": ((self.credit * h).sum() / nh).item() / T,
                    "t_stock": (self.tr_S.sum() / nb).item() / (self.cfg.tr_stock_cap * T * self.seg),
                    "t_claim": self.tr_claim, "t_out": ((self.E.sum(-1) * h).sum() / nh).item(),
                    "t_wake": "/".join(str(x) for x in self.tr_wk)}
        out = {}
        if self.junc and getattr(self, "jopen", None) is not None:
            self._jfresh()
            h = (self.alive & self.hidden).reshape(-1)
            d = self._jdeg[h]
            out.update({"j_deg": d.mean().item() if d.numel() else 0.0, "j_frac": (d > 0).float().mean().item() if d.numel() else 0.0,
                        "j_n": self._jn / self.B, "police": self.n_police, "j_open": self.n_jopen, "j_close": self.n_jclose})
        if self.osc and getattr(self, "nu", None) is not None:
            o = self.is_osc[None].expand(self.B, -1) & self.alive
            out.update({"osc_n": o.sum().item() / self.B, "osc_nu": self.nu[o].mean().item() if o.any() else 0.0,
                        "osc_R": self.R[o].mean().item() if o.any() else 0.0,
                        "osc_kappa": self.kappa[o].mean().item() if o.any() else 0.0, "tunes": getattr(self, "n_tune", 0)})
        if self.spike and getattr(self._spk, "theta", None) is not None:
            out.update(self._spk.stats(self.alive))
        if self.cfg.slow_obs and getattr(self, "G_slow", None) is not None:
            out["tonic"] = (self.G_slow - self.G_max).mean().item()
        if self.cons_lens and getattr(self, "n_len", None) is not None:
            out["tag_lens"] = "/".join(str(n) for n in self.n_len)
        return out


    # ------------------------------------------------------------------ game "junctions"
    def _junc_edges(self):
        """Undirected junction list from the channel list: i-j is coupled if either holds a channel to the other (both
        alive), counted once. O(channels); also each agent's channels held (out) and held toward it (in)."""
        B, N, dev = self.B, self.N, self.device
        f = self.jlist
        af = self.alive.reshape(-1)
        f = f[af[self.src[f]] & af[self.dst[f]]]
        a, b = self.src[f], self.dst[f]
        rev = self.jopen.reshape(-1)[self.in_flat[f]] & self.in_valid.reshape(-1)[f]   # the other side holds one back
        keep = ~(rev & (a > b))
        self._jA, self._jB = a[keep], b[keep]
        one = torch.ones(self._jA.numel(), device=dev)
        self._jdeg = torch.zeros(B * N, device=dev).index_add_(0, self._jA, one).index_add_(0, self._jB, one)
        one = torch.ones(f.numel(), device=dev)
        self._jheld_out = torch.zeros(B * N, device=dev).index_add_(0, a, one)
        r = self.in_slot.reshape(-1)[f]                                    # target's slot of the holder: POLICE sees the
        rf = b * self.K + r.clamp(min=0)                                   # channel there (duplicate candidates: one slot)
        vis = (r >= 0) & (self.in_flat[rf] == f) & self.in_valid.reshape(-1)[rf]
        self._jheld_in = torch.zeros(B * N, device=dev).index_add_(0, b[vis], one[vis])
        self._jn = int(self._jA.numel())
        self._j_dirty = False
        if self.cfg.timing:
            self.op_count["ext"] += 12 * f.numel() + 3 * B * N

    def _jfresh(self):
        if getattr(self, "_j_dirty", True):
            self._junc_edges()

    def _jfilter(self):
        """Drop channels that are closed or have a dead end from the list (and the dense lookup). O(channels)."""
        f = self.jlist
        af = self.alive.reshape(-1)
        jo = self.jopen.reshape(-1)
        bad = ~(af[self.src[f]] & af[self.dst[f]])
        jo[f[bad]] = False
        self.jlist = f[jo[f]]
        self._j_dirty = True

    def _jset(self, idx, val: bool):
        """Open (val True) or close channels at flat slots idx: in place on the lookup, and the list. O(changes + channels)."""
        if idx.numel() == 0:
            return
        self.jopen.view(-1)[idx] = val
        self._j_dirty = True
        self.jlist = torch.cat([self.jlist, idx]).unique() if val else self.jlist[self.jopen.reshape(-1)[self.jlist]]

    def _junc_mix(self, v):
        """(B,N): mean of own value and the direct junction partners' values (one hop, nothing chained)."""
        vf = v.reshape(-1)
        tot = vf.clone().index_add_(0, self._jA, vf[self._jB]).index_add_(0, self._jB, vf[self._jA])
        return (tot / (1 + self._jdeg)).view(v.shape)

    def _junc_police_mask(self):
        """(B,N,K): candidate k holds a channel to agent i (both alive): i may POLICE it."""
        B, K = self.B, self.K
        bidx = torch.arange(B, device=self.device)[:, None, None]
        held = self.jopen.reshape(-1)[self.in_flat].view(B, self.N, K) & self.in_valid
        return held & self.alive[..., None] & self.alive[bidx, self.nbr]

    def _junc_mask(self):
        """(B,N,K): JUNCTION may toggle the own channel to candidate k: a live hidden near candidate that lists the agent
        too, not blocked; opening only while both have fewer than junction_max partners (closing always)."""
        B, N, dev = self.B, self.N, self.device
        self._jfresh()
        bidx = torch.arange(B, device=dev)[:, None, None]
        deg = self._jdeg.view(B, N)
        ok = self.near_slots & self.hidden[self.nbr] & self.in_valid & ~self.is_self & ~self.jblock \
            & self.alive[bidx, self.nbr] & (self.alive & self.hidden)[..., None]
        room = (deg < self.cfg.junction_max)[..., None] & (deg[bidx, self.nbr] < self.cfg.junction_max)
        return ok & (self.jopen | room)

    def _junc_rows(self, bb, ii, need=(True, True)):
        """For agents (bb[n], ii[n]) only (deciders): JUNCTION targets, POLICE targets, own channels, each (n, K).
        The same values as the rows of _junc_mask(), _junc_police_mask(), jopen. O(n K). need: (junction, police) masks."""
        cfg = self.cfg
        self._jfresh()
        if not need[0]:                                                    # POLICE targets only
            j = self.nbr[bb, ii]
            held = self.jopen.reshape(-1)[self.in_flat.view(self.B, self.N, self.K)[bb, ii]] & self.in_valid[bb, ii]
            if cfg.timing:
                self.op_count["ext"] += 6 * bb.numel() * self.K
            return None, held & self.alive[bb[:, None], j] & self.alive[bb, ii][:, None], None
        j = self.nbr[bb, ii]
        bj = bb[:, None]
        al = self.alive[bj, j]
        deg = self._jdeg.view(self.B, self.N)
        jo = self.jopen[bb, ii]
        ok = self.near_slots & self.hidden[j] & self.in_valid[bb, ii] & ~self.is_self[bb, ii] & ~self.jblock[bb, ii] \
            & al & (self.alive[bb, ii] & self.hidden[ii])[:, None]
        room = (deg[bb, ii] < cfg.junction_max)[:, None] & (deg[bj, j] < cfg.junction_max)
        held = self.jopen.reshape(-1)[self.in_flat.view(self.B, self.N, self.K)[bb, ii]] & self.in_valid[bb, ii]
        pm = held & al & self.alive[bb, ii][:, None]
        if cfg.timing:
            self.op_count["ext"] += 16 * bb.numel() * self.K
        return ok & (jo | room), pm, jo

    def decider_extra(self, bb, ii):
        """Lazy observations (per-candidate masks) of the deciders only."""
        if not self.junc:
            return {}
        jm, pm, jo = self._junc_rows(bb, ii)
        return {"junc_mask": jm, "police_mask": pm, "junc_open": jo}

    def _junc_ops(self, op, target):
        """POLICE (close a neighbour's channel to me and block it, police_cost) then JUNCTION (toggle my own channel).
        Masks for the agents that chose these ops only."""
        cfg, B, N, K = self.cfg, self.B, self.N, self.K
        bb, ii = ((op == OP_POLICE) | (op == OP_JUNCTION)).nonzero(as_tuple=True)
        if bb.numel() == 0:
            return
        tg = target[bb, ii]
        isp = op[bb, ii] == OP_POLICE
        po = isp.clone()
        if isp.any():
            _, pm, _ = self._junc_rows(bb[isp], ii[isp], need=(False, True))
            po[isp] = pm.gather(-1, tg[isp][:, None]).squeeze(-1)
        if po.any():
            idx = self.in_flat.view(B, N, K)[bb[po], ii[po], tg[po]]
            self._jset(idx, False)
            self.jblock.view(-1)[idx] = True
            self.game_cost[bb[po], ii[po]] += cfg.police_cost
            self.n_police += int(po.sum())
            self._junc_edges()                                             # (degrees for the JUNCTION masks)
        isj = ~isp
        bb, ii, tg = bb[isj], ii[isj], tg[isj]
        jt = torch.zeros_like(isj[isj])
        if bb.numel():
            jm, _, _ = self._junc_rows(bb, ii)
            jt = jm.gather(-1, tg[:, None]).squeeze(-1)
        if jt.any():
            fl = ((bb * N + ii) * K + tg)
            cur = self.jopen.reshape(-1)[fl]
            self._jset(fl[jt & cur], False)                                 # closings first
            if (jt & ~cur).any():
                self._junc_edges()
            o = jt & ~cur                                                  # openings: in random order, each accepted while both
            ob, oi, ot = bb[o], ii[o], tg[o]                               # ends have room (an already coupled pair always)
            if ob.numel():
                ok_ = self._junc_admit(ob, oi, ot)
                ob, oi, ot = ob[ok_], oi[ok_], ot[ok_]
                self._jset((ob * N + oi) * K + ot, True)            # (edges rebuilt when next needed)
            self.n_jopen += int(ob.numel())
            self.n_jclose += int((jt & cur).sum())

    def _junc_admit(self, ob, oi, ok):
        """Which simultaneous openings (env ob, agent oi, slot ok) fit under junction_max: in a random order, an opening is
        admitted if, at both ends, the openings before it plus the current degree stay below the cap (conservative)."""
        N, dev = self.N, self.device
        a = ob * N + oi
        b = ob * N + self.nbr[ob, oi, ok]
        fl = (a * self.K + ok)
        coupled = self.jopen.reshape(-1)[self.in_flat[fl]] & self.in_valid.reshape(-1)[fl] \
            & self.alive.reshape(-1)[b]                                    # the other side already holds a channel to me
        n = a.numel()
        order = torch.randperm(n, generator=self.gen, device=dev)
        pos = torch.empty_like(order); pos[order] = torch.arange(n, device=dev)
        ends = torch.cat([a, b]); p2 = torch.cat([pos, pos]); new = torch.cat([~coupled, ~coupled])
        key = ends * (n + 1) + p2                                          # rank of each opening among new ones at that end
        srt = key.argsort()
        e_s, new_s = ends[srt], new[srt].long()
        cum = torch.cumsum(new_s, 0) - new_s
        first = torch.full((self.B * N,), cum.numel(), device=dev, dtype=torch.long).scatter_reduce(0, e_s, cum, "amin")
        rank = torch.empty_like(cum); rank[srt] = cum - first[e_s]
        room = self.cfg.junction_max - self._jdeg[ends].long()
        fit = (rank < room) | ~new
        return coupled | (fit[:n] & fit[n:])

    # ------------------------------------------------------------------ oscillator HNs (neuron = "osc")
    def _osc_forward(self, u, noise, x, oscm):
        """One control step of the oscillators: th += dt (2 pi nu - kappa u sin th) + s_th eps; r += dt a (R - r) + s_r rho;
        x = r cos th. Returns x (osc places replaced) and their post signal for axon credit: s_th eps (-kappa sin th)
        (osc_raw_trace: s_th eps). Stashes eps, rho, -u sin th for the evidence."""
        cfg = self.cfg
        dt, sn = cfg.osc_dt, torch.sin(self.th)
        rho = torch.randn(self.B, self.N, generator=self.gen, device=self.device) * cfg.osc_r_noise
        th = self.th + dt * (2 * np.pi * self.nu - self.kappa * u * sn) + noise
        r = (self.r + dt * cfg.osc_a * (self.R - self.r) + rho).clamp(min=0.0)
        self.th = torch.where(oscm, torch.remainder(th, 2 * np.pi), self.th)
        self.r = torch.where(oscm, r, self.r)
        x = torch.where(oscm, self.r * torch.cos(self.th), x)
        post = noise if cfg.osc_raw_trace else noise * (-self.kappa * sn)
        self._osc_tmp = (noise.reshape(-1), rho.reshape(-1), (-u * sn).reshape(-1))
        return x, post.reshape(-1)

    def _osc_evidence(self, dop, ld, oscf):
        """Own traces q_th = l q_th + eps, q_r = l q_r + rho; evidence this step (B*N, 3):
        dop q_th, dop q_r, dop q_th (-u sin th). Oscillators only."""
        eps, rho, dk = self._osc_tmp
        self.q_th = (ld * self.q_th + eps) * oscf
        self.q_r = (ld * self.q_r + rho) * oscf
        d = dop[:, None].expand(self.B, self.N).reshape(-1)
        return torch.stack([d * self.q_th, d * self.q_r, d * self.q_th * dk], -1)

    def _osc_pay(self, z):
        """TUNE pay (fixed game rule, once per segment): own TUNE steps since the last segment (in step-size units) times
        this segment's fresh evidence, each scaled by its own running size; added to own credit (per control step)."""
        cfg = self.cfg
        self.z_sq = self.z_sq + cfg.earn_rate * (z.pow(2) - self.z_sq)
        zn = z / (self.z_sq.sqrt() + 1e-12)
        pay = (self.tune_acc * zn).sum(-1) * self.is_osc[None] / self.seg
        self.tune_acc = torch.zeros_like(self.tune_acc)
        self.tune_ema = self.tune_ema + cfg.earn_rate * (pay - self.tune_ema)
        self.osc_pay = pay
        self.credit = self.credit + pay
        self.credit_dop = self.credit

    def _tune_mask(self):
        if self.spike:
            return self._spk.tune_mask(self.alive) if getattr(self, "alive", None) is not None else \
                self._spk.hid[None].expand(self.B, -1)
        if not self.osc or self.cfg.osc_frozen:
            return torch.zeros(self.B, self.N, dtype=torch.bool, device=self.device)
        m = self.is_osc[None].expand(self.B, -1)
        return m & self.alive if getattr(self, "alive", None) is not None else m

    def _tune_ops(self, op, d):
        """TUNE: own (nu, R, kappa) += step sizes x clip(d, -1, 1), clipped to [0.5, 4] Hz, [0, 1], [0, 2]."""
        m = (op == OP_TUNE) & self._tune_mask()
        if not m.any() or getattr(self, "nu", None) is None:
            return
        st = self.osc_c * d.clamp(-1, 1) * m[..., None]
        old = torch.stack([self.nu, self.R, self.kappa], -1)
        new = torch.stack([(self.nu + st[..., 0]).clamp(0.5, 4.0), (self.R + st[..., 1]).clamp(0.0, 1.0),
                           (self.kappa + st[..., 2]).clamp(0.0, 2.0)], -1)
        self.nu, self.R, self.kappa = new.unbind(-1)
        self.tune_acc = self.tune_acc + (new - old) / self.osc_c           # the steps actually taken
        self.n_tune = getattr(self, "n_tune", 0) + int(m.sum())

    def _ext_obs(self):
        """Own observations of the new rules: junctions (degree / max, tanh(pooled - raw credit)); osc (is osc, nu, R,
        kappa, sin th, cos th, tune pay EMA); slow_obs (tanh(2 (activity mean - slow mean)), tanh(slow G - decayed max))."""
        cfg, B, N, dev = self.cfg, self.B, self.N, self.device
        gs = cfg.grad_scale
        out = []
        if self.junc:
            if getattr(self, "jopen", None) is None:
                out.append(torch.zeros(B, N, 2, device=dev))
            else:
                self._jfresh()
                out.append(torch.stack([self._jdeg.view(B, N) / cfg.junction_max, torch.tanh(gs * N / 16 * self.j_gain)], -1))
        if self.osc:
            if getattr(self, "nu", None) is None:
                out.append(torch.zeros(B, N, 7, device=dev))
            else:
                o = self.is_osc[None].float().expand(B, N)
                out.append(torch.stack([o, o * (self.nu - 0.5) / 3.5, o * self.R, o * self.kappa / 2, o * torch.sin(self.th),
                                        o * torch.cos(self.th), torch.tanh(gs * N / 16 * self.tune_ema)], -1))
        if self.spike:
            if getattr(self._spk, "theta", None) is None:
                out.append(torch.zeros(B, N, 9, device=dev))
            else:
                out.append(self._spk.obs(self.alive, gs, N))
        if cfg.slow_obs:
            if getattr(self, "x_slow", None) is None or self.G_slow is None:
                out.append(torch.zeros(B, N, 2, device=dev))
            else:
                dv = torch.tanh(2 * (self.act_mean - self.x_slow.view(B, N)))
                out.append(torch.stack([dv, torch.tanh(self.G_slow - self.G_max)[:, None].expand(B, N)], -1))
        return torch.cat(out, -1)

    def masks(self, rows=None):
        """Action masks; rows = (bb, ii): for those agents only (agent-level game masks are O(N), computed for all and
        read at the rows; per-slot masks are built for the rows only)."""
        op_mask, set_mask, prune_mask, cut_mask = super().masks(rows)
        if rows is None:
            R = lambda t: t                                                # noqa: E731
            E_ = self.E
        else:
            bb, ii = rows
            R = lambda t: t[bb, ii]                                        # noqa: E731
            E_ = self.E[bb, ii]
        if self.cfg.struct_only:                                           # agents decide wiring; plasticity sets weights
            set_mask = set_mask & ~E_                                      # SET_W only makes new axons
            op_mask = op_mask.clone()
            op_mask[..., OP_SET_W] &= set_mask.any(-1)
            op_mask[..., OP_SET_B] = False
        if getattr(self, "alive", None) is not None and self._life_on:
            if rows is None:
                bidx = torch.arange(self.B, device=self.device)[:, None, None]
                set_mask = set_mask & self.alive[bidx, self.nbr] & self.alive[..., None]
            else:
                set_mask = set_mask & self.alive[bb[:, None], self.nbr[bb, ii]] & self.alive[bb, ii][..., None]
            op_mask = op_mask & R(self.alive)[..., None]
            op_mask[..., OP_SET_W] &= set_mask.any(-1)
            op_mask[..., OP_NOOP] = True
        if self.twins:                                                     # TWIN, APOPTOSE (at the verdict only)
            ap = (self.tw_sib >= 0) & self.tw_verdict & self.alive if getattr(self, "tw_sib", None) is not None \
                else torch.zeros(self.B, self.N, dtype=torch.bool, device=self.device)
            op_mask = torch.cat([op_mask, R(self._twin_mask())[..., None], R(ap)[..., None]], -1)
        if self.cons:                                                      # CAPTURE: only with own tagged axons
            if not self.twins:
                op_mask = torch.cat([op_mask, torch.zeros_like(op_mask[..., :2])], -1)
            cap = self._cons_obs()[..., 0] > 0
            if self._life_on and getattr(self, "alive", None) is not None:
                cap = cap & self.alive
            op_mask = torch.cat([op_mask, R(cap)[..., None]], -1)
        if self.games2 or self.junc or self.osc or self.spike:             # SET_ROLE, DIVIDE, POLICE
            pad = OP_SET_ROLE - op_mask.shape[-1]
            if pad > 0:
                op_mask = torch.cat([op_mask, torch.zeros_like(op_mask[..., :1]).expand(*op_mask.shape[:-1], pad)], -1)
            zero = torch.zeros(self.B, self.N, dtype=torch.bool, device=self.device)
            role = self._role_mask() if self.castes else zero
            div = self._divide_mask() if self.colonies else zero
            pol = self._police_mask().any(-1) if self.colonies and getattr(self, "colony", None) is not None else zero
            if self.junc and getattr(self, "jopen", None) is not None:      # junctions: POLICE closes a neighbour's channel
                self._jfresh()
                pol = (self._jheld_in.view(self.B, self.N) > 0) & self.alive
            op_mask = torch.cat([op_mask, R(role)[..., None], R(div)[..., None], R(pol)[..., None]], -1)
            if self.junc or self.osc or self.spike:                        # JUNCTION, TUNE
                jm = zero                                                  # JUNCTION: room for a partner or a channel to close
                if self.junc and getattr(self, "jopen", None) is not None:   # (O(N); a decider's target mask may still be empty)
                    jm = self.alive & self.hidden & ((self._jdeg.view(self.B, self.N) < self.cfg.junction_max)
                                                     | (self._jheld_out.view(self.B, self.N) > 0))
                op_mask = torch.cat([op_mask, R(jm)[..., None], R(self._tune_mask())[..., None]], -1)
            if self.osc and self.cfg.osc_frozen:                           # CONTROL: frozen network, no weight / bias edits
                op_mask = op_mask.clone()
                op_mask[..., OP_SET_W] = False
                op_mask[..., OP_SET_B] = False
                op_mask[..., OP_EDIT] = False
            if self.castes and getattr(self, "explorer", None) is not None:   # explorers do not tune weights or bias:
                exr = R(self.explorer)                                     # SET_W only makes new axons
                set_mask = set_mask & ~(exr[..., None] & E_)
                op_mask = op_mask.clone()
                op_mask[..., OP_SET_W] &= set_mask.any(-1)
                op_mask[..., OP_EDIT] &= ~exr
                op_mask[..., OP_SET_B] &= ~exr
        if self.clonal:                                                    # frozen weights: NOOP, DIE, DIVIDE, CONTEST only
            m = torch.zeros(*op_mask.shape[:-1], N_OPS_CLONAL, dtype=torch.bool, device=self.device)
            m[..., OP_NOOP] = True
            if self.cfg.clonal_lazy:                                      # any slot; checked once at the op
                self._cmask = torch.ones(*op_mask.shape[:-1], self.K, dtype=torch.bool, device=self.device)
            else:
                self._cmask = self._contest_mask(rows)                     # (n,K) for the deciders' rows only
            if getattr(self, "cl_L", None) is not None:
                if self.cfg.clonal_death == "choose":
                    m[..., OP_DIE] = R(self.alive & self.hidden)
                if self.cfg.clonal_lazy:                                   # O(1) per row: rich; room for an axon
                    rws = rows if rows is not None else tuple(t.reshape(-1) for t in torch.meshgrid(
                        torch.arange(self.B, device=self.device), torch.arange(self.N, device=self.device), indexing="ij"))
                    bb_, ii_ = rws
                    rich = self.alive[bb_, ii_] & self.hidden[ii_] & (self.bank[bb_, ii_] > self.cfg.div_bank)
                    m[..., OP_DIVIDE] = rich.view(m.shape[:-1])
                    m[..., OP_CONTEST] = self._contest_room(rws).view(m.shape[:-1])
                else:
                    m[..., OP_DIVIDE] = self._clonal_divide_mask(rows)     # (rows: already the rows)
                    m[..., OP_CONTEST] = self._cmask.any(-1)               # (rows: already the rows)
            op_mask = m
        if self.tgame:                                                     # NOOP, EDIT, SET_W, CUT, SET_B, DIVIDE only
            m = torch.zeros(*op_mask.shape[:-1], N_OPS_GAMES, dtype=torch.bool, device=self.device)
            al = R(self.alive)
            cut_mask = self.incoming(rows) & al[..., None]                 # CUT is an op of this game (whatever allow_cut)
            m[..., OP_NOOP] = True
            m[..., OP_SET_W] = op_mask[..., OP_SET_W]
            m[..., OP_SET_B] = op_mask[..., OP_SET_B] & al
            m[..., OP_EDIT] = op_mask[..., OP_EDIT] & al
            m[..., OP_CUT] = cut_mask.any(-1)
            if getattr(self, "tr_S", None) is not None:                    # O(1) per row; the free place is checked at the op
                m[..., OP_DIVIDE] = R(self.alive & self.hidden & (self.bank > self.cfg.tr_div_bank * self.cfg.tr_T))
            op_mask = m
            if self.cfg.timing:                                            # set / cut / edit masks of the rows
                self.op_count["cand_obs"] += 14 * set_mask.numel() + 10 * op_mask.shape[:-1].numel()
        if self.lgame:                                                     # NOOP, TRIAL, TRIAL_G, KEEP+-, REVERT, EXTEND, DIVIDE
            op_mask = self._led_masks(op_mask, prune_mask, rows)
        return op_mask, set_mask, prune_mask, cut_mask

    def _deciders(self, awake):
        return awake & self.alive if self._life_on else awake

    def _wake(self):
        """Event-driven decisions; a twin at its verdict is woken (a local event) so it can choose APOPTOSE."""
        if self.tgame:
            return self._tr_wake()
        if self.lgame:
            return self._led_wake()
        if self.spike and self.cfg.spike_wake > 0:                         # spiking HNs: own spike count, dopamine, max interval
            return self._spk.wake(self)
        w = super()._wake()
        if self.twins and getattr(self, "tw_verdict", None) is not None:
            w = w | self.tw_verdict
        return w

    def observe(self) -> dict:
        obs = super().observe()
        bidx = torch.arange(self.B, device=self.device)[:, None, None]
        e = self.earn_avg                                                  # what each own axon earned (slow average), scaled per env
        sav = torch.tanh(self.bank / self.cfg.div_bank) if self.cfg.upkeep > 0 or self.clonal else torch.zeros_like(self.bank)
        obs["own"] = torch.cat([obs["own"], sav[..., None], self.eta[..., None]], -1)
        if self.twins:                                                     # own twin status and own pair pay trace
            in_pair = (self.tw_sib >= 0).float()
            tw = torch.stack([in_pair, self._twin_active().float(), (self.tw_t.float() / self.cfg.twin_window).clamp(max=1),
                              torch.tanh(self.tw_trace), self.tw_verdict.float()], -1)
            obs["own"] = torch.cat([obs["own"], tw], -1)
        if self.cons:                                                      # own tags and pay change since tagging
            obs["own"] = torch.cat([obs["own"], self._cons_obs()], -1)
        if self.games2:
            obs["own"] = torch.cat([obs["own"], self._game_obs()], -1)
        if self.junc or self.osc or self.cfg.slow_obs or self.spike:
            obs["own"] = torch.cat([obs["own"], self._ext_obs()], -1)
        if self.tgame:                                                     # own bank, income, trend, age, target stock
            obs["own"] = torch.cat([obs["own"], self._tr_own()], -1)
            if self.cfg.timing:                                            # building the own observations of all agents
                self.op_count["cand_obs"] += 2 * obs["own"].numel()
        if self.lgame:                                                     # own ledger, trial, gain, savings
            obs["own"] = torch.cat([obs["own"], self._led_own()], -1)
            if self.cfg.timing:
                self.op_count["ledger"] += 20 * self.B * self.N
        if self.clonal:                                                    # own L, contests last segment; CONTEST targets
            L = self.cl_L if getattr(self, "cl_L", None) is not None else torch.zeros_like(self.bank)
            pr = self.cl_pr if getattr(self, "cl_L", None) is not None else torch.zeros_like(self.bank)
            obs["own"] = torch.cat([obs["own"], torch.tanh(L / self._w_ref())[..., None], pr[..., None]], -1)
            obs["contest_mask"] = self._cmask
            if "row_keys" in obs:                                          # built for the deciders' rows only
                obs["row_keys"] = obs["row_keys"] + ("contest_mask",)
        if self.junc:                                                      # POLICE targets, JUNCTION targets, own channels
            if self.cfg.lazy_cand:                                         # built for the deciders only (decider_extra)
                pass
            elif getattr(self, "jopen", None) is not None:
                obs["police_mask"], obs["junc_mask"], obs["junc_open"] = self._junc_police_mask(), self._junc_mask(), self.jopen
            else:
                z = torch.zeros(self.B, self.N, self.K, dtype=torch.bool, device=self.device)
                obs["police_mask"], obs["junc_mask"], obs["junc_open"] = z, z, z
        if self.colonies:
            obs["police_mask"] = self._police_mask() if getattr(self, "colony", None) is not None \
                else torch.zeros(self.B, self.N, self.K, dtype=torch.bool, device=self.device)
        obs["pooled"] = torch.cat([obs["own"].mean(1), obs["own"].amax(1)], -1)
        ed = self.earn_avg_d
        if self.cfg.lazy_cand:                                             # cand_obs() adds these for the deciders
            self._earn_obs = (e, ed)
        else:
            obs["cand"] = torch.cat([obs["cand"], torch.tanh(e)[..., None], torch.tanh(ed)[..., None], self.alive[bidx, self.nbr].float()[..., None]], -1)
            if self.clonal:
                B_, N_ = self.B, self.N
                bb, ii = (t.reshape(-1) for t in torch.meshgrid(torch.arange(B_, device=self.device),
                                                                 torch.arange(N_, device=self.device), indexing="ij"))
                ex = self._clonal_cand(bb, ii, self.nbr[bb, ii], self._obs_cache["indeg"])
                obs["cand"] = torch.cat([obs["cand"]] + [x.view(B_, N_, self.K, 1) for x in ex], -1)
            if self.tgame:
                B_, N_ = self.B, self.N
                bb, ii = (t.reshape(-1) for t in torch.meshgrid(torch.arange(B_, device=self.device),
                                                                 torch.arange(N_, device=self.device), indexing="ij"))
                ex = self._tr_cand(bb, ii, self.nbr[bb, ii])
                obs["cand"] = torch.cat([obs["cand"]] + [x.view(B_, N_, self.K, 1) for x in ex], -1)
        if "awake" in obs and self._life_on:
            obs["awake"] = obs["awake"] & self.alive
            self.awake = obs["awake"]
        return obs

    def fac_obs(self, bb: torch.Tensor, ii: torch.Tensor) -> torch.Tensor:
        """The latent head's factors only, for deciders (bb[n], ii[n]): (n, K, 4), the same values as
        cand_obs(bb, ii)[..., fac_idx]. All local: own synapses, own and target activity."""
        cfg = self.cfg
        t0 = time.perf_counter()
        az = self.act_z
        e, _ = self._earn_obs
        if fastk.HAVE_NUMBA and az.shape[-1] <= 4 and not (self.clonal or self.tgame) and self.nbr.is_contiguous():   # (one pass, same numbers)
            corr, amj = fastk.fac_rows(az, self.act_mean, self.nbr, bb, ii, self.N, self.K)
        else:
            j = self.nbr[bb, ii]
            bj = bb[:, None]
            corr = (az[bb, ii][:, None, :] * az[bj, j]).mean(-1)
            amj = self.act_mean[bj, j]
        parts = [torch.tanh(e[bb, ii]), self.W[bb, ii] / (cfg.value_scale * cfg.w_max), amj, corr]
        if not (self.clonal or self.tgame):                                # + the latent head's constant factor
            parts.append(torch.ones_like(corr))
        f = torch.stack(parts, -1)
        if self.clonal:                                                    # + target full, own e of the slot
            f = torch.cat([f] + self._clonal_cand(bb, ii, j, self._obs_cache["indeg"]), -1)
        if self.tgame:                                                     # + target stock, own share
            f = torch.cat([f] + self._tr_cand(bb, ii, j), -1)
        if cfg.timing:
            self.tm["cand_obs"] += time.perf_counter() - t0
            n, K, ks = len(bb), self.K, az.shape[-1]
            self.op_count["corr"] += 2 * n * K * ks
            self.op_count["cand_obs"] += n * K * 4
            if self.tgame:                                                 # target stock gather / scale, own share gather
                self.op_count["cand_obs"] += n * K * 4
        return f

    def _cand_extra(self, bb, ii, j):
        e, ed = self._earn_obs
        out = [torch.tanh(e[bb, ii])[..., None], torch.tanh(ed[bb, ii])[..., None], self.alive[bb[:, None], j].float()[..., None]]
        if self.clonal:
            out += self._clonal_cand(bb, ii, j, self._obs_cache["indeg"])
        if self.tgame:
            out += self._tr_cand(bb, ii, j)
        return out

    def step(self, op, target, value):
        ne = self.n_extra
        if ne and value.dim() == 3 and value.shape[-1] == 1 + self.K + ne:   # extras after the latent edit
            ext, value = value[..., -ne:], value[..., :-ne]
            if self.osc:
                self._tune_ops(op, ext[..., :3])
            if self.spike:                                                 # TUNE: steps, burst, refractory (own parameters)
                self._spk.tune(op, ext[..., :5], (op == OP_TUNE) & self._tune_mask())
            if self.cons_lens:
                self._cons_choice = ext[..., -1].round().long().clamp(0, len(self.cons_lens) - 1)
        elif self.cons_lens:
            self._cons_choice = None
        if self.spike and getattr(self._spk, "sdW", None) is not None:
            self._spk.pre_step(self, op)
        if self.twins:
            self._rows_op(self._twin_ops, op, value)
        if self.clonal:                                                    # frozen weights: any other op is a NOOP
            ok = (op == OP_NOOP) | (op == OP_DIE) | (op == OP_DIVIDE) | (op == OP_CONTEST)
            op = torch.where(ok, op, torch.full_like(op, OP_NOOP))
            self._clonal_ops(op, target, value)
        if self.tgame:                                                     # only NOOP, EDIT, SET_W, CUT, SET_B, DIVIDE
            ok = (op == OP_NOOP) | (op == OP_EDIT) | (op == OP_SET_W) | (op == OP_CUT) | (op == OP_SET_B) | (op == OP_DIVIDE)
            op = torch.where(ok, op, torch.full_like(op, OP_NOOP))
            self._rows_op(self._tr_ops, op, value)
        if self.lgame:                                                     # ledger ops; nothing else changes the net
            self._rows_op(self._led_ops, op, target, value)
            op = torch.full_like(op, OP_NOOP)
        if self.games2:
            self._game_ops(op, target, value)
        if self.junc and getattr(self, "jopen", None) is not None:
            te0 = time.perf_counter()
            self._junc_ops(op, target)
            if self.cfg.timing:
                self.tm["ext"] += time.perf_counter() - te0
        obs, rG, rown, done, info = super().step(op, target, value)
        n = max(self.ep_n, 1)
        ret = torch.stack(self.done_rets).mean(0) if self.done_rets else self.ep_ret * self.cfg.body_steps / max(self.body_ctr, 1)
        info = {"G": self.ep_sum / n, "score": self.ep_sum / n, "found": self.found,
                "cost": self.cost.sum(-1), "ret": ret, "u_rms": self.u_rms, "seg_G": self.G}
        if self.csc:                                                       # per task, over the finished episodes of this chunk
            w = self.csc_done if self.csc_done.n.sum() > 0 else self.csc_cur   # (or the running one)
            info.update(w.result(self.cfg.body_steps))
            info["csc_switches"] = self.cue.switches
        return obs, rG, rown, done, info
