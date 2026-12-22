"""Phase 2 environment: many hyper-neurons, sparse local wiring, cheap credit.

B environments with N agents each. What changes from phase 1 (evo_devo_net/env.py), all for cost
roughly linear in N:

* **Candidates.** Agent i may connect only to its K = k_near + k_far candidates: its k_near nearest
  agents (itself included, so self-loops are possible) plus k_far random agents (long-range
  options). Candidates are re-drawn with the layout every episode. Weights live on candidate
  slots: W[b, i, k] is the axon i -> nbr[b, i, k], E[b, i, k] says whether it exists.
  Each agent sends at most max_out and receives at most max_in axons (16 by default).
* **Network.** Sparse synchronous updates x_j <- tanh(sum_i W_ij x_i + b_j) along candidate slots
  (gather / index_add), one network step per world step.
* **Body.** A ring of n_sensors level sensors, fixed to the body, each tanh(1 + log c / 3) at
  angle 2*pi*k/n_sensors from the heading (k = 0 is the front). 9 motor agents vote for a move
  relative to the heading (forward, forward-left, left, ..., forward-right, stay). No adapting
  (phasic) sensors: the left-right difference across the ring carries the gradient.
* **Credit without ablations.** One forward run gives G (food eaten; minus wiring cost). The
  per-agent credit C_i comes from
    - "taylor": the first-order ablation effect dG/dgate_i, where every agent's output is
      multiplied by a gate of 1 (one backward pass for all agents; also yields dG/dw for every
      candidate axon and dG/db, used as observations);
    - "market": food is paid to the motors (each motor in proportion to how much its vote moved the
      animal up the food gradient, weighted by how many later steps profit from it), and every
      neuron passes a share market_pass of its income to its suppliers, split by their signed input
      share, one network step back in time. The sum of all credit equals the sum paid to the motors;
    - "exact": G - G(without i) from N+1 runs (a reference for small N only).
  Agents are rewarded with alpha * G + (1 - alpha) * (C_i - fees and wiring costs paid + fees received), as potential-based
  rewards over the growth steps.
  Axons cost their owner the price posted by the axon's target (fee_mode "price", op "price",
  0..price_max), paid to that target: the money stays in the system and receivers set what being
  connected to costs. (fee_mode "transfer" / "sink": one global axon_fee instead.)
* **No lifetime learning.**
"""
from __future__ import annotations

import math
import time

import torch

from .config import ScaleEnvConfig
from .world import MultiPatchWorld

OP_SET_W, OP_SET_B, OP_PRUNE, OP_NOOP, OP_CUT, OP_PRICE, OP_PLAST, OP_EDIT = 0, 1, 2, 3, 4, 5, 6, 7
N_OPS = 8
OP_TWIN, OP_APOPTOSE = 8, 9                                        # game "twins" only (cheetah.py)
N_OPS_TWINS = 10
OP_CAPTURE = 10                                                    # consolidate > 0 only (cheetah.py): synaptic capture
N_OPS_CONS = 11
OP_SET_ROLE, OP_DIVIDE, OP_POLICE = 11, 12, 13                     # games "castes" / "colonies" only (cheetah.py)
N_OPS_GAMES = 14
OP_JUNCTION, OP_TUNE = 14, 15                                      # game "junctions" / neuron "osc" only (cheetah.py)
N_OPS_EXT = 16
OP_CONTEST = 16                                                    # game "clonal" only (cheetah.py); DIE uses OP_APOPTOSE (9)
OP_DIE = OP_APOPTOSE
N_OPS_CLONAL = 17
OP_TRIAL, OP_TRIAL_G, OP_KEEP_P, OP_KEEP_M, OP_REVERT, OP_EXTEND = 17, 18, 19, 20, 21, 22   # game "ledger" only (ledger.py)
N_OPS_LEDGER = 23
ROLE_IN, ROLE_HID, ROLE_OUT = 0, 1, 2
# moves relative to the heading: forward, forward-left, left, back-left, back, back-right, right, forward-right, stay
EGO_DIRS = [(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1), (0, 0)]
N_MOVES = len(EGO_DIRS)
GLOB_DIM = 5


class ScaleEnv:
    def __init__(self, cfg: ScaleEnvConfig, n_envs: int, device: torch.device, seed: int = 0):
        S = cfg.n_sensors
        assert cfg.n_agents >= S + N_MOVES, "not enough agents for the sensors and motors"
        if cfg.consolidate > 0:
            raise ValueError("consolidate: cheetah world only")
        self.cfg, self.B, self.N, self.device = cfg, n_envs, cfg.n_agents, device
        self.S, self.M, self.K, self.T = S, N_MOVES, cfg.k_near + cfg.k_far, cfg.growth_steps
        assert cfg.k_near <= self.N
        self.out_slice = slice(S, S + N_MOVES)
        self.gen = torch.Generator(device=device)
        self.gen.manual_seed(seed)

        role = torch.full((self.N,), ROLE_HID, dtype=torch.long, device=device)
        role[:S] = ROLE_IN
        role[self.out_slice] = ROLE_OUT
        self.role = role
        self.role_oh = torch.nn.functional.one_hot(role, 3).float()
        self.is_input = role == ROLE_IN
        self._is_input_flat = self.is_input.repeat(n_envs)                 # (B*N,)
        self.price_cap = cfg.price_max
        # what each sensor / motor means for the body (hidden agents: zeros)
        self.world = None
        if cfg.world == "multi":
            assert not (cfg.avoid or cfg.poison), "multi is its own world"
            assert not cfg.turn, "multi world: fixed heading (turn=False)"
            self.world = MultiPatchWorld(cfg, device)
            assert S == self.world.n_sensors, f"multi world: n_sensors must be {self.world.n_sensors}"
            Rr, Fo = cfg.odor_ring, cfg.n_odors
            ang = torch.zeros(S, device=device)
            ang[: Rr * Fo] = self.world.ring_ang.repeat_interleave(Fo)
            self.sensor_ang = ang
        elif cfg.world != "patch":
            raise ValueError(cfg.world)
        elif cfg.avoid:
            assert not cfg.poison, "avoid and poison are separate worlds"
            ring = 2 * math.pi * torch.arange(S - 1, device=device) / (S - 1)
            self.sensor_ang = torch.cat([ring, torch.zeros(1, device=device)])
        elif cfg.poison:
            assert S % 2 == 1, "poison: n_sensors = 2 * ring + 1"
            R = (S - 1) // 2
            ring = 2 * math.pi * torch.arange(R, device=device) / R
            self.sensor_ang = torch.cat([ring, ring, torch.zeros(1, device=device)])
        else:
            self.sensor_ang = 2 * math.pi * torch.arange(S, device=device) / S
        d = torch.tensor(EGO_DIRS, dtype=torch.float32, device=device)
        self.dirs = d / d.norm(dim=-1, keepdim=True).clamp(min=1)          # (9,2) unit steps, stay = 0
        port = torch.zeros(self.N, 3, device=device)
        port[:S, 0], port[:S, 1] = self.sensor_ang.cos(), self.sensor_ang.sin()
        port[S : S + 8, :2] = self.dirs[:8]
        port[S + 8, 2] = 1.0
        if cfg.poison:                                                     # ring A +0.5, ring B -0.5, cue: (0, 0, 1)
            R = (S - 1) // 2
            port[:R, 2], port[R : 2 * R, 2] = 0.5, -0.5
            port[S - 1] = torch.tensor([0.0, 0.0, 1.0], device=device)
        if cfg.avoid:                                                      # cue: (0, 0, 1)
            port[S - 1] = torch.tensor([0.0, 0.0, 1.0], device=device)
        if self.world is not None:                                         # ring: direction + odor channel code;
            Rr, Fo, Cd = cfg.odor_ring, cfg.n_odors, cfg.cue_dims          # levels: channel code only; cue: -1
            code = (torch.arange(Fo, device=device) + 1.0) / Fo
            port[: Rr * Fo, 2] = code.repeat(Rr)
            port[Rr * Fo : Rr * Fo + Fo] = 0.0
            port[Rr * Fo : Rr * Fo + Fo, 2] = code
            port[S - Cd : S] = torch.tensor([0.0, 0.0, -1.0], device=device)
        self.port = port

        M, gf = cfg.n_markers, int(cfg.grad_features)
        pf = 2 if cfg.path_features else 0
        self.own_dim = 3 + 3 + 2 + 4 + M + 2 + 2 + 2 + 1 + gf + pf
        self.cand_dim = 2 + 1 + 3 + 3 + 2 + 2 + 1 + 2 + 2 + 1 + 1 + 1 + M + gf + pf
        self.alpha = torch.full((n_envs,), cfg.alpha, device=device)      # per-env alpha (the trainer may set it)
        self.glob_dim = GLOB_DIM
        self.reset_timing()

    def reset_timing(self):
        """Cost breakdown (cfg.timing): wall seconds and analytic op counts per part, since the last call."""
        from collections import defaultdict
        self.tm, self.op_count = defaultdict(float), defaultdict(float)

    # ------------------------------------------------------------------ layout
    def _gen(self, layout_seed, offset=0):
        if layout_seed is None:
            return self.gen
        g = torch.Generator(device=self.device)
        g.manual_seed(layout_seed + offset)
        return g

    def reset(self, layout_seed: int | None = None) -> dict:
        cfg, B, N, dev = self.cfg, self.B, self.N, self.device
        if cfg.persist_episodes > 0 and layout_seed is None and getattr(self, "age", None) is not None \
                and self.age + 1 < cfg.persist_episodes:
            # the net lives on: keep layout, wiring, weights, cuts and prices; new reward trials
            self.age += 1
            self.t = 0
            self.reward_set = self._draw_trials(cfg.reward_trials, cfg.common_trials)
            self._evaluate()
            return self.observe()
        self.age = 0
        g = self._gen(layout_seed)
        pos = torch.rand(B, N, 2, generator=g, device=dev)
        out = self.role == ROLE_OUT
        if cfg.placement == "strips":
            w = cfg.strip_width
            pos[:, self.is_input, 0] *= w                                  # sensors: left strip
            pos[:, out, 0] = 1 - w + pos[:, out, 0] * w                    # motors: right strip
        elif cfg.placement == "center":
            body = self.is_input | out
            n = int(body.sum())
            r = cfg.body_radius * torch.rand(B, n, generator=g, device=dev).sqrt()
            phi = 2 * math.pi * torch.rand(B, n, generator=g, device=dev)
            pos[:, body] = 0.5 + torch.stack([r * phi.cos(), r * phi.sin()], -1)
        elif cfg.placement != "random":
            raise ValueError(cfg.placement)
        self.pos = pos
        self.markers = torch.randn(B, N, cfg.n_markers, generator=g, device=dev)
        # candidates: k_near nearest (self first) + k_far random
        if N <= 8192:
            near = torch.cdist(pos, pos).topk(cfg.k_near, dim=-1, largest=False).indices
        else:                                                              # large N: rows in blocks (no dense N x N matrix)
            near = torch.cat([torch.cdist(pos[:, i:i + 2048], pos).topk(cfg.k_near, dim=-1, largest=False).indices
                              for i in range(0, N, 2048)], 1)
        far = torch.randint(0, N, (B, N, cfg.k_far), generator=g, device=dev)
        nbr = torch.cat([near, far], -1)
        if cfg.no_direct:                                                  # sensors may not reach motors directly:
            is_mot = (nbr >= self.S) & (nbr < self.S + self.M)            # every path runs through hidden agents
            is_mot[:, self.S :] = False
            hid = torch.randint(self.S + self.M, N, nbr.shape, generator=g, device=dev)
            nbr = torch.where(is_mot, hid, nbr)
        self.set_candidates(nbr)
        self.W = torch.zeros(B, N, self.K, device=dev)
        self.E = torch.zeros(B, N, self.K, dtype=torch.bool, device=dev)
        if cfg.init_out > 0:                                               # start overgrown: agents sculpt it
            score = torch.rand(B, N, self.K, generator=g, device=dev) * self.target_ok
            pick = score.topk(cfg.init_out, dim=-1).indices
            E = torch.zeros_like(self.E).scatter_(-1, pick, True) & self.target_ok
            # keep each target within max_in: drop the surplus at random
            Ef = E.reshape(-1)
            rk = torch.rand(Ef.shape[0], generator=g, device=dev)
            order = torch.argsort(rk + 2.0 * self.dst.float())             # by target, random within a target
            d, e = self.dst[order], Ef[order].float()
            rank = torch.cumsum(e, 0)
            first = torch.full((B * N,), float(rank.numel()), device=dev).scatter_reduce(0, d, rank - e, "amin")
            Ef = torch.zeros_like(Ef)
            Ef[order] = (e > 0) & ((rank - first[d]) <= cfg.max_in)
            self.E = Ef.reshape(E.shape)
            self.W = cfg.init_w * torch.randn(B, N, self.K, generator=g, device=dev) * self.E
        self.E_ver = getattr(self, "E_ver", 0) + 1                         # wiring version (caches keyed on it)
        self.bias = torch.zeros(B, N, device=dev)
        self.blocked = torch.zeros(B, N, self.K, dtype=torch.bool, device=dev)  # cut by the target
        self.price = torch.zeros(B, N, device=dev)                         # posted price, as a fraction of the cap (starts free)
        self.eta = torch.full((B, N), cfg.eta_init, device=dev)            # own plasticity (set by OP_PLAST)
        self.t = 0
        self.trial_gen = self._gen(layout_seed, 1)
        # reward trials: fixed for the episode (and shared by all envs), so a reward (a change of G or
        # credit between growth steps) reflects the change of the network, not new random trials
        self.reward_set = self._draw_trials(cfg.reward_trials, cfg.common_trials)
        self._evaluate()
        return self.observe()

    def set_candidates(self, nbr: torch.Tensor):
        """nbr (B,N,K): candidate targets of every agent (clears no axons; reset() calls it)."""
        B, N, dev = self.B, self.N, self.device
        self.nbr = nbr                                                     # (B,N,K)
        offs = (torch.arange(B, device=dev) * N)[:, None, None]
        self.dst = (nbr + offs).reshape(-1)                                # global target per slot
        self.src = (torch.arange(N, device=dev)[None, :, None] + offs).expand(B, N, self.K).reshape(-1)
        bidx = torch.arange(B, device=dev)[:, None, None]
        self.cdxy = self.pos[bidx, nbr] - self.pos[:, :, None, :]          # (B,N,K,2)
        self.cdist = self.cdxy.norm(dim=-1)
        self.is_self = nbr == torch.arange(N, device=dev)[None, :, None]
        self.target_ok = ~self.is_input[nbr]                               # sensors are clamped
        # for receiver i and its candidate k (sender j = nbr[i,k]): j's slot that points to i (-1: i is not a candidate
        # of j; i listed twice: the last such slot). Each sender's candidates sorted, then a binary search in sender j's
        # row per (i, k): O(B N K log K) time, O(B N K) int32 memory (no (B, N, N) table).
        K = self.K
        sv, sk = torch.sort(nbr.to(torch.int32), dim=-1, stable=True)      # ties keep slot order: the last is the largest k
        svf, skf = sv.reshape(-1), sk.reshape(-1)
        base = ((torch.arange(B, dtype=torch.int32, device=dev)[:, None, None] * N + nbr.to(torch.int32)) * K).reshape(-1)
        tgt = torch.arange(N, dtype=torch.int32, device=dev)[None, :, None].expand(B, N, K).reshape(-1)
        lo, hi = torch.zeros_like(base), torch.full_like(base, K)
        for _ in range(math.ceil(math.log2(K + 1))):                       # upper bound of i in sender j's sorted row
            mid = (lo + hi) >> 1
            right = (svf.index_select(0, base + mid.clamp(max=K - 1)) <= tgt) & (mid < hi)
            lo, hi = torch.where(right, mid + 1, lo), torch.where(right, hi, mid)
        p = base + (lo - 1).clamp(min=0)
        hit = (lo > 0) & (svf.index_select(0, p) == tgt)
        self.in_slot = torch.where(hit, skf.index_select(0, p).to(torch.int32), -1).view(B, N, K)   # (B,N,K) int32
        del sv, sk, svf, skf, base, tgt, lo, hi, mid, right, p, hit
        self.in_valid = self.in_slot >= 0
        self.in_flat = ((bidx * N + nbr) * self.K + self.in_slot.clamp(min=0)).reshape(-1)  # index into E

    # -------------------------------------------------------------- the animal
    def _draw_trials(self, P, common=False):
        B, dev, g = self.B, self.device, self.trial_gen
        nb = 1 if common else B
        r = torch.rand(3, P, nb, 2, generator=g, device=dev)
        h = 2 * math.pi * torch.rand(P, nb, generator=g, device=dev)
        if self.world is not None:                                         # packed multi-world state
            h = h if self.cfg.turn else torch.zeros_like(h)
            return r[0].expand(P, B, 2), self.world.draw(P, nb, g).expand(P, B, self.world.D), h.expand(P, B)
        if self.cfg.avoid:                                                 # food = (patch, cue): +1 food, -1 poison
            cue = torch.where(torch.rand(P, nb, 1, generator=g, device=dev) < 0.5, -1.0, 1.0)
            return r[0].expand(P, B, 2), torch.cat([r[1], cue], -1).expand(P, B, 3), h.expand(P, B)
        if self.cfg.poison:                                                # food = (A, B, cue)
            cue = torch.where(torch.rand(P, nb, 1, generator=g, device=dev) < 0.5, -1.0, 1.0)
            food = torch.cat([r[1], r[2], cue], -1)
            return r[0].expand(P, B, 2), food.expand(P, B, 5), h.expand(P, B)
        return r[0].expand(P, B, 2), r[1].expand(P, B, 2), h.expand(P, B)  # start, food, heading

    def _use_trials(self, trials):
        self.start, self.food, self.heading = trials                       # (P,B,2), (P,B,2), (P,B)

    def _resample_trials(self):
        """Fresh observation trials (also used by tests and tools that call simulate directly)."""
        self._use_trials(self._draw_trials(self.cfg.forage_trials))

    def _log_conc(self, p, food):
        return -(p - food).pow(2).sum(-1) / (2 * self.cfg.food_sigma ** 2)

    def _good_bad(self, food):
        """poison mode: (food patch, poison patch) positions from (A, B, cue)."""
        a_food = food[..., 4:5] > 0
        return torch.where(a_food, food[..., 0:2], food[..., 2:4]), torch.where(a_food, food[..., 2:4], food[..., 0:2])

    def _value(self, a, food):
        """What being at a is worth: food concentration (minus poison concentration in poison mode)."""
        if self.world is not None:
            return self.world.value(a, food)
        if self.cfg.avoid:
            return food[..., 2] * self._log_conc(a, food[..., :2]).exp()
        if not self.cfg.poison:
            return self._log_conc(a, food).exp()
        good, bad = self._good_bad(food)
        return self._log_conc(a, good).exp() - self._log_conc(a, bad).exp()

    def _value_grad(self, a, food):
        sig2 = self.cfg.food_sigma ** 2
        if self.world is not None:
            return self.world.value_grad(a, food)
        if self.cfg.avoid:
            return (food[..., 2] * self._log_conc(a, food[..., :2]).exp())[..., None] * (food[..., :2] - a) / sig2
        if not self.cfg.poison:
            return self._log_conc(a, food).exp()[..., None] * (food - a) / sig2
        good, bad = self._good_bad(food)
        return (self._log_conc(a, good).exp()[..., None] * (good - a)
                - self._log_conc(a, bad).exp()[..., None] * (bad - a)) / sig2

    def sense(self, a, th, food):
        """Level readings of the sensor ring. a (...,P,B,2), th (...,P,B) -> (...,P,B,S)."""
        if self.world is not None:
            return self.world.sense(a, food)
        ang = th[..., None] + self.sensor_ang
        p = a[..., None, :] + self.cfg.sensor_radius * torch.stack([ang.cos(), ang.sin()], -1)
        if self.cfg.avoid:
            x = self._ring(torch.tanh(1 + self._log_conc(p[..., :-1, :], food[..., None, :2]) / 3))
            return torch.cat([x, food[..., 2:3].expand(*x.shape[:-1], 1)], -1)
        if not self.cfg.poison:
            return self._ring(torch.tanh(1 + self._log_conc(p, food[..., None, :]) / 3))
        R = (self.S - 1) // 2
        xa = self._ring(torch.tanh(1 + self._log_conc(p[..., :R, :], food[..., None, 0:2]) / 3))
        xb = self._ring(torch.tanh(1 + self._log_conc(p[..., R : 2 * R, :], food[..., None, 2:4]) / 3))
        cue = food[..., 4:5].expand(*xa.shape[:-1], 1)
        return torch.cat([xa, xb, cue], -1)

    def _found(self, a, food):
        """Share of trials that end on the food (avoid: on food trials; poison trials count 0)."""
        cfg = self.cfg
        if self.world is not None:
            return self.world.found(a, food).mean(-2)
        if cfg.avoid:
            return (((a - food[..., :2]).norm(dim=-1) < cfg.found_radius) & (food[..., 2] > 0)).float().mean(-2)
        target = self._good_bad(food)[0] if cfg.poison else food
        return ((a - target).norm(dim=-1) < cfg.found_radius).float().mean(-2)

    def _ring(self, x):
        if self.cfg.sensor_contrast:
            x = self.cfg.contrast_gain * (x - x.mean(-1, keepdim=True))
        return x

    def simulate(self, W, bias, gate=None, record=False, cut_body=False):
        """Run the trials. W (B,N,K) (zeros where no axon), bias (B,N), gate (*lead,B,N) or None.
        cut_body: the body state (position, heading) is detached each step, so gradients credit each
        step's food gain to that step's votes only (the network's own recurrence is kept).

        Returns {"score": (*lead,B), "found": (*lead,B)} and, with record, per-step tensors."""
        cfg, B, N, S = self.cfg, self.B, self.N, self.S
        P, Ksteps = self.food.shape[0], cfg.forage_steps
        lead = () if gate is None else gate.shape[:-2]
        gate_p = None if gate is None else gate.unsqueeze(-3)              # (*lead,1,B,N)
        wf, bf = W.reshape(-1), bias.reshape(-1)
        food, a, th = self.food, self.start, self.heading
        a0 = a
        c0 = self._value(a, food) if self.world is None else 0.0           # multi: gain over standing still, per step
        x = torch.zeros(*lead, P, B, N, device=self.device)
        eaten = 0.0
        rec = {k: [] for k in ("xh", "pre", "x", "probs", "a", "th", "food")} if record else None
        for t in range(Ksteps):
            if cut_body:
                a, th = a.detach(), th.detach()
            s = self.sense(a, th, food)                                    # (...,P,B,S)
            s = s.expand(*lead, P, B, S) if s.dim() < x.dim() else s
            if gate_p is not None:
                s = s * gate_p[..., :S]
            for _ in range(cfg.ticks):                                     # network ticks per world step: with
                xh = torch.cat([s, x[..., S:]], -1)                        # k ticks a k-hop path acts this step
                xf = xh.reshape(*lead, P, B * N)
                msg = xf[..., self.src] * wf
                pre = torch.zeros_like(xf).index_add(-1, self.dst, msg) + bf
                x_new = torch.tanh(pre).reshape(*lead, P, B, N)
                if gate_p is not None:
                    x_new = x_new * gate_p
                x = torch.cat([s, x_new[..., S:]], -1)
            if cfg.motor_readout == "linear":
                drive = pre.reshape(*lead, P, B, N)[..., self.out_slice]
                if gate_p is not None:
                    drive = drive * gate_p[..., self.out_slice]
                drive = drive.clamp(-cfg.vote_clip, cfg.vote_clip)
            else:
                drive = x[..., self.out_slice]
            probs = torch.softmax(cfg.beta * drive, -1)                     # (...,P,B,9)
            v = cfg.step_size * probs @ self.dirs                          # ego frame
            cos, sin = th.cos(), th.sin()
            v = torch.stack([cos * v[..., 0] - sin * v[..., 1], sin * v[..., 0] + cos * v[..., 1]], -1)
            if record:
                rec["xh"].append(xh), rec["pre"].append(pre.reshape(*lead, P, B, N)), rec["x"].append(x)
                rec["probs"].append(probs), rec["a"].append(a), rec["th"].append(th), rec["food"].append(food)
            moving = v.pow(2).sum(-1) > 1e-8                               # heading follows the movement
            vx = torch.where(moving, v[..., 0], torch.ones_like(v[..., 0]))
            vy = torch.where(moving, v[..., 1], torch.zeros_like(v[..., 1]))
            if cfg.turn:
                th = torch.where(moving, torch.atan2(vy, vx), th)
            a = (a + v).clamp(0, 1)
            if self.world is not None:
                food = self.world.move(food)                               # the patches drift
                eaten = eaten + self._value(a, food) - self._value(a0, food)
            else:
                eaten = eaten + self._value(a, food)
        out = {"score": (eaten / Ksteps - c0).mean(-2),
               "found": self._found(a, food)}
        if record:
            out["rec"] = {k: torch.stack(v) for k, v in rec.items()}       # (Ksteps,P,B,...)
            out["a_end"] = a
        return out

    # ------------------------------------------------------------------ credit
    def market_credit(self, rec, W, bias):
        """Budget-balanced payments: motors are paid for the food their votes gain, every neuron
        passes market_pass of its income back to its suppliers (by |input| share, or signed) one step
        earlier. Returns (B,N) credit; its sum over agents equals the sum paid to the motors."""
        cfg, B, N, S = self.cfg, self.B, self.N, self.S
        Ksteps, P = rec["xh"].shape[:2]
        sig2 = cfg.food_sigma ** 2
        wf, bf = W.reshape(-1), bias.reshape(-1)
        nz = (W != 0).reshape(-1)
        src, dst, wf = self.src[nz], self.dst[nz], wf[nz]
        carry = torch.zeros(P, B * N, device=self.device)
        kept = torch.zeros(P, B * N, device=self.device)
        for t in reversed(range(Ksteps)):
            a, th, probs = rec["a"][t], rec["th"][t], rec["probs"][t]
            food_t = rec["food"][t] if "food" in rec else self.food        # the world as it was at step t
            grad = self._value_grad(a, food_t)                             # (P,B,2) food (- poison) gradient
            cos, sin = th.cos()[..., None], th.sin()[..., None]
            dx, dy = self.dirs[:, 0], self.dirs[:, 1]
            dw = torch.stack([cos * dx - sin * dy, sin * dx + cos * dy], -1)   # (P,B,9,2) world dirs
            pay = cfg.step_size * (Ksteps - t) / Ksteps * probs * (dw * grad[..., None, :]).sum(-1)
            R = carry.reshape(P, B, N).clone()
            R[..., self.out_slice] += pay
            R = R.reshape(P, B * N)
            z = rec["xh"][t].reshape(P, B * N)[:, src] * wf                # (P,E)
            denom = torch.zeros_like(R).index_add(-1, dst, z.abs()) + 1e-6
            if not cfg.market_fixed_keep:
                denom = denom + bf.abs()
            if cfg.market_signed:
                sgn = torch.sign(rec["pre"][t].reshape(P, B * N))
                share = z * sgn[:, dst] / denom[:, dst]
            else:
                share = z.abs() / denom[:, dst]
            passed = cfg.market_pass * R[:, dst] * share
            carry = torch.zeros_like(R).index_add(-1, src, passed)
            if cfg.market_fixed_keep:                                      # keep 1 - pass; the rest goes to suppliers or is lost
                kept = kept + R * torch.where(self._is_input_flat, 1.0, 1.0 - cfg.market_pass)
            else:
                kept = kept + R - torch.zeros_like(R).index_add(-1, dst, passed)
        kept = kept + carry                                                # what reaches t = 0 stays there
        return kept.reshape(P, B, N).mean(0)

    def exact_credit(self, W, bias, chunk: int = 64):
        """G - G(without agent i) for every agent (N+1 runs; reference only)."""
        B, N = self.B, self.N
        base = self.simulate(W, bias)["score"]
        D = torch.zeros(B, N, device=self.device)
        for s in range(0, N, chunk):
            idx = torch.arange(s, min(N, s + chunk), device=self.device)
            gate = torch.ones(len(idx), B, N, device=self.device)
            gate[torch.arange(len(idx)), :, idx] = 0
            D[:, idx] = (base[None] - self.simulate(W, bias, gate)["score"]).T
        return D

    # -------------------------------------------------------------- evaluation
    def own_cost(self):
        """(B,N) what each agent pays (+) or receives (-) for axons: length cost and axon fees."""
        cfg = self.cfg
        if cfg.wire_cost != 0:
            cost = cfg.wire_cost * ((self.W * self.E).abs() * self.cdist).sum(-1)
        else:                                                              # (the same zeros, without the dense pass)
            cost = torch.zeros(self.B, self.N, device=self.device)
        if cfg.bias_cost > 0:                                              # energy: a tonic drive costs too
            cost = cost + cfg.bias_cost * self.bias.abs() * ~self.is_input[None]
        if cfg.fee_mode == "price":
            bidx = torch.arange(self.B, device=self.device)[:, None, None]
            _, indeg = self.degrees()
            p = self.price * self.price_cap
            cost = cost + self._out_price(p) - p * indeg
        elif cfg.axon_fee:
            outdeg, indeg = self.degrees()
            cost = cost + cfg.axon_fee * outdeg
            if cfg.fee_mode == "transfer":
                cost = cost - cfg.axon_fee * indeg
            elif cfg.fee_mode != "sink":
                raise ValueError(cfg.fee_mode)
        return cost

    def _out_price(self, p):
        """(B,N): the sum of the posted prices p of each agent's targets over its existing axons."""
        bidx = torch.arange(self.B, device=self.device)[:, None, None]
        return (self.E * p[bidx, self.nbr]).sum(-1)

    def learn(self, W, bias):
        """Lifetime learning: Adam ascent on the food score, on existing axons and non-sensor biases only.
        Each step uses fresh experience trials; with learn_cut_body the gradient credits each world
        step's food gain to that step's votes only (through the closed loop it is too noisy to use).
        The learning rate decays to 0 (cosine). Returns the final weights."""
        cfg = self.cfg
        conn = (W != 0).float()
        if cfg.learn_bias == "all":
            bmask = (~self.is_input).float()[None]
        elif cfg.learn_bias == "motors":                                   # hidden biases stay as the agents set them
            bmask = (self.role == ROLE_OUT).float()[None]
        else:
            bmask = torch.zeros(1, self.N, device=self.device)
        W, bias = W.detach().clone(), bias.detach().clone()
        mW, mb = torch.zeros_like(W), torch.zeros_like(bias)
        if cfg.learn_norm == "network":
            vW = torch.zeros(W.shape[0], 1, 1, device=W.device)
            vb = vW[:, :, 0]
        else:
            vW, vb = torch.zeros_like(W), torch.zeros_like(bias)
        b1, b2, eps = 0.9, 0.999, 1e-8
        with torch.enable_grad():
            for i in range(cfg.learn_steps):
                self._use_trials(self._draw_trials(cfg.learn_trials))
                Wg, bg = W.clone().requires_grad_(True), bias.clone().requires_grad_(True)
                score = self.simulate(Wg, bg, cut_body=cfg.learn_cut_body)["score"]
                gW, gb = torch.autograd.grad(score.sum(), (Wg, bg))
                gW = gW.nan_to_num(0.0, 0.0, 0.0) * conn
                gb = gb.nan_to_num(0.0, 0.0, 0.0) * bmask
                lr = cfg.learn_lr * 0.5 * (1 + math.cos(math.pi * i / cfg.learn_steps))
                mW, mb = b1 * mW + (1 - b1) * gW, b1 * mb + (1 - b1) * gb
                if cfg.learn_norm == "network":                            # one scale per network: weak gradients
                    sq = gW.pow(2).sum((1, 2)) + gb.pow(2).sum(1)          # give small steps
                    nW = (gW != 0).sum((1, 2)) + (gb != 0).sum(1)
                    vW = b2 * vW + (1 - b2) * (sq / nW.clamp(min=1))[:, None, None]
                    vb = vW[:, :, 0]
                else:                                                      # per weight (Adam, mixed)
                    vW, vb = b2 * vW + (1 - b2) * gW * gW, b2 * vb + (1 - b2) * gb * gb
                c1, c2 = 1 - b1 ** (i + 1), 1 - b2 ** (i + 1)
                dW, db = (vW / c2).sqrt() + eps, (vb / c2).sqrt() + eps
                if cfg.learn_norm == "mixed":                              # Adam with a floor at the network's
                    nW = conn.sum((1, 2)) + bmask.sum(1)                   # RMS gradient: weights with only weak,
                    rms = ((vW / c2 * conn).sum((1, 2)) + (vb / c2 * bmask).sum(1)) / nW.clamp(min=1)
                    floor = rms.sqrt()                                     # noisy gradients barely move
                    dW, db = torch.maximum(dW, floor[:, None, None]), torch.maximum(db, floor[:, None])
                sW, sb = (mW / c1) / dW, (mb / c1) / db
                if cfg.learn_norm == "network":                            # no weight steps more than lr
                    sW, sb = sW.clamp(-1, 1), sb.clamp(-1, 1)
                W = (W + lr * sW * conn).clamp(-cfg.w_max, cfg.w_max)
                if cfg.learn_l1 > 0:                                       # proximal L1: inputs without a steady
                    W = W.sign() * (W.abs() - lr * cfg.learn_l1).clamp(min=0)  # gradient settle at 0 (axon kept)
                W = W + (W == 0).float() * conn * 1e-6                     # a learned weight never removes the axon
                bias = (bias + lr * sb * bmask).clamp(-cfg.w_max, cfg.w_max)
        return W, bias

    def _evaluate(self, final: bool = False, rewards: bool = True):
        cfg, B, N = self.cfg, self.B, self.N
        Wm = self.W * self.E
        gf = cfg.grad_features
        if final and cfg.learn_steps > 0:
            # once per episode: the grown network learns, and is scored as learned
            Wl, bl = self.learn(Wm, self.bias)
            self.W_learned, self.bias_learned = Wl, bl
            self._score_reward_trials(Wl, bl)
            if cfg.persist_episodes > 0:                                   # learning accumulates over the net's life
                self.W, self.bias = Wl * self.E, bl
            return
        # 1) observation trials, fresh every time: gradient features and activity statistics
        #    (agents never see the reward trials, so they cannot tune the network to them)
        self._resample_trials()
        with torch.enable_grad():
            Wl = Wm.detach().clone().requires_grad_(gf)
            bl = self.bias.detach().clone().requires_grad_(gf)
            ro = self.simulate(Wl, bl, record=True)
            if gf:
                gW, gb = torch.autograd.grad(ro["score"].sum(), (Wl, bl))
                self.gW, self.gb = gW.nan_to_num(0.0, 0.0, 0.0), gb.nan_to_num(0.0, 0.0, 0.0)
            else:
                self.gW = self.gb = None
        rec = {k: v.detach() for k, v in ro["rec"].items()}
        if rewards:                                                        # (else: observation features only)
            self.W_learned, self.bias_learned = Wm, self.bias
            self._score_reward_trials(Wm, self.bias)
        # activity statistics for observations
        x = rec["x"]                                                       # (Ksteps,P,B,N)
        self.act_mean = x.mean((0, 1))
        self.act_std = x.std((0, 1))
        Ks, P = x.shape[:2]
        flat = x.reshape(Ks * P, B, N)
        pick = torch.randint(0, Ks * P, (cfg.corr_samples,), generator=self.trial_gen, device=self.device)
        z = flat[pick].permute(1, 2, 0)                                    # (B,N,samples)
        self.act_z = (z - z.mean(-1, keepdim=True)) / (z.std(-1, keepdim=True) + 1e-4)
        self.last_rec = rec

    def _score_reward_trials(self, Wm, bias):
        """G and per-agent credit of the network (Wm, bias) on the episode's reward trials."""
        cfg, B, N = self.cfg, self.B, self.N
        self._use_trials(self.reward_set)
        with torch.enable_grad():
            gate = torch.ones(B, N, device=self.device, requires_grad=cfg.credit == "taylor")
            r = self.simulate(Wm, bias, gate, record=cfg.credit == "market")
            if cfg.credit == "taylor":
                credit = torch.autograd.grad(r["score"].sum(), gate)[0].nan_to_num(0.0, 0.0, 0.0)
        score = r["score"].detach()
        if cfg.credit == "market":
            credit = self.market_credit({k: v.detach() for k, v in r["rec"].items()}, Wm, bias)
        elif cfg.credit == "exact":
            credit = self.exact_credit(Wm, bias)
        elif cfg.credit != "taylor":
            raise ValueError(cfg.credit)
        self.score, self.found, self.credit = score, r["found"].detach(), credit
        self.cost = self.own_cost()
        self.G = score - self.cost.sum(-1)
        self.phi_G, self.phi_own = self.G, credit - self.cost

    # -------------------------------------------------------------- dynamics
    def degrees(self):
        """(outdeg (B,N) long, indeg (B,N) float). Cached until the wiring changes (checked against a copy of E)."""
        c = getattr(self, "_deg_cache", None)
        if c is not None and self.same_wiring(c[0]):
            return c[1], c[2]
        outdeg = self.E.sum(-1)
        indeg = torch.zeros(self.B * self.N, device=self.device).index_add(
            0, self.dst, self.E.reshape(-1).float()).reshape(self.B, self.N)
        self._deg_cache = (self.wiring_key(), outdeg, indeg)
        return outdeg, indeg

    def wiring_key(self):
        """A key for caches of the wiring: (candidates, the E tensor, its in-place version, a copy of E)."""
        return (self.dst, self.E, self.E._version, self.E.reshape(-1).clone())

    def same_wiring(self, key):
        """True if E (and the candidates) are unchanged since key was taken: the same tensor at the same in-place version,
        or equal contents."""
        dst, E, ver, Ec = key
        if dst is not self.dst:
            return False
        if E is self.E and E._version == ver:
            return True
        return Ec.shape == self.E.reshape(-1).shape and torch.equal(Ec, self.E.reshape(-1))

    def masks(self, rows=None):
        """Action masks. rows = (bb, ii): only for those agents ((n, ...) instead of (B, N, ...))."""
        cfg = self.cfg
        outdeg, indeg = self.degrees()
        if rows is None:
            bidx = torch.arange(self.B, device=self.device)[:, None, None]
            room = (outdeg < cfg.max_out)[..., None] & (indeg[bidx, self.nbr] < cfg.max_in)
            set_mask = self.target_ok & (self.E | room) & ~self.blocked
            prune_mask = self.E
            cut_mask = self.incoming() & cfg.allow_cut
            notin = (~self.is_input)[None].expand(self.B, -1)
            ones = torch.ones_like(outdeg, dtype=torch.bool)
        else:
            bb, ii = rows
            nb = self.nbr[bb, ii]
            E_r = self.E[bb, ii]
            room = (outdeg[bb, ii] < cfg.max_out)[..., None] & (indeg[bb[:, None], nb] < cfg.max_in)
            set_mask = self.target_ok[bb, ii] & (E_r | room) & ~self.blocked[bb, ii]
            prune_mask = E_r
            cut_mask = self.incoming(rows) if cfg.allow_cut else torch.zeros_like(E_r)   # (no cuts: no gather)
            notin = ~self.is_input[ii]
            ones = torch.ones_like(ii, dtype=torch.bool)
        op_mask = torch.stack([set_mask.any(-1), notin,
                               prune_mask.any(-1) & cfg.allow_prune, ones,
                               cut_mask.any(-1),
                               notin & (cfg.fee_mode == "price"),
                               notin & (cfg.plast_rate > 0) & (not cfg.plast_fixed),
                               prune_mask.any(-1) & cfg.edit_all], -1)
        return op_mask, set_mask, prune_mask, cut_mask

    def incoming(self, rows=None):
        """(B,N,K): candidate k of agent i has an axon to i (rows = (bb, ii): (n,K) for those agents only)."""
        if rows is not None:
            bb, ii = rows
            return self.E.reshape(-1)[self.in_flat.view(self.B, self.N, self.K)[bb, ii]] & self.in_valid[bb, ii]
        return self.E.reshape(-1)[self.in_flat].reshape(self.E.shape) & self.in_valid

    def step(self, op, target, value):
        """op, target (slot index): (B,N). value: (B,N) weight/bias/price, or (B,N,1+K) with the per-axon
        values of OP_EDIT in [..., 1:] (the agent nudges every own axon k by w_delta * value_k)."""
        cfg = self.cfg
        vk = None
        t_step = time.perf_counter()
        W_before, b_before = self.W, self.bias
        if value.dim() == 3:
            value, vk = value[..., 0], value[..., 1:]
        E_old, W_old = self.E, self.W
        self._cost_before, self._actors_before = self.cost, self.actor_idx
        # the decisions touch the deciders' own rows only (and, for cuts, the cut senders' slots)
        edit_on = vk is not None and cfg.edit_all
        act = (op == OP_SET_W) | (op == OP_PRUNE) | (op == OP_CUT)
        if edit_on:
            act = act | (op == OP_EDIT)
        bb, ii = act.nonzero(as_tuple=True)
        _, set_r, _, cut_r = self.masks(rows=(bb, ii))
        op_r, tk = op[bb, ii], target[bb, ii][:, None]
        E_r0 = E_old[bb, ii]
        ok_set = (op_r == OP_SET_W) & set_r.gather(-1, tk).squeeze(-1)
        ok_pr = (op_r == OP_PRUNE) & E_r0.gather(-1, tk).squeeze(-1)
        hit = torch.zeros_like(E_r0).scatter_(-1, tk, True)
        setw = hit & ok_set[..., None]
        prune = hit & ok_pr[..., None]
        W_r = W_old[bb, ii]
        if cfg.w_delta > 0:                                                # edits nudge: w += w_delta * value
            lim = cfg.value_scale * cfg.w_max
            W_r = torch.where(setw, (W_r + cfg.w_delta * value[bb, ii][..., None]).clamp(-lim, lim), W_r)
        else:
            W_r = torch.where(setw, cfg.value_scale * value[bb, ii][..., None], W_r)
        if edit_on:                                                        # OP_EDIT: every own axon, its own value
            ed = (op_r == OP_EDIT)[..., None] & E_r0
            lim = cfg.value_scale * cfg.w_max
            W_r = torch.where(ed, (W_r + cfg.w_delta * vk[bb, ii]).clamp(-lim, lim), W_r)
        E_r = (E_r0 | setw) & ~prune
        # simultaneous new axons may exceed a target's max_in: drop the new ones to that target
        _, indeg0 = self.degrees()                                         # (of E_old) + the deciders' changes
        d_r = self.dst.view(E_old.shape)[bb, ii]
        indeg = indeg0.reshape(-1).index_add(0, d_r.reshape(-1), (E_r.float() - E_r0.float()).reshape(-1))
        over = (indeg > cfg.max_in)[d_r]
        E_r = E_r & ~(over & ~E_r0)
        cut = (op_r == OP_CUT) & cut_r.gather(-1, tk).squeeze(-1)
        fc = getattr(self, "_fcsr", None)                                  # (engineering) in place on the deciders' rows,
        fast = fc is not None and self._fast_apply_ok()                    # reported to the kept forward matrix
        cut_idx = None
        if fast:
            outdeg0 = self.degrees()[0]                                    # (before the in-place writes)
            E, W = E_old, W_old
            v0 = (W._version, E._version)
            W_rf = W_r * E_r
            dW_r = W_rf - W_old[bb, ii]
            gone_r = E_r0 & ~E_r
            E[bb, ii], W[bb, ii] = E_r, W_rf
            rows_m = bb * self.N + ii
            if cut.any():                                                  # cut sender slots: their rows too
                cut_idx = self.in_flat.view(E_old.shape)[bb, ii].gather(-1, tk).squeeze(-1)[cut]
                cut_idx = cut_idx[E.view(-1)[cut_idx]]
                rows_m = torch.cat([rows_m, cut_idx // self.K])
        else:
            E, W = E_old.clone(), W_old.clone()
            E[bb, ii], W[bb, ii] = E_r, W_r
        # cuts: receiver i drops the axon from its candidate k and blocks that sender's slot
        if cut.any():
            idx = self.in_flat.view(E_old.shape)[bb, ii].gather(-1, tk).squeeze(-1)[cut]   # flat sender slots
            if fast:                                                       # in place: the axon's weight goes, its owner's
                wc = W.view(-1)[cut_idx]                                   # edit record and statistic with it
                if getattr(self, "_dW_acc", None) is not None:
                    self._dW_acc.view(-1)[cut_idx] -= wc
                if getattr(self, "z_obs", None) is not None:
                    self.z_obs.view(-1)[cut_idx] = 0.0
                W.view(-1)[cut_idx] = 0.0
            E.view(-1)[idx] = False
            bl = self.blocked.reshape(-1).clone()
            bl[idx] = True
            self.blocked = bl.reshape(self.E.shape)
        if bool((ok_set & ~E_r0.gather(-1, tk).squeeze(-1)).any() | ok_pr.any() | cut.any()):   # wiring changed
            self.E_ver = getattr(self, "E_ver", 0) + 1
        deg_new = None
        if not cut.any() or fast:                                          # degrees of the new wiring: the deciders' changes
            if not fast:
                outdeg0 = self.degrees()[0]
            outdeg = outdeg0.clone()
            outdeg[bb, ii] = E_r.sum(-1)
            indeg = indeg0.reshape(-1).index_add(0, d_r.reshape(-1), (E_r.float() - E_r0.float()).reshape(-1))
            if cut_idx is not None and cut_idx.numel():                    # (fast: cuts are counted too)
                src_c = cut_idx // self.K
                outdeg.view(-1).index_add_(0, src_c, -torch.ones_like(src_c))
                indeg = indeg.index_add(0, self.dst[cut_idx], -torch.ones(cut_idx.numel()))
            deg_new = (outdeg, indeg.view(indeg0.shape))
        if fast:
            fc.mark(W, E, rows_m.numpy(), v0)
        if not fast:
            self.E, self.W = E, W * E
        if deg_new is not None:
            self._deg_cache = (self.wiring_key(), *deg_new)
        setb = (op == OP_SET_B) & ~self.is_input[None]
        if cfg.w_delta > 0:
            lim = cfg.value_scale * cfg.w_max
            self.bias = torch.where(setb, (self.bias + cfg.w_delta * value).clamp(-lim, lim), self.bias)
        else:
            self.bias = torch.where(setb, cfg.value_scale * value, self.bias)
        setp = (op == OP_PRICE) & ~self.is_input[None]
        self.price = torch.where(setp, (value / cfg.w_max).clamp(0, 1), self.price)   # value <= 0: free
        if cfg.plast_rate > 0:                                             # the agent sets its own plasticity
            setl = (op == OP_PLAST) & ~self.is_input[None]
            self.eta = torch.where(setl, (value / cfg.w_max).clamp(-1, 1), self.eta)
        if getattr(self, "z_obs", None) is not None:                     # a removed axon's statistic goes with it
            if fast:
                if gone_r.any():
                    self.z_obs[bb, ii] = self.z_obs[bb, ii].masked_fill(gone_r, 0.0)
            else:
                gone = E_old & ~self.E
                if gone.any():
                    self.z_obs.masked_fill_(gone, 0.0)
        if getattr(self, "_dW_acc", None) is not None:                   # the agents' own edits, scored by the local game
            if fast:
                self._dW_acc[bb, ii] = self._dW_acc[bb, ii] + dW_r
            else:
                self._dW_acc = self._dW_acc + (self.W - W_before)
            self._db_acc = self._db_acc + (self.bias - b_before)
        self._post_edit(op, W_before, E_old)                               # (cheetah consolidate: tags, capture, expiry)
        if cfg.timing:                                                     # applying the decisions (dense per slot)
            self.tm["apply"] += time.perf_counter() - t_step
        self.t += 1
        done = self.t >= self.T
        oldG, oldown = self.phi_G, self.phi_own
        if done or self.t % cfg.eval_every == 0:
            self._evaluate(final=done)
        elif cfg.feature_every > 0 and self.t % cfg.feature_every == 0:
            self._evaluate(rewards=False)                                  # refresh observations, rewards unchanged
        rG, rown = self.phi_G - oldG, self.phi_own - oldown
        if cfg.actors_per_step > 0:
            # the actors' own reward: the change of G their edits caused (split), minus their cost changes
            rown = -(self.cost - self._cost_before)
            rown[torch.arange(self.B, device=self.device)[:, None], self._actors_before] += \
                (rG / cfg.actors_per_step)[:, None]
        info = {"G": self.G, "score": self.score, "found": self.found, "cost": self.cost.sum(-1)}
        t0 = time.perf_counter()
        obs = self.observe()
        if cfg.timing:
            self.tm["obs"] += time.perf_counter() - t0
        return obs, rG, rown, done, info

    def _post_edit(self, op, W_before, E_old):
        """Hook after the decisions are applied, before the segment runs (no-op here)."""
        return

    def _fast_apply_ok(self):
        """The decisions may be written in place on the deciders' rows (no hook reads the old W / E)."""
        return False

    # ----------------------------------------------------------- observation
    def cand_obs(self, bb: torch.Tensor, ii: torch.Tensor) -> torch.Tensor:
        """Per-candidate features of agents (bb[n], ii[n]) only: (n, K, cand_dim). Same features as observe()."""
        cfg, B, N, K = self.cfg, self.B, self.N, self.K
        t0 = time.perf_counter()
        c = self._obs_cache
        outdeg, indeg = c["outdeg"], c["indeg"]
        bj = bb[:, None]
        j = self.nbr[bb, ii]                                               # (n,K)
        fl = self.in_flat.view(B, N, K)[bb, ii]
        e_ji = self.E.reshape(-1)[fl] & self.in_valid[bb, ii]
        vs = cfg.value_scale * cfg.w_max
        w_ji = self.W.reshape(-1)[fl] * e_ji / vs
        gs = cfg.grad_scale
        t1 = time.perf_counter()
        az = self.act_z
        corr = (az[bb, ii][:, None, :] * az[bj, j]).mean(-1)               # (n,K)
        t2 = time.perf_counter()
        cand = [self.cdxy[bb, ii], self.cdist[bb, ii][..., None], self.role_oh[j], self.port[j],
                self.E[bb, ii].float()[..., None], (self.W[bb, ii] / vs)[..., None], e_ji.float()[..., None],
                w_ji[..., None], self.blocked[bb, ii].float()[..., None],
                (indeg[bj, j] / cfg.max_in)[..., None], (outdeg[bj, j].float() / cfg.max_out)[..., None],
                self.act_mean[bj, j][..., None], torch.tanh(gs * N / 16 * self.credit[bj, j])[..., None],
                corr[..., None], self.is_self[bb, ii].float()[..., None], self.price[bj, j][..., None],
                self.markers[bj, j]]
        if cfg.grad_features:
            cand.append(torch.tanh(gs * self.gW[bb, ii])[..., None])
        if cfg.path_features:
            cand.append(c["depth"][bj, j])
        cand = torch.cat(cand + self._cand_extra(bb, ii, j), -1)
        if cfg.timing:
            t3 = time.perf_counter()
            self.tm["corr"] += t2 - t1
            self.tm["cand_obs"] += (t1 - t0) + (t3 - t2)
            n, ks = len(bb), az.shape[-1]
            self.op_count["corr"] += 2 * n * K * ks
            self.op_count["cand_obs"] += n * K * self.cand_dim
        return cand

    def _cand_extra(self, bb, ii, j):
        return []

    def _pick_actors(self):
        k = self.cfg.actors_per_step
        if k <= 0:
            self.actor_idx = None
            return
        self.actor_idx = torch.rand(self.B, self.N, generator=self.trial_gen, device=self.device).argsort(-1)[:, :k]

    def path_depth(self, hops: int = 4) -> torch.Tensor:
        """Per agent: 1/(1+h) for h the fewest axon hops from a sensor and to a motor (0 if more than `hops`),
        a morphogen-like signal of where an agent sits between the sensors and the motors."""
        B, N = self.B, self.N
        Ef = self.E.reshape(-1)
        src, dst = self.src[Ef], self.dst[Ef]
        out = []
        for start, a, b in ((self.is_input, src, dst), (self.role == ROLE_OUT, dst, src)):
            dist = torch.full((B * N,), hops + 1, dtype=torch.long, device=self.device)
            dist.view(B, N)[:, start] = 0
            for h in range(1, hops + 1):
                nd = torch.full_like(dist, hops + 1); nd[b[dist[a] == h - 1]] = h
                dist = torch.minimum(dist, nd)
            out.append(torch.where(dist <= hops, 1.0 / (1 + dist.float()), torch.zeros_like(dist, dtype=torch.float)))
        return torch.stack(out, -1).view(B, N, 2)

    def _wake(self) -> torch.Tensor:
        """(B,N) which agents act now (event-driven decisions; local triggers, plus dopamine and chance)."""
        cfg, B, N, dev = self.cfg, self.B, self.N, self.device
        outdeg, indeg = self.degrees()
        st = getattr(self, "_ev", None)
        if st is None or self.t == 0 and self.age == 0:                    # a new net: everyone starts awake
            self._ev = {"c_mean": self.credit.clone(), "c_var": torch.full_like(self.credit, 1e-6),
                        "g_mean": self.G.clone(), "g_var": torch.full_like(self.G, 1e-6),
                        "indeg": indeg.clone(), "blocked": self.blocked.sum(-1), "outdeg": outdeg.clone()}
            return torch.ones(B, N, dtype=torch.bool, device=dev)
        r = cfg.wake_rate
        z = (self.credit - st["c_mean"]) / (st["c_var"].sqrt() + 1e-6)
        zg = (self.G - st["g_mean"]) / (st["g_var"].sqrt() + 1e-6)
        wake = z.abs() > cfg.wake_z                                        # income surprise
        wake |= indeg != st["indeg"]                                       # an incoming axon came or went
        wake |= outdeg < st["outdeg"]                                      # lost an own axon (cut by its target)
        dop = (zg.abs() > cfg.wake_z)[:, None]
        rnd = torch.rand(B, N, generator=self.trial_gen, device=dev)
        wake |= dop & (rnd < cfg.wake_dop)                                 # dopamine surprise
        wake |= torch.rand(B, N, generator=self.trial_gen, device=dev) < cfg.wake_bg
        dc, dg = self.credit - st["c_mean"], self.G - st["g_mean"]
        st["c_mean"], st["c_var"] = st["c_mean"] + r * dc, (1 - r) * (st["c_var"] + r * dc * dc)
        st["g_mean"], st["g_var"] = st["g_mean"] + r * dg, (1 - r) * (st["g_var"] + r * dg * dg)
        st["indeg"], st["outdeg"] = indeg.clone(), outdeg.clone()
        return wake

    def _deciders(self, awake):
        """Hook: the agents that decide now among the awake (cheetah: the alive)."""
        return awake

    def observe(self) -> dict:
        cfg, B, N, K = self.cfg, self.B, self.N, self.K
        rows = None
        if getattr(self, "rows_obs", False) and cfg.lazy_cand and cfg.wake_bg > 0 and cfg.actors_per_step <= 0:
            # (set by the sampled rollout, which reads the deciders only): masks for the deciders' rows only
            self._pick_actors()
            awake = self._deciders(self._wake())
            rows = awake.nonzero(as_tuple=True)
            op_mask, set_mask, prune_mask, cut_mask = self.masks(rows=rows)
            op_mask = op_mask.clone()
            op_mask[..., OP_NOOP] = True
        else:
            op_mask, set_mask, prune_mask, cut_mask = self.masks()
            self._pick_actors()
            awake = None
        if rows is not None:
            pass
        elif self.actor_idx is not None:                                   # only the actors may edit
            act = torch.zeros(B, N, dtype=torch.bool, device=self.device)
            act[torch.arange(B, device=self.device)[:, None], self.actor_idx] = True
            op_mask = op_mask & act[..., None]
            op_mask[..., OP_NOOP] = True
        elif cfg.wake_bg > 0:                                              # event-driven: the asleep only no-op
            awake = self._wake()
            op_mask = op_mask & awake[..., None]
            op_mask[..., OP_NOOP] = True
        outdeg, indeg = self.degrees()
        bidx = torch.arange(B, device=self.device)[:, None, None]
        gs = cfg.grad_scale
        Gb = self.G[:, None].expand(B, N)
        own = [self.role_oh[None].expand(B, -1, -1), self.port[None].expand(B, -1, -1), self.pos,
               (outdeg.float() / cfg.max_out)[..., None], (indeg / cfg.max_in)[..., None],
               (self.bias / (cfg.value_scale * cfg.w_max))[..., None], torch.full((B, N, 1), self.t / self.T, device=self.device),
               self.markers, self.act_mean[..., None], self.act_std[..., None],
               Gb[..., None], self.score[:, None, None].expand(B, N, 1),
               torch.tanh(gs * N / 16 * self.credit)[..., None], (self.cost * N)[..., None],
               self.price[..., None]]
        if cfg.grad_features:
            own.append(torch.tanh(gs * self.gb)[..., None])
        if cfg.path_features:
            depth = self.path_depth()                                      # (B, N, 2)
            own.append(depth)
        own = torch.cat(own, -1)
        self._obs_cache = {"outdeg": outdeg, "indeg": indeg, "depth": depth if cfg.path_features else None}
        if cfg.lazy_cand:                                                  # per-candidate features: built for deciders only
            glob = torch.stack([self.G, self.score, torch.full_like(self.G, self.t / self.T),
                                torch.full_like(self.G, 1000 * cfg.axon_fee + 1e4 * self.price_cap), self.alpha], -1)
            out = {"own": own, "glob": glob, "pooled": torch.cat([own.mean(1), own.amax(1)], -1),
                   "op_mask": op_mask, "set_mask": set_mask, "prune_mask": prune_mask, "cut_mask": cut_mask}
            if rows is not None:                                           # these four are (n, ...) for the deciders
                out["dec_rows"], out["row_keys"] = rows, ("op_mask", "set_mask", "prune_mask", "cut_mask")
            if awake is not None:
                out["awake"] = awake
                self.awake = awake
            return out
        # candidates
        j = self.nbr
        e_ji = self.incoming()                                             # j -> i exists
        w_ji = (self.W.reshape(-1)[self.in_flat].reshape(self.E.shape) * e_ji) / (cfg.value_scale * cfg.w_max)
        zj = self.act_z.reshape(B * N, -1)[(j + bidx * N).reshape(-1)].reshape(B, N, K, -1)
        corr = (self.act_z[:, :, None, :] * zj).mean(-1)
        cand = [self.cdxy, self.cdist[..., None], self.role_oh[j], self.port[j],
                self.E.float()[..., None], (self.W / (cfg.value_scale * cfg.w_max))[..., None], e_ji.float()[..., None],
                w_ji[..., None], self.blocked.float()[..., None],
                (indeg[bidx, j] / cfg.max_in)[..., None], (outdeg[bidx, j].float() / cfg.max_out)[..., None],
                self.act_mean[bidx, j][..., None], torch.tanh(gs * N / 16 * self.credit[bidx, j])[..., None],
                corr[..., None], self.is_self.float()[..., None], self.price[bidx, j][..., None],
                self.markers[bidx, j]]
        if cfg.grad_features:
            cand.append(torch.tanh(gs * self.gW)[..., None])
        if cfg.path_features:
            cand.append(depth[bidx, j])
        cand = torch.cat(cand, -1)
        glob = torch.stack([self.G, self.score, torch.full_like(self.G, self.t / self.T),
                            torch.full_like(self.G, 1000 * cfg.axon_fee + 1e4 * self.price_cap), self.alpha], -1)
        pooled = torch.cat([own.mean(1), own.amax(1)], -1)                 # (B, 2*own_dim)
        out = {"own": own, "cand": cand, "glob": glob, "pooled": pooled,
               "op_mask": op_mask, "set_mask": set_mask, "prune_mask": prune_mask, "cut_mask": cut_mask}
        if awake is not None:
            out["awake"] = awake
            self.awake = awake
        return out
