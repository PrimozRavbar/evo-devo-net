"""Economy E1 (game "e1"): neurotrophic slot economy, cheap by construction.

The hypernet: N places on a grid (B envs), the first n0 alive (17 sensors, 6 motors, the rest hidden). Every HN owns K
out-slots (target place, weight; w = 0 is a cut). The net runs on the MuJoCo HalfCheetah (one network step per control
step), as in cheetah.py.

Rules of the game (fixed: payments, fees, birth, death; every weight / slot / population write is an agent action or
bankruptcy death):
* Money is minted by the game: every live hidden HN issues T = 2f per control step, every motor 8T. Settlement is staggered:
  sender i settles every W control steps (bucket = place mod W/seg). For each own valid slot k (target j alive, same
  generation) it posts the claim c_ik = relu(w_ik zhat_ik) to j's running claim sum Csum_j (minus its previous claim) and is
  paid T_j W c_ik / (s0 + Csum_j). Unclaimed budget vanishes; there is no stock; nothing depends on j's bank or income.
* zhat_ik: the slot's synapse evidence. Every S control steps each live HN writes its own output trace lp_i and dopamine x its
  own noise trace dop lq_i into a ring of M samples (synchronous); at i's settlement z_ik = sum_m P_im Q_jm, normalized by i's
  RMS over its valid slots, and zhat_ik follows it (EMA). Per-axon work happens only at settlement and decisions.
* Fees: f per control step per live hidden HN + c_w f sum |w_out|, charged every segment (O(N)); sum |w_out| is recomputed
  exactly at each write of the row. Bankruptcy (bank < 0 at a segment end): death. A dead HN's posted claims are removed from
  its targets' sums; slots pointing at a dead (or reborn) target are nulled at their owner's next settlement or decision. A
  dead place may host a birth only after W control steps (all its senders settled, so no stale slot reaches a newborn).
* Agent ops (MAPPO, shared small policy): NOOP; EDIT (latent: w_k += w_delta w_max clip(f_k . z), f_k = [tanh zhat_k, w_k /
  w_max, share_k, 1]); REWIRE (one of C candidates (own slot, new target): 4 near places, 4 random live places; the slot gets
  the new target and weight); SET_B; DIVIDE (bank > 200f, a free near place: fee 20f, bank 50/50, twins: parent w + delta,
  child w - delta, delta = the latent edit; the child copies the parent's valid slots, no inputs).
* Reward (own): own net income (income - fees) / f per segment + 0.5 x the net income of its living children (one
  generation; no money moves). Semi-MDP: summed (discounted) between the agent's own decisions.
* Wakes: own geometric timer (mean D control steps) and own bank crossings (200f up, 20f down) only.
Costs are counted as analytic op counts per part (multiply-add = 2), against the dense forward (live HNs x K slots) and the
active-slot forward (w != 0 slots).
"""
from __future__ import annotations

import math
import time
from collections import defaultdict

import mujoco
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical, Normal

from .cheetah import CTRL_COST, FRAME_SKIP, N_ACT, N_OBS, RESET_NOISE, _model_path

OP_NOOP, OP_EDIT, OP_REWIRE, OP_SETB, OP_DIVIDE = 0, 1, 2, 3, 4
N_OPS_E1 = 5
OWN_DIM, CAND_DIM, GLOB_DIM, R_LAT = 24, 6, 4, 4
NEG = -1e9


class E1Env:
    def __init__(self, cfg, n_envs: int, device, seed: int = 0):
        if cfg.task != "cheetah":
            raise ValueError("game e1: task cheetah only")
        self.cfg, self.B, self.device = cfg, n_envs, device
        self.N = cfg.n_agents                                              # places (preallocated)
        self.n0 = cfg.init_alive if cfg.init_alive > 0 else cfg.n_agents   # alive at the start
        self.S, self.M = N_OBS, N_ACT
        self.K, self.C = cfg.e1_K, cfg.e1_C
        self.seg = cfg.seg_steps
        self.Wg = max(1, round(cfg.e1_W / self.seg))                       # settlement interval in segments
        self.p_wake = min(1.0, self.seg / cfg.e1_D)                        # timer: geometric per segment
        self.f = cfg.e1_f
        self.T = 2 * self.f
        self.G = int(math.ceil(math.sqrt(self.N)))                         # grid side
        self.gen_t = torch.Generator(device=device)
        self.gen_t.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.mj = mujoco.MjModel.from_xml_path(_model_path())
        self.data = [mujoco.MjData(self.mj) for _ in range(n_envs)]
        self.dt = self.mj.opt.timestep * FRAME_SKIP
        self.obs_scale = torch.as_tensor(self._obs_scale(), dtype=torch.float32, device=device)
        self.reset_timing()

    # ------------------------------------------------------------------ body (as cheetah.py)
    def _obs_scale(self):
        d, rng, obs = mujoco.MjData(self.mj), np.random.default_rng(12345), []
        for i in range(3000):
            if i % 500 == 0:
                mujoco.mj_resetData(self.mj, d)
            d.ctrl[:] = rng.uniform(-1, 1, N_ACT)
            mujoco.mj_step(self.mj, d, FRAME_SKIP)
            obs.append(np.concatenate([d.qpos[1:], d.qvel]))
        return np.maximum(2 * np.std(obs, 0), 0.1)

    def _new_bodies(self):
        m = self.mj
        for d in self.data:
            mujoco.mj_resetData(m, d)
            d.qpos[:] = m.qpos0 + self.rng.uniform(-RESET_NOISE, RESET_NOISE, m.nq)
            d.qvel[:] = RESET_NOISE * self.rng.standard_normal(m.nv)
            mujoco.mj_forward(m, d)
        self.body_ctr = 0
        self.ep_ret = torch.zeros(self.B, device=self.device)
        self.x.zero_()

    def _body_obs(self):
        o = np.stack([np.concatenate([d.qpos[1:], d.qvel]) for d in self.data])
        return torch.tanh(torch.as_tensor(o, dtype=torch.float32, device=self.device) / self.obs_scale)

    def _act(self, u):
        u = u.detach().cpu().numpy().astype(np.float64)
        r = np.empty(self.B)
        for b, d in enumerate(self.data):
            x0 = d.qpos[0]
            d.ctrl[:] = u[b]
            mujoco.mj_step(self.mj, d, FRAME_SKIP)
            r[b] = (d.qpos[0] - x0) / self.dt - CTRL_COST * float(np.square(u[b]).sum())
        return torch.as_tensor(r, dtype=torch.float32, device=self.device)

    def reset_timing(self):
        self.tm, self.ops = defaultdict(float), defaultdict(float)

    # ------------------------------------------------------------------ layout and state
    def _near(self, place, n):
        """n random places within radius R of each place (B*N-flat global index or -1 off-grid). (m,) -> (m, n)."""
        R, G, N = self.cfg.e1_R, self.G, self.N
        b, p = place // N, place % N
        dx = torch.randint(-R, R + 1, (place.numel(), n), generator=self.gen_t, device=self.device)
        dy = torch.randint(-R, R + 1, (place.numel(), n), generator=self.gen_t, device=self.device)
        cx, cy = (p % G)[:, None] + dx, (p // G)[:, None] + dy
        q = cx + G * cy
        ok = (cx >= 0) & (cx < G) & (cy >= 0) & (q < N)
        return torch.where(ok, b[:, None] * N + q, -1)

    def reset(self):
        cfg, B, N, K, dev = self.cfg, self.B, self.N, self.K, self.device
        BN = B * N
        self.BN = BN
        role = torch.ones(N, dtype=torch.long, device=dev)                 # 0 sensor, 1 hidden, 2 motor
        role[:self.S] = 0
        role[self.S:self.S + self.M] = 2
        self.role = role.repeat(B)
        self.is_s, self.is_m, self.is_h = self.role == 0, self.role == 2, self.role == 1
        self.alive = (torch.arange(N, device=dev) < self.n0).repeat(B)
        self.gen = torch.zeros(BN, dtype=torch.int32, device=dev)
        self.t_dead = torch.full((BN,), -10 ** 9, dtype=torch.long, device=dev)
        self.bank = torch.where(self.alive & self.is_h, cfg.e1_bank0 * self.f, 0.0)
        self.bias = torch.zeros(BN, device=dev)
        self.x = torch.zeros(BN, device=dev)
        self.lp, self.lq = torch.zeros(BN, device=dev), torch.zeros(BN, device=dev)
        self.P, self.Q = torch.zeros(BN, cfg.e1_M, device=dev), torch.zeros(BN, cfg.e1_M, device=dev)
        self.n_samp = 0
        self.w = torch.zeros(BN, K, device=dev)
        self.tgt = torch.full((BN, K), -1, dtype=torch.int64, device=dev)
        self.tgen = torch.zeros(BN, K, dtype=torch.int32, device=dev)
        self.claim = torch.zeros(BN, K, device=dev)
        self.zhat = torch.zeros(BN, K, device=dev)
        self.csum = torch.zeros(BN, device=dev)
        self.wabs, self.nact = torch.zeros(BN, device=dev), torch.zeros(BN, device=dev)
        self.parent = torch.full((BN,), -1, dtype=torch.int64, device=dev)
        self.dirty = torch.zeros(BN, dtype=torch.bool, device=dev)       # rows written since the last segment
        self.dirty_rows = []
        self.al_place = torch.zeros(0, dtype=torch.long, device=dev)     # active slots (w != 0): place, slot
        self.al_k = torch.zeros(0, dtype=torch.long, device=dev)
        self.pgen = torch.zeros(BN, dtype=torch.int32, device=dev)
        self.nchild = torch.zeros(BN, device=dev)
        self.age = torch.zeros(BN, device=dev)
        self.inc_ema, self.net_ema, self.kin_ema = (torch.zeros(BN, device=dev) for _ in range(3))
        self.act_mean = torch.zeros(BN, device=dev)
        self.v_pred = torch.zeros(B, self.S + 1, device=dev)
        self.step_i = 0                                                    # segments since reset
        self.births = self.deaths = self.n_div = self.n_rewire = 0
        self.G_seg = torch.zeros(B, device=dev)
        self.dop_seg = torch.zeros(B, device=dev)
        self.done_rets = []
        # initial wiring (initial condition, not learning): 3/4 near, 1/4 random live non-sensor targets
        src = (self.alive & ~self.is_m).nonzero().squeeze(1)
        na = cfg.e1_init_active
        nn_ = (3 * na) // 4
        near = self._near(src, nn_)
        live_ns = (self.alive & ~self.is_s)
        far = torch.zeros(src.numel(), na - nn_, dtype=torch.int64, device=dev)
        for b in range(B):                                                 # random live targets in the same env
            pool = live_ns[b * N:(b + 1) * N].nonzero().squeeze(1) + b * N
            sel = src // N == b
            far[sel] = pool[torch.randint(0, pool.numel(), (int(sel.sum()), na - nn_), generator=self.gen_t, device=dev)]
        cand = torch.cat([near, far], 1)
        ok = (cand >= 0) & (cand != src[:, None])
        ok = ok & self.alive[cand.clamp(min=0)] & ~self.is_s[cand.clamp(min=0)]
        tg = torch.where(ok, cand, -1)
        self.tgt[src, :na] = tg
        self.w[src, :na] = cfg.init_w * torch.randn(src.numel(), na, generator=self.gen_t, device=dev) * ok
        self._row_stats(src)
        self.t_next = self.step_i + 1 + self._geom(BN)                     # own timers, random phases
        self.wake_bank = torch.zeros(BN, dtype=torch.bool, device=dev)
        self.racc, self.dacc = torch.zeros(BN, device=dev), torch.ones(BN, device=dev)
        self.open = torch.zeros(BN, dtype=torch.bool, device=dev)
        self.rec = None
        self._new_bodies()
        self.s_next = self._body_obs()
        return self

    def _geom(self, n):
        u = torch.rand(n, generator=self.gen_t, device=self.device).clamp(min=1e-12)
        return torch.floor(torch.log(u) / math.log(1 - self.p_wake)).long() if self.p_wake < 1 else torch.zeros(n, dtype=torch.long, device=self.device)

    def _row_stats(self, rows):
        """Exact sum |w| and active count of rows (after a write of those rows). O(K) per row."""
        if rows.numel() == 0:
            return
        self.dirty[rows] = True
        self.dirty_rows.append(rows)
        wr = self.w[rows]
        self.wabs[rows] = wr.abs().sum(-1)
        self.nact[rows] = (wr != 0).float().sum(-1)
        self.ops["apply"] += 3 * rows.numel() * self.K

    def _valid(self, rows):
        """(n,K): slot target alive, not a sensor, the same generation as when wired."""
        t = self.tgt[rows]
        tc = t.clamp(min=0)
        return (t >= 0) & self.alive[tc] & (self.tgen[rows] == self.gen[tc]), t, tc

    def _null_stale(self, rows):
        """Slots of rows whose target died (or was reborn): nulled (game rule of death); a dead target's (same generation)
        posted claim is removed from its sum."""
        v, t, tc = self._valid(rows)
        st = (t >= 0) & ~v
        if st.any():
            r, k = st.nonzero(as_tuple=True)
            same = self.tgen[rows[r], k] == self.gen[tc[r, k]]
            self.csum.index_add_(0, tc[r, k][same], -self.claim[rows[r], k][same])
            self.w[rows[r], k] = 0.0
            self.tgt[rows[r], k] = -1
            self.claim[rows[r], k] = 0.0
            self.zhat[rows[r], k] = 0.0
            self._row_stats(torch.unique(rows[r]))
        self.ops["settle"] += 5 * rows.numel() * self.K                    # tgt >= 0, alive, generation (gathers, compares)
        return v & ~st

    # ------------------------------------------------------------------ one segment of the body
    def run_segment(self):
        cfg, B, N, K, dev = self.cfg, self.B, self.N, self.K, self.device
        clk = time.perf_counter
        t0 = clk()
        rows = self.alive.nonzero().squeeze(1)                             # live places (O(N) per segment)
        n = rows.numel()
        self.rows = rows
        brow = rows // N
        # the active-slot list (w != 0), kept across segments: entries of rows written since the last segment are dropped
        # and those rows re-listed (O(active) + O(K) per written row, not O(N K))
        D = torch.unique(torch.cat(self.dirty_rows)) if self.dirty_rows else torch.zeros(0, dtype=torch.long, device=dev)
        self.dirty_rows = []
        keep = ~self.dirty[self.al_place]
        self.dirty[D] = False
        D = D[self.alive[D]]
        dr, dk = (self.w[D] != 0).nonzero(as_tuple=True)
        self.al_place = torch.cat([self.al_place[keep], D[dr]])
        self.al_k = torch.cat([self.al_k[keep], dk])
        a_w = self.w[self.al_place, self.al_k]
        a_t = self.tgt[self.al_place, self.al_k].clamp(min=0)
        A = a_w.numel()
        self.n_active = A
        pos = torch.full((self.BN,), n, dtype=torch.long, device=dev)      # place -> live row (a dead target: n, nowhere)
        pos[rows] = torch.arange(n, device=dev)
        tpos, a_src = pos[a_t], pos[self.al_place]
        self.ops["pack"] += 8 * A + 2 * D.numel() * K + self.BN + n        # list upkeep, weights / targets, row map
        is_s, is_m = self.is_s[rows], self.is_m[rows]
        ns = torch.where(is_m, cfg.motor_noise, torch.where(is_s, 0.0, cfg.hidden_noise))
        sens = rows[is_s]
        mot = rows[is_m]
        s_slot = sens % N                                                  # sensor index = place index < S
        m_slot = mot % N - self.S
        xr = self.x[rows]
        bias_r = self.bias[rows]
        lp, lq = self.lp[rows], self.lq[rows]
        ld = cfg.trace_decay
        xsum = torch.zeros(n, device=dev)
        rs = []
        self.tm["pack"] += clk() - t0
        for _ in range(self.seg):
            t1 = clk()
            s = self.s_next
            xr = xr.clone()
            xr[is_s] = s[sens // N, s_slot]
            pre = torch.zeros(n + 1, device=dev).index_add_(0, tpos, a_w * xr[a_src])[:n]
            eps = torch.randn(n, generator=self.gen_t, device=dev)
            noise = eps * ns
            xn = torch.tanh(pre + bias_r + noise)
            xr = torch.where(is_s, xr, xn)
            t2 = clk()
            self.tm["fwd"] += t2 - t1
            u = torch.zeros(B, self.M, device=dev)
            u[mot // N, m_slot] = xr[is_m]
            r = self._act(u)
            self.s_next = self._body_obs()
            one = torch.ones(B, 1, device=dev)
            phi, phi2 = torch.cat([s, one], -1), torch.cat([self.s_next, one], -1)
            dop = r + cfg.td_gamma * (self.v_pred * phi2).sum(-1) - (self.v_pred * phi).sum(-1)
            self.v_pred = self.v_pred + cfg.lms_rate * dop[:, None] * phi / phi.pow(2).sum(-1, keepdim=True)
            t3 = clk()
            self.tm["body"] += t3 - t2
            lq = ld * lq + noise                                           # own noise trace (post side)
            lp = ld * lp + xr                                              # own output trace (pre side)
            xsum = xsum + xr
            if self.n_samp_clock % cfg.e1_S == 0:                          # synchronous ring sample
                m = self.n_samp % cfg.e1_M
                self.P[rows, m] = lp
                self.Q[rows, m] = dop[brow] * lq
                self.n_samp += 1
                self.ops["hebb"] += 4 * n
            self.n_samp_clock += 1
            rs.append(r)
            self.ep_ret = self.ep_ret + r
            self.dop_acc = self.dop_acc + dop
            self.tm["hebb"] += clk() - t3
        self.ops["fwd"] += self.seg * (2 * n * K + 3 * n)                  # dense reference: every slot of every live HN
        self.ops["fwd_active"] += self.seg * (2 * A + 3 * n)
        self.ops["hebb"] += self.seg * (6 * n + 4 * n + 2 * B * (self.S + 1) * 3)   # traces, act sum; noise RNG; dopamine
        self.x[rows] = xr
        self.lp[rows], self.lq[rows] = lp, lq
        self.act_mean[rows] = xsum / self.seg
        rr = torch.stack(rs)
        self.G_seg = rr.mean(0)
        self.body_ctr += self.seg
        if self.body_ctr >= cfg.body_steps:                                # the body's episode ends; the net lives on
            self.done_rets.append(self.ep_ret.clone())
            self._new_bodies()
            self.s_next = self._body_obs()

    # ------------------------------------------------------------------ game: settlement, fees, death, rewards, wakes
    def settle(self):
        """Staggered settlement: senders whose bucket is due. O(K) checks + O(2M + 16) per active valid slot per settling HN."""
        cfg, N, K = self.cfg, self.N, self.K
        t0 = time.perf_counter()
        rows = self.rows
        due = rows[((rows % N) % self.Wg == self.step_i % self.Wg) & ~self.is_m[rows] & self.alive[rows]]
        self.income = torch.zeros(self.BN, device=self.device)
        self.due_mask = torch.zeros(self.BN, dtype=torch.bool, device=self.device)
        self.due_mask[due] = True
        if due.numel():
            n = due.numel()
            v = self._null_stale(due)
            cl = self.claim[due]
            m0 = v & (self.w[due] == 0) & (cl != 0)                         # a slot edited to w = 0: its claim is withdrawn
            if m0.any():
                r0, k0 = m0.nonzero(as_tuple=True)
                self.csum.index_add_(0, self.tgt[due[r0], k0], -cl[r0, k0])
                self.claim[due[r0], k0] = 0.0
            r, k = (v & (self.w[due] != 0)).nonzero(as_tuple=True)        # the active valid slots only
            g = due[r]
            tc = self.tgt[g, k]
            z = (self.P[g] * self.Q[tc]).sum(-1)                           # 2M per active slot
            ss = torch.zeros(n, device=self.device).index_add_(0, r, z * z)
            cnt = torch.zeros(n, device=self.device).index_add_(0, r, torch.ones_like(z))
            zn = z / ((ss / cnt.clamp(min=1)).sqrt()[r] + 1e-12)
            zh = self.zhat[g, k] + 0.3 * (zn - self.zhat[g, k])
            self.zhat[g, k] = zh
            c = torch.relu(self.w[g, k] * zh)
            self.csum.index_add_(0, tc, c - self.claim[g, k])
            self.claim[g, k] = c
            bud = torch.where(self.is_m[tc], 8 * self.T, self.T) * (self.Wg * self.seg)
            pay = torch.zeros(n, device=self.device).index_add_(0, r, bud * c / (cfg.e1_s0 + self.csum[tc]))
            self.income[due] = pay
            self.bank[due] = self.bank[due] + pay * self.is_h[due]
            self.ops["settle"] += 4 * n * K + (2 * cfg.e1_M + 16) * r.numel() + 4 * n
        self.tm["settle"] += time.perf_counter() - t0

    def fees_death_reward(self):
        """Fees (every segment, O(N)), bankruptcy, own net income + 0.5 children's net income, bank-crossing wakes."""
        cfg, N = self.cfg, self.N
        t0 = time.perf_counter()
        rows = self.rows
        h = self.is_h[rows] & self.alive[rows]
        fee = self.seg * self.f * (1 + cfg.e1_cw * self.wabs[rows]) * h
        b0 = self.bank[rows]
        b1 = b0 - fee
        self.bank[rows] = b1
        net = (self.income[rows] - fee) / self.f                           # own net income this segment (units of f)
        kin = torch.zeros(self.BN, device=self.device)
        par = self.parent[rows]
        pc = par.clamp(min=0)
        okp = (par >= 0) & self.alive[pc] & (self.gen[pc] == self.pgen[rows])
        kin.index_add_(0, pc[okp], 0.5 * net[okp])                         # children's net income (never their reward)
        r = net + kin[rows]
        self.racc[rows] = self.racc[rows] + self.dacc[rows] * r
        self.dacc[rows] = self.dacc[rows] * self.cfg_gamma
        self.inc_ema[rows] += 0.1 * (self.income[rows] / self.seg - self.inc_ema[rows])
        self.net_ema[rows] += 0.1 * (net / self.seg - self.net_ema[rows])
        self.kin_ema[rows] += 0.1 * (kin[rows] / self.seg - self.kin_ema[rows])
        self.age[rows] += 1
        thr_hi, thr_lo = cfg.tr_div_bank * self.f, 20 * self.f
        self.wake_bank[rows] = ((b0 <= thr_hi) & (b1 > thr_hi) | (b0 >= thr_lo) & (b1 < thr_lo)) & h
        self.ops["game"] += 22 * rows.numel()
        due = self.due_mask                                                # death: bank < 0 at the own settlement (after the
        dead = rows[h & (b1 < 0) & due[rows]]                              # window's income and fees; same eager or lazy)
        if dead.numel():
            self._kill(dead)
        self.tm["game"] += time.perf_counter() - t0

    def _kill(self, dead):
        v, t, tc = self._valid(dead)
        self.csum.index_add_(0, tc[v], -self.claim[dead][v])               # its posted claims leave its targets' sums
        self.w[dead] = 0.0
        self.tgt[dead] = -1
        self.claim[dead] = 0.0
        self.zhat[dead] = 0.0
        self.wabs[dead] = 0.0
        self.nact[dead] = 0.0
        self.alive[dead] = False
        self.dirty[dead] = True
        self.dirty_rows.append(dead)
        for a in (self.bank, self.bias, self.x, self.lp, self.lq, self.csum, self.age, self.nchild):
            a[dead] = 0.0
        par = self.parent[dead]
        pc = par.clamp(min=0)
        okp = (par >= 0) & (self.gen[pc] == self.pgen[dead])
        self.nchild.index_add_(0, pc[okp], -torch.ones(int(okp.sum()), device=self.device))
        self.t_dead[dead] = self.step_i
        self.deaths += dead.numel()
        self.dead_now = dead
        self.ops["game"] += 8 * dead.numel() * self.K

    def wakers(self):
        """Own timer due or own bank crossing; live non-sensor/any role. O(N) per segment."""
        w = self.alive & ((self.t_next <= self.step_i) | self.wake_bank)
        self.ops["game"] += 4 * self.BN
        return w.nonzero().squeeze(1)

    # ------------------------------------------------------------------ observations and decisions
    def observe(self, rows):
        """Own (n, 24), candidates (n, C, 6) with their (slot, target), op mask (n, 5), candidate mask (n, C), glob (n, 4)."""
        cfg, N, K, C, dev = self.cfg, self.N, self.K, self.C, self.device
        n = rows.numel()
        v = self._null_stale(rows)
        t, tc = self.tgt[rows], self.tgt[rows].clamp(min=0)
        share = self.claim[rows] / (cfg.e1_s0 + self.csum[tc]) * v
        zr = self.zhat[rows]
        nv = v.float().sum(-1).clamp(min=1)
        role = self.role[rows]
        wref = cfg.w_max
        own = torch.stack([(role == 0).float(), (role == 1).float(), (role == 2).float(),
                           torch.tanh(self.bank[rows] / (cfg.tr_div_bank * self.f)), torch.tanh(self.inc_ema[rows] / self.f),
                           torch.tanh(self.net_ema[rows] / self.f), torch.tanh(self.kin_ema[rows] / self.f),
                           torch.tanh(self.age[rows] / 100), self.nact[rows] / K, torch.tanh(self.wabs[rows]),
                           torch.tanh(self.bias[rows]), self.act_mean[rows],
                           (torch.tanh(zr) * v).sum(-1) / nv, share.sum(-1) / nv, ((self.claim[rows] > 0) & v).float().sum(-1) / nv,
                           torch.tanh(self.nchild[rows] / 4), (self.bank[rows] > cfg.tr_div_bank * self.f).float(),
                           ((rows % N) % self.G).float() / self.G, ((rows % N) // self.G).float() / self.G,
                           torch.tanh(self.G_seg[rows // N]), torch.tanh(self.dop_mean[rows // N]),
                           torch.full((n,), self.live_frac, device=dev), torch.full((n,), (self.step_i % 20) / 20, device=dev),
                           torch.ones(n, device=dev)], -1)
        # candidates: own slot (random), new target (4 near, 4 random live)
        ks = torch.randint(0, K, (n, C), generator=self.gen_t, device=dev)
        nh = C // 2
        near = self._near(rows, nh)
        far = self.rows[torch.randint(0, self.rows.numel(), (n, C - nh), generator=self.gen_t, device=dev)]
        far = torch.where(far // N == rows[:, None] // N, far, -1)
        ct = torch.cat([near, far], 1)
        ctc = ct.clamp(min=0)
        cm = (ct >= 0) & self.alive[ctc] & ~self.is_s[ctc] & (ct != rows[:, None]) & (self.role[rows] != 2)[:, None]
        jx, jy = (ctc % N) % self.G, (ctc % N) // self.G
        dist = ((jx - ((rows % N) % self.G)[:, None]).float().pow(2) + (jy - ((rows % N) // self.G)[:, None]).float().pow(2)).sqrt()
        wk = self.w[rows[:, None], ks]
        cand = torch.stack([wk / wref * 10, torch.tanh(zr.gather(1, ks)), share.gather(1, ks), self.act_mean[ctc],
                            self.is_m[ctc].float(), torch.tanh(dist / (2 * cfg.e1_R))], -1) * cm[..., None]
        mask = torch.zeros(n, N_OPS_E1, dtype=torch.bool, device=dev)
        mask[:, OP_NOOP] = True
        mask[:, OP_EDIT] = (role != 2) & (self.nact[rows] > 0)
        mask[:, OP_REWIRE] = cm.any(-1)
        mask[:, OP_SETB] = role != 0
        mask[:, OP_DIVIDE] = (role == 1) & (self.bank[rows] > cfg.tr_div_bank * self.f)
        glob = torch.stack([torch.tanh(self.G_seg[rows // N]), torch.tanh(self.dop_mean[rows // N]),
                            torch.full((n,), self.live_frac, device=dev), torch.full((n,), 1.0, device=dev)], -1)
        self.ops["obs"] += n * (8 * K + 40 * C + 60)
        return {"own": own, "cand": cand, "cmask": cm, "mask": mask, "glob": glob, "ks": ks, "ct": ct, "share": share, "v": v}

    def _edit_vals(self, rows, z, share, v):
        """w_delta w_max clip(f_k . z) per own slot, f_k = [tanh zhat, w / w_max, share, 1]. O(r K) per row."""
        cfg = self.cfg
        f = torch.stack([torch.tanh(self.zhat[rows]), self.w[rows] / cfg.w_max, share, torch.ones_like(share)], -1)
        self.ops["apply"] += rows.numel() * self.K * (2 * R_LAT + 2)
        return cfg.w_delta * cfg.w_max * (f * z[:, None, :]).sum(-1).clamp(-1, 1) * v

    def apply(self, rows, ob, op, ci, z, uw, ub):
        cfg, N, K, dev = self.cfg, self.N, self.K, self.device
        lim = cfg.value_scale * cfg.w_max
        t0 = time.perf_counter()
        v, share = ob["v"], ob["share"]
        e = op == OP_EDIT                                                  # EDIT: every own valid slot
        if e.any():
            r = rows[e]
            self.w[r] = (self.w[r] + self._edit_vals(r, z[e], share[e], v[e])).clamp(-lim, lim) * (self.tgt[r] >= 0)
            self._row_stats(r)
        rw = op == OP_REWIRE                                               # REWIRE: the chosen (slot, target)
        if rw.any():
            r, c = rows[rw], ci[rw]
            ok = ob["cmask"][rw].gather(1, c[:, None]).squeeze(1)
            r, c, idx = r[ok], c[ok], rw.nonzero().squeeze(1)[ok]
            k = ob["ks"][idx, c]
            j = ob["ct"][idx, c]
            ot = self.tgt[r, k]
            oc = ot.clamp(min=0)
            same = (ot >= 0) & (self.tgen[r, k] == self.gen[oc])
            self.csum.index_add_(0, oc[same], -self.claim[r, k][same])     # the old posted claim leaves its target
            self.tgt[r, k], self.tgen[r, k] = j, self.gen[j]
            self.w[r, k] = 2 * cfg.init_w * torch.tanh(uw[idx])
            self.claim[r, k], self.zhat[r, k] = 0.0, 0.0
            self._row_stats(r)
            self.n_rewire += r.numel()
        sb = op == OP_SETB
        if sb.any():
            r = rows[sb]
            self.bias[r] = (self.bias[r] + cfg.w_delta * cfg.w_max * torch.tanh(ub[sb])).clamp(-lim, lim)
        dv = op == OP_DIVIDE
        if dv.any():
            self._divide(rows[dv], z[dv], share[dv], v[dv])
        self.ops["apply"] += 10 * rows.numel()
        self.tm["apply"] += time.perf_counter() - t0

    def _divide(self, p, z, share, v):
        cfg, N, K, dev = self.cfg, self.N, self.K, self.device
        rich = self.bank[p] > cfg.tr_div_bank * self.f                     # checked once at the op
        p, z, share, v = p[rich], z[rich], share[rich], v[rich]
        if p.numel() == 0:
            return
        cand = self._near(p, 8)                                            # a free near place: dormant hidden, refractory over
        cc = cand.clamp(min=0)
        free = (cand >= 0) & ~self.alive[cc] & self.is_h[cc] & (self.step_i - self.t_dead[cc] > self.Wg)
        has = free.any(-1)
        pick = free.float().argmax(-1)
        c = cand.gather(1, pick[:, None]).squeeze(1)
        p, c, z, share, v = p[has], c[has], z[has], share[has], v[has]
        if p.numel() == 0:
            return
        order = torch.randperm(c.numel(), generator=self.gen_t, device=dev)   # one birth per place: a random claim wins
        p, c, z, share, v = p[order], c[order], z[order], share[order], v[order]
        uc, inv = torch.unique(c, return_inverse=True)
        first = torch.full((uc.numel(),), c.numel(), device=dev, dtype=torch.long).scatter_reduce(
            0, inv, torch.arange(c.numel(), device=dev), "amin")
        win = first[inv] == torch.arange(c.numel(), device=dev)
        p, c, z, share, v = p[win], c[win], z[win], share[win], v[win]
        lim = cfg.value_scale * cfg.w_max
        d = self._edit_vals(p, z, share, v)
        fee = 20 * self.f
        self.bank[p] -= fee
        half = self.bank[p] / 2
        self.bank[p], self.bank[c] = half, half
        wp = self.w[p] * v
        self.w[p] = (wp + d).clamp(-lim, lim) * v
        self.w[c] = (wp - d).clamp(-lim, lim) * v
        self.tgt[c] = torch.where(v, self.tgt[p], -1)
        self.tgen[c] = self.tgen[p]
        self.zhat[c] = self.zhat[p] * v
        self.claim[c] = 0.0
        self.alive[c] = True
        self.gen[c] += 1
        self.bias[c] = self.bias[p]
        self.x[c], self.lp[c], self.lq[c], self.csum[c], self.age[c] = 0.0, 0.0, 0.0, 0.0, 0.0
        self.P[c], self.Q[c] = 0.0, 0.0
        self.inc_ema[c], self.net_ema[c], self.kin_ema[c] = self.inc_ema[p], self.net_ema[p], 0.0
        self.parent[c], self.pgen[c] = p, self.gen[p]
        self.nchild[c] = 0.0
        self.nchild[p] += 1
        self.t_next[c] = self.step_i + 1 + self._geom(c.numel())
        self.racc[c], self.dacc[c], self.open[c] = 0.0, 1.0, False
        self._row_stats(torch.cat([p, c]))
        self.births += c.numel()
        self.n_div += c.numel()
        self.ops["apply"] += 12 * c.numel() * K


class E1Policy(nn.Module):
    """S4: own 24 -> 48 -> 48; heads: op (5), latent z (4), REWIRE candidate scores (q . cand, C x 6), new weight, bias step;
    critic on [h, glob]."""

    def __init__(self, H: int = 48):
        super().__init__()
        self.trunk = nn.Sequential(nn.Linear(OWN_DIM, H), nn.ReLU(), nn.Linear(H, H), nn.ReLU())
        self.op_head = nn.Linear(H, N_OPS_E1)
        self.z_head = nn.Linear(H, R_LAT)
        self.q_head = nn.Linear(H, CAND_DIM)
        self.wb_head = nn.Linear(H, 2)
        self.critic = nn.Sequential(nn.Linear(H + GLOB_DIM, H), nn.ReLU(), nn.Linear(H, 1))
        self.z_log_std = nn.Parameter(torch.full((R_LAT,), -1.0))
        self.wb_log_std = nn.Parameter(torch.full((2,), -1.0))
        with torch.no_grad():
            self.z_head.weight.zero_(); self.z_head.bias.zero_()
            self.wb_head.weight.zero_(); self.wb_head.bias.zero_()

    def flops(self) -> float:
        lin = sum(2 * m.in_features * m.out_features for m in self.modules() if isinstance(m, nn.Linear))
        return float(lin + 2 * 8 * CAND_DIM + 60)                          # + candidate dot products, distributions

    def dists(self, ob):
        h = self.trunk(ob["own"])
        op_d = Categorical(logits=self.op_head(h).masked_fill(~ob["mask"], NEG))
        sc = (ob["cand"] * self.q_head(h)[:, None, :]).sum(-1)
        c_d = Categorical(logits=sc.masked_fill(~ob["cmask"], NEG))
        z_d = Normal(torch.tanh(self.z_head(h)), self.z_log_std.clamp(-3, 0.5).exp().expand(h.shape[0], R_LAT))
        wb_d = Normal(self.wb_head(h), self.wb_log_std.clamp(-3, 0.5).exp().expand(h.shape[0], 2))
        v = self.critic(torch.cat([h, ob["glob"]], -1)).squeeze(-1)
        return op_d, c_d, z_d, wb_d, v

    @staticmethod
    def logp_ent(op, ci, z, wb, op_d, c_d, z_d, wb_d):
        use_c = (op == OP_REWIRE).float()
        use_z = ((op == OP_EDIT) | (op == OP_DIVIDE)).float()
        use_w, use_b = (op == OP_REWIRE).float(), (op == OP_SETB).float()
        lw = wb_d.log_prob(wb)
        ew = wb_d.entropy()
        logp = op_d.log_prob(op) + use_c * c_d.log_prob(ci) + use_z * z_d.log_prob(z).sum(-1) + use_w * lw[:, 0] + use_b * lw[:, 1]
        ent = op_d.entropy() + use_c * c_d.entropy() + use_z * z_d.entropy().sum(-1) + use_w * ew[:, 0] + use_b * ew[:, 1]
        return logp, ent


class E1Trainer:
    """Event-driven rollout and PPO for game e1. Transitions are per agent between its own decisions (semi-MDP): reward
    summed (discounted per segment) since the decision, bootstrapped by the agent's value at its next decision (or 0 at
    death). Only completed transitions are trained on (a uniform sample of at most ppo_sample per iteration)."""

    def __init__(self, cfg, device):
        self.cfg, self.device = cfg, device
        torch.manual_seed(cfg.seed)
        self.env = E1Env(cfg.env, cfg.ppo.n_envs, device, seed=cfg.seed)
        self.env.cfg_gamma = cfg.ppo.gamma
        self.model = E1Policy().to(device)
        self.opt = torch.optim.Adam(self.model.parameters(), lr=cfg.ppo.lr, eps=1e-5)
        self.iteration = 0
        self.random_policy = False
        e = self.env
        e.reset()
        e.n_samp_clock = 0
        e.dop_acc = torch.zeros(e.B, device=device)
        e.dop_mean = torch.zeros(e.B, device=device)
        e.live_frac = float(e.alive.float().mean())
        e.rows = e.alive.nonzero().squeeze(1)
        e.income = torch.zeros(e.BN, device=device)
        K = e.K
        BN, C = e.BN, e.C
        self.store = {"own": torch.zeros(BN, OWN_DIM, device=device), "cand": torch.zeros(BN, C, CAND_DIM, device=device),
                      "cmask": torch.zeros(BN, C, dtype=torch.bool, device=device),
                      "mask": torch.zeros(BN, N_OPS_E1, dtype=torch.bool, device=device),
                      "glob": torch.zeros(BN, GLOB_DIM, device=device), "op": torch.zeros(BN, dtype=torch.long, device=device),
                      "ci": torch.zeros(BN, dtype=torch.long, device=device), "z": torch.zeros(BN, R_LAT, device=device),
                      "wb": torch.zeros(BN, 2, device=device), "logp": torch.zeros(BN, device=device),
                      "v": torch.zeros(BN, device=device)}

    def _complete(self, rows, v_next, done_list):
        """Close the open transitions of rows (bootstrap v_next)."""
        e = self.env
        op_ = e.open[rows]
        if not op_.any():
            return
        r = rows[op_]
        tr = {k: v[r] for k, v in self.store.items()}
        tr["ret"] = e.racc[r] + e.dacc[r] * v_next[op_]
        done_list.append(tr)
        e.ops["ppo_store"] += r.numel() * 120

    def train_iter(self):
        cfg, e, dev = self.cfg, self.env, self.device
        p = cfg.ppo
        e.reset_timing()
        e.n_div = e.n_rewire = 0
        e.done_rets = []
        done = []
        ops_hist = torch.zeros(N_OPS_E1, device=dev)
        n_dec = 0
        pf = self.model.flops()
        t_start = time.perf_counter()
        for t in range(cfg.env.growth_steps):
            # decisions (own events only)
            t0 = time.perf_counter()
            rows = e.wakers()
            n = rows.numel()
            if n:
                with torch.no_grad():
                    ob = e.observe(rows)
                    op_d, c_d, z_d, wb_d, v = self.model.dists(ob)
                    if self.random_policy:                                 # CONTROL (cost dry run): uniform valid ops
                        op_d = Categorical(logits=torch.zeros_like(op_d.logits).masked_fill(~ob["mask"], NEG))
                    op, ci, z, wb = op_d.sample(), c_d.sample(), z_d.sample(), wb_d.sample()
                    logp, _ = E1Policy.logp_ent(op, ci, z, wb, op_d, c_d, z_d, wb_d)
                self._complete(rows, v, done)
                for k, x in (("own", ob["own"]), ("cand", ob["cand"]), ("cmask", ob["cmask"]), ("mask", ob["mask"]),
                             ("glob", ob["glob"]), ("op", op), ("ci", ci), ("z", z), ("wb", wb), ("logp", logp), ("v", v)):
                    self.store[k][rows] = x
                e.open[rows] = True
                e.racc[rows], e.dacc[rows] = 0.0, 1.0
                e.t_next[rows] = e.step_i + 1 + e._geom(n)
                e.ops["policy"] += n * pf
                ops_hist += torch.bincount(op, minlength=N_OPS_E1).float()
                n_dec += n
                e.tm["policy"] += time.perf_counter() - t0
                e.apply(rows, ob, op, ci, z, wb[:, 0], wb[:, 1])
            # the body runs a segment; the game settles, charges, kills
            e.dead_now = None
            e.run_segment()
            e.dop_mean = e.dop_acc / e.seg
            e.dop_acc = torch.zeros_like(e.dop_acc)
            e.settle()
            e.fees_death_reward()
            if e.dead_now is not None:                                     # terminal transitions of the dead
                self._complete(e.dead_now, torch.zeros(e.dead_now.numel(), device=dev), done)
                e.open[e.dead_now] = False
            e.step_i += 1
            e.live_frac = float(e.alive.float().mean())
        t_roll = time.perf_counter() - t_start
        # PPO on completed transitions
        t1 = time.perf_counter()
        logs = {"pi_loss": 0.0, "v_loss": 0.0, "entropy": 0.0}
        n_tr = 0
        if done:
            batch = {k: torch.cat([d[k] for d in done]) for k in done[0]}
            nt = batch["ret"].numel()
            if nt > p.ppo_sample > 0:
                sel = torch.randperm(nt, device=dev)[:p.ppo_sample]
                batch = {k: v[sel] for k, v in batch.items()}
            n_tr = batch["ret"].numel()
            adv = batch["ret"] - batch["v"]
            adv = (adv - adv.mean()) / (adv.std() + 1e-8) if n_tr > 1 else adv
            mb = max(1, n_tr // p.minibatches)
            cnt = 0
            if not self.random_policy:
                for _ in range(p.epochs):
                    perm = torch.randperm(n_tr, device=dev)
                    for s in range(0, n_tr, mb):
                        idx = perm[s:s + mb]
                        ob = {k: batch[k][idx] for k in ("own", "cand", "cmask", "mask", "glob")}
                        op_d, c_d, z_d, wb_d, v = self.model.dists(ob)
                        logp, ent = E1Policy.logp_ent(batch["op"][idx], batch["ci"][idx], batch["z"][idx], batch["wb"][idx],
                                                      op_d, c_d, z_d, wb_d)
                        ratio = (logp - batch["logp"][idx]).exp()
                        a = adv[idx]
                        pi = -torch.min(ratio * a, ratio.clamp(1 - p.clip, 1 + p.clip) * a).mean()
                        vl = (v - batch["ret"][idx]).pow(2).mean()
                        loss = pi + p.value_coef * vl - p.entropy_coef * ent.mean()
                        self.opt.zero_grad()
                        loss.backward()
                        nn.utils.clip_grad_norm_(self.model.parameters(), p.max_grad_norm)
                        self.opt.step()
                        logs["pi_loss"] += pi.item(); logs["v_loss"] += vl.item(); logs["entropy"] += ent.mean().item()
                        cnt += 1
                        e.ops["ppo"] += 3 * idx.numel() * pf
                logs = {k: v / max(cnt, 1) for k, v in logs.items()}
        t_ppo = time.perf_counter() - t1
        self.iteration += 1
        h = e.alive & e.is_h
        ret = torch.stack(e.done_rets).mean(0) if e.done_rets else e.ep_ret * cfg.env.body_steps / max(e.body_ctr, 1)
        F = max(e.ops["fwd"], 1.0)
        Fa = max(e.ops["fwd_active"], 1.0)
        learn = {k: e.ops[k] for k in ("hebb", "settle", "game", "pack", "obs", "apply", "policy", "ppo", "ppo_store")}
        tot = sum(learn.values())
        rec = {"iter": self.iteration, "ret": ret.mean().item(), "G": e.G_seg.mean().item(),
               "live": h.sum().item() / e.B, "births": e.births, "deaths": e.deaths, "divides": e.n_div, "rewires": e.n_rewire,
               "dec": n_dec, "train": n_tr, "ops": (ops_hist / max(n_dec, 1)).tolist(), "noop": (ops_hist[0] / max(n_dec, 1)).item(),
               "bank": (e.bank[h].mean().item() if h.any() else 0.0) / e.f, "inc": (e.inc_ema[h].mean().item() if h.any() else 0.0) / e.f,
               "active_per_hn": e.n_active / max(1, int(e.alive.sum())), "t_roll": t_roll, "t_ppo": t_ppo,
               "or_total": tot / F, "or_total_active": tot / Fa, "fl_fwd": F, "fl_fwd_active": Fa, **logs}
        for k, v in learn.items():
            rec[f"or_{k}"] = v / F
        wf = max(e.tm["fwd"], 1e-9)
        for k in ("hebb", "settle", "game", "pack", "policy", "apply", "body"):
            rec[f"tr_{k}"] = e.tm[k] / wf
        rec["tr_ppo"], rec["t_fwd"] = t_ppo / wf, e.tm["fwd"]
        return rec

    def train(self, iterations, callback=None):
        for _ in range(iterations):
            rec = self.train_iter()
            if callback is not None:
                callback(rec)


def run_e1(cfg, random_policy: bool = False):
    """train_scale.py entry point for --game e1: own loop and log lines."""
    import csv
    import json
    import os
    os.makedirs(cfg.out_dir, exist_ok=True)
    with open(os.path.join(cfg.out_dir, "config.json"), "w") as f:
        json.dump(cfg.to_dict(), f, indent=2)
    dev = torch.device("cpu")
    tr = E1Trainer(cfg, dev)
    tr.random_policy = random_policy
    e = tr.env
    print(f"e1: places {e.N} x {e.B} envs, alive {e.n0}, K {e.K}, W {e.Wg * e.seg}, D {cfg.env.e1_D}, M {cfg.env.e1_M}, "
          f"S {cfg.env.e1_S}, C {e.C}, policy flops/decision {tr.model.flops():.0f}"
          + ("  CONTROL random policy (cost dry run)" if random_policy else ""), flush=True)
    fh = open(os.path.join(cfg.out_dir, "log.csv"), "w", newline="")
    writer = None

    def cb(r):
        nonlocal writer
        row = {k: v for k, v in r.items() if k != "ops"}
        row["ops"] = "/".join(f"{x:.2f}" for x in r["ops"])
        if writer is None:
            writer = csv.DictWriter(fh, fieldnames=list(row))
            writer.writeheader()
        writer.writerow(row)
        fh.flush()
        it = r["iter"]
        if it % cfg.log_every == 0 or it == 1:
            print(f"it {it:4d}  ret {r['ret']:+7.1f}  G {r['G']:+.3f}  live/env {r['live']:.1f}  b/d {r['births']}/{r['deaths']}"
                  f"  div {r['divides']} rew {r['rewires']}  dec {r['dec']} train {r['train']}  NOOP {r['noop']:.3f}"
                  f"  ops {row['ops']}  ent {r['entropy']:.2f}  bank/f {r['bank']:.1f}  inc/f {r['inc']:.3f}"
                  f"  active/HN {r['active_per_hn']:.1f}  t {r['t_roll']:.1f}+{r['t_ppo']:.1f}s", flush=True)
            print(f"  ops/F dense: total {r['or_total']:.4f} (hebb {r['or_hebb']:.4f} settle {r['or_settle']:.4f}"
                  f" game {r['or_game']:.4f} pack {r['or_pack']:.4f} obs {r['or_obs']:.4f} apply {r['or_apply']:.4f}"
                  f" policy {r['or_policy']:.4f} ppo {r['or_ppo']:.4f} store {r['or_ppo_store']:.4f})"
                  f"  vs active-slot F: {r['or_total_active']:.4f}  (F {r['fl_fwd']:.2e}, F_active {r['fl_fwd_active']:.2e})", flush=True)
            print(f"  wall/fwd: hebb {r['tr_hebb']:.3f} settle {r['tr_settle']:.3f} game {r['tr_game']:.3f} pack {r['tr_pack']:.3f}"
                  f" policy {r['tr_policy']:.3f} apply {r['tr_apply']:.3f} ppo {r['tr_ppo']:.3f} body {r['tr_body']:.3f}"
                  f" (fwd {r['t_fwd']:.2f}s)", flush=True)

    tr.train(cfg.ppo.iterations, cb)
    fh.close()
