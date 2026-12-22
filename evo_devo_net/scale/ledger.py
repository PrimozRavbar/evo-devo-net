"""Game "ledger" (ledger lineages): a mixin of CheetahEnv (cheetah.py).

Per HN (B, N): committed weights (W itself, own out-axon slots), output gain (init 1, multiplies the HN's output), a trial
(active, target slot or the gain, committed value, amp, sigma, age), a private ledger W_led with count n, savings (bank).

Ops (MAPPO, at the HN's own wake events only):
  TRIAL   (slot k from the target head, own existing axon; amp = led_amp (1 + tanh u0) / 2 from the scalar value head):
          pays led_fee T. TRIAL_G: the same on the own output gain (amp up to led_gain_amp).
  KEEP+ / KEEP-  commit committed +amp / -amp on the target (sign from the action only), trial ends.
  REVERT  restore the committed value exactly, trial ends.  EXTEND: trial age back to 0, pays led_fee T.
  DIVIDE  (no active trial, savings > led_div_bank T, a dormant near place): child gets the committed weights (existing
          placement, _clonal_clone with no mutation), half the savings, W_led / 2, n / 2, the gain. NOOP.
Fixed game rules: during a trial the target holds committed + sigma * amp, sigma = own +-1, antithetic pairs (a fresh
random sign at even age, its negative at odd age), redrawn each segment. The committed value is kept apart and restored
exactly at REVERT, at timeout (age >= led_tmax with no decision) and before every decision step (decisions see W =
committed). Once per segment, per active trial: pay = led_a T D sigma (D = the segment sum of the LMS dopamine, global),
W_led += pay / T, n += 1, savings += pay - led_c (amp / amp_max)^2 T; every live non-sensor HN pays led_upkeep T.
Death: hidden HN with savings <= 0 (sparse kill). W_led is written only by this update and the division split (a dead
place is cleared). No HN reads another's W_led. Event-rate cap (C5): deciders per decision step <= led_cap x live axons x
seg / policy MACs (excess awake HNs drawn at random stay asleep).
"""
from __future__ import annotations

import time

import torch

from .env import (OP_DIVIDE, OP_EXTEND, OP_KEEP_M, OP_KEEP_P, OP_NOOP, OP_REVERT, OP_TRIAL, OP_TRIAL_G, N_OPS_LEDGER,
                  ScaleEnv)

LED_OWN = 10                                                               # own observation width


class LedgerMixin:
    # ------------------------------------------------------------------ setup
    def _led_check(self):
        cfg = self.cfg
        if cfg.dop_baseline != "lms":
            raise ValueError("game ledger: needs --dop-baseline lms")
        if cfg.init_alive <= 0 or cfg.upkeep > 0:
            raise ValueError("game ledger: needs dormant places (--max-agents) and its own upkeep (no --upkeep)")
        if self.cons or self.osc or self.spike or cfg.consolidate_choose or cfg.plast_rate > 0 or cfg.slow_obs:
            raise ValueError("game ledger: not with consolidate, osc, spike, plasticity or slow_obs")
        if cfg.led_tmax < 1 or cfg.led_amp <= 0 or cfg.led_gain_amp <= 0:
            raise ValueError("game ledger: led_tmax >= 1, led_amp > 0, led_gain_amp > 0")
        self._life_on = True
        self.n_ops = N_OPS_LEDGER
        self.own_dim += LED_OWN
        self.led_pmacs = None                                              # policy MACs per decision (set by ScaleMAPPO)

    def _led_init(self):
        B, N, dev, cfg = self.B, self.N, self.device, self.cfg
        T = cfg.tr_T
        keep = self.E & (torch.cumsum(self.E.long(), -1) <= cfg.max_out)
        self.E, self.W = keep, self.W * keep
        self.E_ver += 1
        nonin = (~self.is_input)[None].expand(B, N)
        self.bank = torch.where(self.alive & nonin, cfg.led_bank0 * T, 0.0)
        self.gain = torch.ones(B, N, device=dev)
        self.tr_on = torch.zeros(B, N, dtype=torch.bool, device=dev)
        self.tr_k = torch.zeros(B, N, dtype=torch.long, device=dev)       # target slot; -1: the gain
        self.tr_wc = torch.zeros(B, N, device=dev)                        # committed value of the target
        self.tr_amp = torch.zeros(B, N, device=dev)
        self.tr_sig = torch.zeros(B, N, device=dev)
        self.tr_age = torch.zeros(B, N, dtype=torch.long, device=dev)
        self.led_W = torch.zeros(B, N, device=dev)                        # in units of T
        self.led_n = torch.zeros(B, N, device=dev)
        self.led_W0 = torch.zeros(B, N, device=dev)                       # W_led at the trial's start (evidence obs)
        self.led_fee = torch.zeros(B, N, device=dev)                      # fees since the last segment (reward)
        self.led_born = torch.zeros(B, N, dtype=torch.bool, device=dev)
        self._led_bank_prev = self.bank.clone()
        self._led_dsum = torch.zeros(B, device=dev)
        self.led_cnt = {k: 0 for k in ("trial", "trial_g", "keep_p", "keep_m", "revert", "extend", "timeout", "divide",
                                       "death", "cap_drop", "wake")}
        self.led_d2 = [0.0, 0]                                            # segment D^2 sum, count (logged)
        self.n_tdeath = 0
        self.tr_share = None

    # ------------------------------------------------------------------ helpers
    def _led_lim(self, gain):
        cfg = self.cfg
        return (0.0, cfg.led_gain_max) if gain else (-cfg.value_scale * cfg.w_max, cfg.value_scale * cfg.w_max)

    def _led_amp_max(self):
        return torch.where(self.tr_k < 0, self.cfg.led_gain_amp, self.cfg.led_amp)

    def _led_restore(self):
        """Every active trial's target back to its committed value (exact); a trial whose axon is gone ends."""
        b, i = self.tr_on.nonzero(as_tuple=True)
        if len(b) == 0:
            return 0
        k = self.tr_k[b, i]
        g = k < 0
        if g.any():
            self.gain[b[g], i[g]] = self.tr_wc[b[g], i[g]]
        a = ~g
        if a.any():
            ba, ia, ka = b[a], i[a], k[a]
            fl = (ba * self.N + ia) * self.K + ka
            ex = self.E.reshape(-1)[fl]
            self.W.view(-1)[fl[ex]] = self.tr_wc[ba[ex], ia[ex]]
            gone = ~ex
            if gone.any():                                                 # the axon died with its target: trial over
                self.tr_on[ba[gone], ia[gone]] = False
            self._touch(ba * self.N + ia)
        return len(b)

    def _led_write(self):
        """Fresh signs (antithetic pairs) and trial values for the active trials, before the segment."""
        b, i = self.tr_on.nonzero(as_tuple=True)
        n = len(b)
        if n == 0:
            return 0
        age = self.tr_age[b, i]
        rnd = torch.where(torch.rand(n, generator=self.gen, device=self.device) < 0.5, -1.0, 1.0)
        sig = torch.where(age % 2 == 0, rnd, -self.tr_sig[b, i])
        self.tr_sig[b, i] = sig
        k = self.tr_k[b, i]
        v = self.tr_wc[b, i] + sig * self.tr_amp[b, i]
        g = k < 0
        if g.any():
            lo, hi = self._led_lim(True)
            self.gain[b[g], i[g]] = v[g].clamp(lo, hi)
        a = ~g
        if a.any():
            lo, hi = self._led_lim(False)
            fl = (b[a] * self.N + i[a]) * self.K + k[a]
            self.W.view(-1)[fl] = v[a].clamp(lo, hi)
            self._touch(b[a] * self.N + i[a])
        return n

    # ------------------------------------------------------------------ masks, wake, observations
    def _led_masks(self, op_mask, prune_mask, rows):
        cfg, T = self.cfg, self.cfg.tr_T
        R = (lambda t: t) if rows is None else (lambda t: t[rows[0], rows[1]])   # noqa: E731
        m = torch.zeros(*op_mask.shape[:-1], N_OPS_LEDGER, dtype=torch.bool, device=self.device)
        m[..., OP_NOOP] = True
        if getattr(self, "tr_on", None) is None:
            return m
        nonin = (~self.is_input)[None].expand(self.B, self.N)
        al = R(self.alive & nonin)
        on = R(self.tr_on)
        bank = R(self.bank)
        m[..., OP_TRIAL] = al & ~on & (bank > cfg.led_fee * T) & prune_mask.any(-1)
        m[..., OP_TRIAL_G] = al & ~on & (bank > cfg.led_fee * T)
        m[..., OP_KEEP_P] = al & on
        m[..., OP_KEEP_M] = al & on
        m[..., OP_REVERT] = al & on
        m[..., OP_EXTEND] = al & on & (bank > cfg.led_fee * T)
        m[..., OP_DIVIDE] = al & R(self.hidden[None].expand(self.B, self.N)) & ~on & (bank > cfg.led_div_bank * T)
        if cfg.timing:
            self.op_count["ledger"] += 12 * m.shape[:-1].numel()
        return m

    def _led_cap(self):
        """Max deciders per decision step (C5): n x MACs / seg <= led_cap x live axons."""
        if self.led_pmacs is None:
            raise RuntimeError("game ledger: policy MACs per decision not set (event-rate cap)")
        A = float(self.degrees()[0].sum())
        return int(self.cfg.led_cap * A * self.seg / max(self.led_pmacs, 1.0))

    def _led_wake(self):
        cfg = self.cfg
        w = ScaleEnv._wake(self)
        if getattr(self, "tr_on", None) is None:
            return w & self.alive
        thr = cfg.led_div_bank * cfg.tr_T
        w = w | (self.tr_on & (self.tr_age >= cfg.led_tmax))               # own trial at its timeout: last chance to decide
        w = w | ((self.bank > thr) & (self._led_bank_prev <= thr)) | self.led_born
        self._led_bank_prev = self.bank.clone()
        self.led_born = torch.zeros_like(self.led_born)
        w = w & self.alive
        cap = self._led_cap()
        n = int(w.sum())
        if n > cap:                                                        # the cap (fixed): a random subset stays awake
            idx = w.reshape(-1).nonzero().squeeze(1)
            keep = idx[torch.randperm(n, generator=self.gen, device=self.device)[:cap]]
            w = torch.zeros_like(w).reshape(-1)
            w[keep] = True
            w = w.view(self.B, self.N)
            self.led_cnt["cap_drop"] += n - cap
        self.led_cnt["wake"] += int(w.sum())
        if cfg.timing:
            self.op_count["ledger"] += 8 * self.B * self.N
        return w

    def _led_own(self):
        cfg, T = self.cfg, self.cfg.tr_T
        if getattr(self, "tr_on", None) is None:
            return torch.zeros(self.B, self.N, LED_OWN, device=self.device)
        on = self.tr_on.float()
        n = self.led_n
        return torch.stack([torch.tanh(self.led_W / 10), torch.log1p(n) / 5, torch.tanh(self.led_W / (3 * n.clamp(min=1).sqrt())),
                            on * self.tr_amp / self._led_amp_max(), on, on * self.tr_age.float() / cfg.led_tmax,
                            self.gain / cfg.led_gain_max, torch.tanh(self.bank / (cfg.led_div_bank * T)),
                            on * torch.tanh((self.led_W - self.led_W0) / 3), on * (self.tr_k < 0).float()], -1)

    # ------------------------------------------------------------------ ops (before the segment)
    def _led_ops(self, op, target, value):
        cfg, B, N, K, dev = self.cfg, self.B, self.N, self.K, self.device
        t0 = time.perf_counter()
        T = cfg.tr_T
        n_act = self._led_restore()                                        # decisions see W = committed
        v0 = value[..., 0] if value.dim() == 3 else value
        u = (v0 / cfg.w_max).clamp(-1, 1)                                  # = tanh(u0)
        nonin = (~self.is_input)[None].expand(B, N)
        al = self.alive & nonin
        on = self.tr_on.clone()
        afford = self.bank > cfg.led_fee * T
        # KEEP+ / KEEP-: commit +-amp on the target (sign from the action), trial ends
        for o, s in ((OP_KEEP_P, 1.0), (OP_KEEP_M, -1.0)):
            b, i = ((op == o) & al & on).nonzero(as_tuple=True)
            if len(b):
                k = self.tr_k[b, i]
                v = self.tr_wc[b, i] + s * self.tr_amp[b, i]
                g = k < 0
                if g.any():
                    lo, hi = self._led_lim(True)
                    self.gain[b[g], i[g]] = v[g].clamp(lo, hi)
                a = ~g
                if a.any():
                    lo, hi = self._led_lim(False)
                    fl = (b[a] * N + i[a]) * K + k[a]
                    self.W.view(-1)[fl] = v[a].clamp(lo, hi)
                    self._touch(b[a] * N + i[a])
                self.tr_on[b, i] = False
                self.led_cnt["keep_p" if s > 0 else "keep_m"] += len(b)
        rv = (op == OP_REVERT) & al & on                                   # already restored
        self.tr_on = self.tr_on & ~rv
        self.led_cnt["revert"] += int(rv.sum())
        ex = (op == OP_EXTEND) & al & self.tr_on & afford
        if ex.any():
            self.tr_age = torch.where(ex, 0, self.tr_age)
            self.bank = self.bank - ex * cfg.led_fee * T
            self.led_fee = self.led_fee + ex * cfg.led_fee * T
            self.led_cnt["extend"] += int(ex.sum())
        # TRIAL (own existing axon slot) / TRIAL_G (own gain)
        tr = (op == OP_TRIAL) & al & ~on & afford
        if tr.any():
            b, i = tr.nonzero(as_tuple=True)
            k = target[b, i]
            okE = self.E[b, i, k]
            b, i, k = b[okE], i[okE], k[okE]
            self.tr_k[b, i] = k
            self.tr_wc[b, i] = self.W[b, i, k]
            self.tr_amp[b, i] = cfg.led_amp * (1 + u[b, i]) / 2
            self._led_start(b, i)
            self.led_cnt["trial"] += len(b)
        tg = (op == OP_TRIAL_G) & al & ~on & afford
        if tg.any():
            b, i = tg.nonzero(as_tuple=True)
            self.tr_k[b, i] = -1
            self.tr_wc[b, i] = self.gain[b, i]
            self.tr_amp[b, i] = cfg.led_gain_amp * (1 + u[b, i]) / 2
            self._led_start(b, i)
            self.led_cnt["trial_g"] += len(b)
        # DIVIDE: committed weights (all trials restored above), half savings / W_led / n, the gain
        dv = (op == OP_DIVIDE) & al & self.hidden[None] & ~on & (self.bank > cfg.led_div_bank * T)
        n_div = 0
        if dv.any():
            cl = self._claim(dv)
            if cl is not None:
                b, p, c, _ = cl
                self._clonal_clone(b, p, c, torch.zeros(B, N, K, device=dev), sign=1.0)   # (halves the bank)
                for nm in ("led_W", "led_n"):
                    t = getattr(self, nm)
                    half = t[b, p] / 2
                    t[b, p], t[b, c] = half, half
                self.gain[b, c] = self.gain[b, p]
                self.tr_on[b, c] = False
                self.tr_age[b, c] = 0
                self.led_W0[b, c] = 0.0
                self.led_born[b, c] = True
                n_div = len(c)
                self.led_cnt["divide"] += n_div
                self.births += n_div
        # timeout: no decision at led_tmax -> restored (done above), trial ends; never commits
        to = self.tr_on & (self.tr_age >= cfg.led_tmax)
        self.tr_on = self.tr_on & ~to
        self.led_cnt["timeout"] += int(to.sum())
        n_w = self._led_write()
        if cfg.timing:
            self.tm["ledger"] += time.perf_counter() - t0
            self.op_count["ledger"] += 12 * B * N + 8 * (n_act + n_w) + 20 * int((op != OP_NOOP).sum())

    def _led_start(self, b, i):
        T = self.cfg.tr_T
        self.tr_on[b, i] = True
        self.tr_age[b, i] = 0
        self.tr_sig[b, i] = 0.0
        self.led_W0[b, i] = self.led_W[b, i]
        self.bank[b, i] -= self.cfg.led_fee * T
        self.led_fee[b, i] += self.cfg.led_fee * T

    # ------------------------------------------------------------------ once per segment (after it)
    def _led_post(self, D):
        """D (B,): segment sum of the LMS dopamine. Ledger update, pay, energy, upkeep; sets credit (net per step)."""
        cfg, B, N = self.cfg, self.B, self.N
        T, seg = cfg.tr_T, self.seg
        on = self.tr_on & self.alive
        onf = on.float()
        pay = cfg.led_a * T * D[:, None] * self.tr_sig * onf               # (B,N)
        self.led_W = self.led_W + pay / T
        self.led_n = self.led_n + onf
        energy = cfg.led_c * T * (self.tr_amp / self._led_amp_max()).pow(2) * onf
        live = self.alive & ~self.is_input[None]
        net = (pay - energy - cfg.led_upkeep * T) * live
        self.bank = torch.where(live, self.bank + net, 0.0)
        self.tr_age = self.tr_age + on.long()
        self.credit = net / seg
        self.credit_dop = self.credit
        self.led_d2[0] += float(D.pow(2).sum())
        self.led_d2[1] += B
        if cfg.timing:
            self.op_count["ledger"] += 16 * B * N

    def _led_kill(self, dead):
        """Bankruptcy: the place is cleared (trial, ledger, gain), then the sparse kill of rows and axons into them."""
        self.tr_on = self.tr_on & ~dead
        for nm in ("led_W", "led_n", "led_W0", "tr_amp", "tr_sig"):
            setattr(self, nm, torch.where(dead, 0.0, getattr(self, nm)))
        self.gain = torch.where(dead, 1.0, self.gain)
        self.led_cnt["death"] += int(dead.sum())
        self._tr_kill(dead)

    def _led_stats(self) -> dict:
        if getattr(self, "tr_on", None) is None:
            return {}
        T = self.cfg.tr_T
        h = self.alive & self.hidden
        nh = h.sum().clamp(min=1)
        live = self.alive & ~self.is_input[None]
        nl = live.sum().clamp(min=1)
        c = self.led_cnt
        d2 = (self.led_d2[0] / max(self.led_d2[1], 1)) ** 0.5
        return {"l_live": h.sum().item() / self.B, "l_on": (self.tr_on.sum() / nl).item(),
                "l_bank": ((self.bank * live).sum() / nl).item() / T, "l_W": ((self.led_W * live).sum() / nl).item(),
                "l_Wsd": self.led_W[live].std().item() if int(live.sum()) > 1 else 0.0,
                "l_n": ((self.led_n * live).sum() / nl).item(), "l_gain": ((self.gain * live).sum() / nl).item(),
                "l_Dsd": d2, "l_ops": "/".join(str(c[k]) for k in ("trial", "trial_g", "keep_p", "keep_m", "revert",
                                                                    "extend", "timeout", "divide", "death")),
                "l_cap": c["cap_drop"], "l_wake": c["wake"]}
