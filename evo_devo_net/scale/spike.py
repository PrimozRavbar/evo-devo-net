"""Metabolic stochastic-spiking hyper-neurons (neuron = "spike"; cheetah.py hooks call into SpikeNet).

Per control step (fixed dynamics of the neuron; nothing here changes a weight or a parameter):
* sensors: s ~ Bernoulli(sigmoid(spike_sensor_gain * obs)) (obs: the squashed observation in [-1, 1]);
* hidden HNs: v <- lambda v + I + bias, I = sum over spiking presyn of w * b_pre; p = sigmoid((v - theta) / T);
  s ~ Bernoulli(p); on a spike v <- 0 and the HN is refractory (s = 0, v held at 0) for r steps;
* motors: c <- a c + I + bias (a = exp(-1 / spike_motor_tau)), u = tanh(c + motor_noise eps) (continuous; their
  out-axons carry u every step).
Forward is event-driven: only the spikers' (and the 6 motors') out-rows are scattered (rho N K adds, not N K).
Post signal of a hidden HN for the existing synapse statistic: eps = s - p (motors: their injected noise).

Per-HN parameters theta, log tau, log T, burst b in {1, 2, 4}, refractory r in {1, 2, 4} change ONLY by the agent's
op TUNE (3-d Gaussian steps on theta, log tau, log T; categorical b and r). TUNE pay (fixed game rule, like the
osc TUNE pay): own continuous steps since the last segment x this segment's fresh local evidence
z_c = sum_t dop_t q_c,t, q_c = l q_c + (s - p) dlogit/dc (likelihood-ratio eligibility of the own spike only), plus
the log2 b step x sum over own out-axons of w zn (own synapse evidence, already computed); each scaled by its
running size. r has no evidence (its change is not paid directly). Nothing passes between neurons.

Kernels: numba (fused per step: sensors, neuron update, compact, scatter; one more for the traces) when importable,
else a vectorized torch version (same arithmetic, torch RNG).
"""
from __future__ import annotations

import math
import time

import numpy as np
import torch

try:                                                                       # optional: pip install numba
    import numba
    from numba import njit
    HAVE_NUMBA = True
except Exception:                                                          # pragma: no cover
    HAVE_NUMBA = False

BURSTS = (1.0, 2.0, 4.0)
REFRAC = (1, 2, 4)
TUNE_C = (0.2, 0.2, 0.2)                                                   # TUNE step sizes: dtheta, dlog tau, dlog T
THETA_R, LTAU_R, LT_R = (-1.0, 5.0), (0.0, math.log(20.0)), (math.log(0.05), math.log(2.0))
KIND_SENS, KIND_MOT, KIND_HID = 0, 1, 2

if HAVE_NUMBA:
    @njit(cache=True)
    def _nb_seed(s):
        np.random.seed(s)

    @njit(cache=True)
    def _nb_forward(obs, sidx, gain, kind, alive, cur, v, refc, lam, theta, invT, bval, rsteps, bias, am, nscale,
                    crow, col, w, x, p, s, post, e3, nspk, unif, use_unif):
        """One control step, fused. Returns the number of scatter adds (axons carrying an event)."""
        n_add = 0
        # sensors: Bernoulli spikes, scattered now (they reach this step's drive)
        for k in range(sidx.shape[0]):
            i = sidx[k]
            pk = 1.0 / (1.0 + math.exp(-gain * obs[k]))
            r_ = unif[i] if use_unif else np.random.random()
            sk = 1.0 if r_ < pk else 0.0
            p[i] = pk
            s[i] = sk
            x[i] = sk
            post[i] = 0.0
            if sk > 0.0:
                nspk[i] += 1
                for a in range(crow[i], crow[i + 1]):
                    cur[col[a]] += w[a]
                n_add += crow[i + 1] - crow[i]
        BN = kind.shape[0]
        for i in range(BN):
            kd = kind[i]
            if kd == 0:
                cur[i] = 0.0
                continue
            if not alive[i]:
                x[i] = 0.0; p[i] = 0.0; s[i] = 0.0; post[i] = 0.0; cur[i] = 0.0
                e3[i, 0] = 0.0; e3[i, 1] = 0.0; e3[i, 2] = 0.0
                continue
            if kd == 1:                                                    # motor: leaky-filtered current, continuous
                c = am * v[i] + cur[i] + bias[i]
                v[i] = c
                nz = nscale[i] * (unif[i] if use_unif else np.random.standard_normal())
                x[i] = math.tanh(c + nz)
                post[i] = nz
                p[i] = 0.0; s[i] = 0.0
                cur[i] = 0.0
                continue
            # hidden: stochastic LIF
            if refc[i] > 0:
                refc[i] -= 1
                v[i] = 0.0
                x[i] = 0.0; p[i] = 0.0; s[i] = 0.0; post[i] = 0.0
                e3[i, 0] = 0.0; e3[i, 1] = 0.0; e3[i, 2] = 0.0
                cur[i] = 0.0
                continue
            v_old = v[i]
            vi = lam[i] * v_old + cur[i] + bias[i]
            cur[i] = 0.0
            it = invT[i]
            m = (vi - theta[i]) * it
            pi = 1.0 / (1.0 + math.exp(-m))
            r_ = unif[i] if use_unif else np.random.random()
            si = 1.0 if r_ < pi else 0.0
            d = si - pi
            # likelihood-ratio eligibility of the own spike: dlogit / dtheta, dlog tau (one-step), dlog T
            tau = -1.0 / math.log(lam[i])
            e3[i, 0] = -d * it
            e3[i, 1] = d * it * v_old * lam[i] / tau
            e3[i, 2] = -d * m
            p[i] = pi
            s[i] = si
            post[i] = d
            if si > 0.0:
                v[i] = 0.0
                refc[i] = rsteps[i]
                nspk[i] += 1
                x[i] = bval[i]
            else:
                v[i] = vi
                x[i] = 0.0
        # scatter: the spikers' and the motors' out-rows (for the next step's drive)
        for i in range(BN):
            kd = kind[i]
            if kd == 0:
                continue
            xi = x[i]
            if xi == 0.0:
                continue
            if kd == 2 or kd == 1:
                for a in range(crow[i], crow[i + 1]):
                    cur[col[a]] += w[a] * xi
                n_add += crow[i + 1] - crow[i]
        return n_add

    @njit(cache=True)
    def _nb_traces(dop, N, ld, kind, alive, post, x, e3, lq, lp, dlq, zb, q3, z3):
        BN = kind.shape[0]
        for i in range(BN):
            dd = dop[i // N]
            a = ld * lq[i] + post[i]
            lq[i] = a
            lp[i] = ld * lp[i] + x[i]
            dq = dd * a
            dlq[i] = dq
            zb[i] += dq
            if kind[i] == 2 and alive[i]:
                for c in range(3):
                    qc = ld * q3[i, c] + e3[i, c]
                    q3[i, c] = qc
                    z3[i, c] += dd * qc


def _torch_forward(sn, obs, unif=None):
    """Vectorized torch version of _nb_forward (same arithmetic). unif: (BN,) uniforms / normals for tests."""
    k = sn
    BN = k.kind_t.shape[0]
    g = k.gen
    if unif is None:
        unif = torch.rand(BN, generator=g)
        nrm = torch.randn(BN, generator=g)
    else:
        nrm = unif
    sidx = k.sidx_t
    ps = torch.sigmoid(k.gain * obs.reshape(-1))
    ss = (unif[sidx] < ps).float()
    k.p_t[sidx], k.s_t[sidx], k.x_t[sidx], k.post_t[sidx] = ps, ss, ss, 0.0
    k.nspk_t[sidx] += ss.long()
    cur = k.cur_t
    n_add = 0
    if ss.any():
        n_add += _torch_scatter(k, sidx[ss > 0], ss[ss > 0], cur)
    hid = (k.kind_t == KIND_HID) & k.alive_t
    mot = (k.kind_t == KIND_MOT) & k.alive_t
    dead = (k.kind_t != KIND_SENS) & ~k.alive_t
    ref = hid & (k.refc_t > 0)
    run = hid & ~ref
    v_old = k.v_t.clone()
    # motors
    c = k.am * v_old + cur + k.bias_t
    nz = k.nscale_t * nrm
    k.x_t[mot] = torch.tanh(c + nz)[mot]
    k.post_t[mot] = nz[mot]
    k.v_t[mot] = c[mot]
    k.p_t[mot] = 0.0; k.s_t[mot] = 0.0
    # hidden
    vi = k.lam_t * v_old + cur + k.bias_t
    m = (vi - k.theta_t) * k.invT_t
    pi = torch.sigmoid(m)
    si = (unif < pi).float()
    d = si - pi
    tau = -1.0 / torch.log(k.lam_t)
    e = torch.stack([-d * k.invT_t, d * k.invT_t * v_old * k.lam_t / tau, -d * m], -1)
    k.e3_t[run] = e[run]
    k.p_t[run], k.s_t[run], k.post_t[run] = pi[run], si[run], d[run]
    spk = run & (si > 0)
    k.v_t[run] = torch.where(spk, 0.0, vi)[run]
    k.refc_t[spk] = k.rsteps_t[spk]
    k.nspk_t[spk] += 1
    k.x_t[run] = torch.where(spk, k.bval_t, 0.0)[run]
    zero = ref | dead
    k.refc_t[ref] -= 1
    k.v_t[ref] = 0.0
    for t_ in (k.x_t, k.p_t, k.s_t, k.post_t):
        t_[zero] = 0.0
    k.e3_t[zero] = 0.0
    cur.zero_()
    act = ((k.kind_t != KIND_SENS) & (k.x_t != 0)).nonzero().squeeze(1)
    if act.numel():
        n_add += _torch_scatter(k, act, k.x_t[act], cur)
    return n_add


def _torch_scatter(k, rows, val, cur):
    lo, n = k.crow_t[rows], k.crow_t[rows + 1] - k.crow_t[rows]
    tot = int(n.sum())
    if tot == 0:
        return 0
    off = torch.arange(tot) - torch.repeat_interleave(torch.cumsum(n, 0) - n, n)
    idx = torch.repeat_interleave(lo, n) + off
    cur.index_add_(0, k.col_t[idx], k.w_t[idx] * torch.repeat_interleave(val, n))
    return tot


def _torch_traces(k, dop, N, ld, lq, lp, dlq, zb):
    d = dop.repeat_interleave(N)
    lq.mul_(ld).add_(k.post_t)
    lp.mul_(ld).add_(k.x_t)
    dlq.copy_(d * lq)
    zb.add_(dlq)
    h = ((k.kind_t == KIND_HID) & k.alive_t).float()[:, None]
    k.q3_t.mul_(ld).add_(k.e3_t).mul_(h)
    k.z3_t.add_(d[:, None] * k.q3_t)


class SpikeNet:
    """State and kernels of the spiking HNs of one CheetahEnv (B envs x N places, flat B*N)."""

    def __init__(self, env, use_numba: bool | None = None):
        cfg, B, N = env.cfg, env.B, env.N
        self.env, self.B, self.N = env, B, N
        self.numba = HAVE_NUMBA if use_numba is None else (use_numba and HAVE_NUMBA)
        self.gain = cfg.spike_sensor_gain
        self.am = math.exp(-1.0 / cfg.spike_motor_tau)
        kind = torch.full((N,), KIND_HID, dtype=torch.int8)
        kind[:env.S] = KIND_SENS
        kind[env.out_slice] = KIND_MOT
        self.kind_t = kind.repeat(B).contiguous()
        self.sidx_t = (torch.arange(B)[:, None] * N + torch.arange(env.S)[None]).reshape(-1).contiguous()
        self.hid = torch.zeros(N, dtype=torch.bool)
        self.hid[env.S + env.M:] = True
        self.c = torch.tensor(TUNE_C)
        self.tune_cats = (len(BURSTS), len(REFRAC))
        if self.numba:
            self._warmup()

    def _warmup(self):
        """JIT-compile (or load the cache) outside any timed region."""
        f32, i64 = np.float32, np.int64
        z = lambda n, t=f32: np.zeros(n, t)                                # noqa: E731
        kind = np.array([0, 1, 2], np.int8)
        _nb_forward(z(1), np.array([0], i64), 1.0, kind, np.ones(3, np.bool_), z(3), z(3), np.zeros(3, np.int32),
                    np.full(3, 0.5, f32), z(3), np.ones(3, f32), np.ones(3, f32), np.ones(3, np.int32), z(3), 0.5, z(3),
                    np.zeros(4, i64), np.zeros(0, i64), z(0), z(3), z(3), z(3), z(3), np.zeros((3, 3), f32),
                    np.zeros(3, i64), z(3), False)
        _nb_traces(z(1), 3, 0.9, kind, np.ones(3, np.bool_), z(3), z(3), np.zeros((3, 3), f32), z(3), z(3), z(3), z(3),
                   np.zeros((3, 3), f32), np.zeros((3, 3), f32))

    # ------------------------------------------------------------------ state
    def init_state(self, gen):
        """A new net: per-HN parameters drawn so the net is active (rho ~ 2-8 %), membrane state at rest."""
        B, N = self.B, self.N
        BN = B * N
        self.gen = gen
        self.theta = torch.zeros(B, N)
        self.ltau = torch.zeros(B, N)
        self.lT = torch.zeros(B, N)
        self.bi = torch.zeros(B, N, dtype=torch.long)
        self.ri = torch.zeros(B, N, dtype=torch.long)
        self._fresh(torch.ones(B, N, dtype=torch.bool))
        self.v_t = torch.zeros(BN)
        self.refc_t = torch.zeros(BN, dtype=torch.int32)
        self.cur_t = torch.zeros(BN)
        self.x_t, self.p_t, self.s_t, self.post_t = (torch.zeros(BN) for _ in range(4))
        self.e3_t, self.q3_t, self.z3_t = (torch.zeros(BN, 3) for _ in range(3))
        self.nspk_t = torch.zeros(BN, dtype=torch.int64)
        self.dlq_t = torch.zeros(BN)
        self.unif_t = torch.zeros(1)
        self.rate = torch.full((B, N), 0.05)                               # own spike rate, slow average (observed)
        self.burst_in = torch.zeros(B, N)                                  # fraction of own input events from bursts
        self.z_sq = torch.full((B, N, 4), 1e-8)                            # running size of own TUNE evidence
        self.tune_acc = torch.zeros(B, N, 4)                               # own TUNE steps to score (theta, ltau, lT, log2 b)
        self.tune_ema = torch.zeros(B, N)
        self.pay = torch.zeros(B, N)
        self.n_tune = 0
        self.n_spk_seg = 0.0
        self.n_add_seg = 0.0

    def _fresh(self, m):
        """Fresh random parameters at places m (B, N): theta ~ 1.5 + 0.25 N(0,1), tau ~ 5 exp(0.2 N(0,1)), T = 0.5,
        b = 1, r = 2."""
        g = self.gen
        sh = self.theta.shape
        self.theta = torch.where(m, (1.5 + 0.25 * torch.randn(sh, generator=g)).clamp(*THETA_R), self.theta)
        self.ltau = torch.where(m, (math.log(5.0) + 0.2 * torch.randn(sh, generator=g)).clamp(*LTAU_R), self.ltau)
        self.lT = torch.where(m, torch.full(sh, math.log(0.5)), self.lT)
        self.bi = torch.where(m, 0, self.bi)
        self.ri = torch.where(m, 1, self.ri)

    def reset_places(self, b, c):
        """Newborns at (b, c) start fresh (parameters, membrane, traces)."""
        m = torch.zeros(self.B, self.N, dtype=torch.bool)
        m[b, c] = True
        self._fresh(m)
        f = m.reshape(-1)
        self.v_t[f] = 0.0
        self.refc_t[f] = 0
        self.q3_t[f] = 0.0
        self.tune_acc[m] = 0.0

    def kill(self, dead):
        self.tune_acc = torch.where(dead[..., None], 0.0, self.tune_acc)
        f = dead.reshape(-1)
        self.v_t[f] = 0.0
        self.refc_t[f] = 0

    # ------------------------------------------------------------------ one segment
    def begin_segment(self, env, crow, col, w, bias, alive, trace_reset: bool):
        """Per segment: the out-row CSR (by owner) of the existing axons, derived per-HN constants."""
        self.crow_t, self.col_t = crow.contiguous(), col.contiguous()
        self.w_t = w.contiguous().float()
        self.bias_t = bias.reshape(-1).contiguous().float()
        self.alive_t = alive.reshape(-1).contiguous()
        self.lam_t = torch.exp(-torch.exp(-self.ltau)).reshape(-1).contiguous()
        self.invT_t = torch.exp(-self.lT).reshape(-1).contiguous()
        self.bval_t = torch.tensor(BURSTS)[self.bi].reshape(-1).contiguous()
        self.rsteps_t = torch.tensor(REFRAC, dtype=torch.int32)[self.ri].reshape(-1).contiguous()
        self.nscale_t = env.noise_scale[None].expand(self.B, -1).reshape(-1).contiguous()
        self.nspk_t.zero_()
        self.z3_t.zero_()
        if trace_reset:
            self.q3_t.zero_()
        self.n_spk_seg = 0.0
        self.n_add_seg = 0.0
        if self.numba:
            self._nb = dict(kind=self.kind_t.numpy(), alive=self.alive_t.numpy(), cur=self.cur_t.numpy(), v=self.v_t.numpy(),
                            refc=self.refc_t.numpy(), lam=self.lam_t.numpy(), theta=self.theta.reshape(-1).contiguous().numpy(),
                            invT=self.invT_t.numpy(), bval=self.bval_t.numpy(), rsteps=self.rsteps_t.numpy(),
                            bias=self.bias_t.numpy(), nscale=self.nscale_t.numpy(), crow=self.crow_t.numpy(),
                            col=self.col_t.numpy(), w=self.w_t.numpy(), x=self.x_t.numpy(), p=self.p_t.numpy(),
                            s=self.s_t.numpy(), post=self.post_t.numpy(), e3=self.e3_t.numpy(), nspk=self.nspk_t.numpy(),
                            q3=self.q3_t.numpy(), z3=self.z3_t.numpy(), dlq=self.dlq_t.numpy())
            _nb_seed(int(torch.randint(0, 2 ** 31 - 1, (1,), generator=self.gen)))
        else:
            self.theta_t = self.theta.reshape(-1).contiguous()

    def forward(self, obs):
        """One control step: returns x (B, N) (sensors / hidden: spikes x b, motors: u), a fresh tensor."""
        if self.numba:
            k = self._nb
            o = obs.reshape(-1).contiguous().numpy()
            n_add = _nb_forward(o, self.sidx_t.numpy(), self.gain, k["kind"], k["alive"], k["cur"], k["v"], k["refc"],
                                k["lam"], k["theta"], k["invT"], k["bval"], k["rsteps"], k["bias"], self.am, k["nscale"],
                                k["crow"], k["col"], k["w"], k["x"], k["p"], k["s"], k["post"], k["e3"], k["nspk"],
                                self.unif_t.numpy(), False)
        else:
            n_add = _torch_forward(self, obs)
        self.n_add_seg += n_add
        return self.x_t.view(self.B, self.N).clone()

    def traces(self, dop, ld, lq, lp, zb):
        """Own traces after the step's dopamine: lq = l lq + post, lp = l lp + x, zb += dop lq, TUNE eligibility traces
        and evidence. Returns dop x lq (B*N)."""
        if self.numba:
            k = self._nb
            _nb_traces(dop.contiguous().numpy(), self.N, ld, k["kind"], k["alive"], k["post"], k["x"], k["e3"],
                       lq.numpy(), lp.numpy(), k["dlq"], zb.numpy(), k["q3"], k["z3"])
        else:
            _torch_traces(self, dop, self.N, ld, lq, lp, self.dlq_t, zb)
        return self.dlq_t

    def end_segment(self, env, live, src_live, w_live, zn_live, seg):
        """Once per segment: own rate, input burst fraction (observed), TUNE pay (added to own credit). O(N + A)."""
        B, N = self.B, self.N
        cnt = self.nspk_t.view(B, N).float()
        self.n_spk_seg = float(cnt[:, self.hid].sum())
        self.rate = self.rate + 0.05 * (cnt / seg - self.rate)
        nf = self.nspk_t.float()
        bf = (self.bval_t > 1).float() * nf
        dst_live = self.col_t if self.col_t.numel() == src_live.numel() else None
        if dst_live is not None:                                           # events received / burst events received
            ev = torch.zeros(B * N).index_add_(0, dst_live, nf[src_live])
            eb = torch.zeros(B * N).index_add_(0, dst_live, bf[src_live])
            self.burst_in = (eb / ev.clamp(min=1)).view(B, N)
        zb_ = torch.zeros(B * N).index_add_(0, src_live, w_live * zn_live).view(B, N)   # sum over own axons of w zn
        z = torch.cat([self.z3_t.view(B, N, 3), zb_[..., None]], -1)
        self.z_sq = self.z_sq + env.cfg.earn_rate * (z.pow(2) - self.z_sq)
        zn = z / (self.z_sq.sqrt() + 1e-12)
        h = (self.hid[None] & env.alive).float()
        pay = (self.tune_acc * zn).sum(-1) * h / seg
        self.tune_acc = torch.zeros_like(self.tune_acc)
        self.tune_ema = self.tune_ema + env.cfg.earn_rate * (pay - self.tune_ema)
        self.pay = pay
        return pay

    # ------------------------------------------------------------------ the agent's op
    def tune_mask(self, alive):
        return self.hid[None] & alive

    def tune(self, op, d, m):
        """TUNE (m: the agents whose op is TUNE and allowed): theta += 0.2 clip(d0), log tau += 0.2 clip(d1),
        log T += 0.2 clip(d2), clipped to their ranges; b = BURSTS[d3], r = REFRAC[d4]."""
        if not m.any():
            return
        st = self.c * d[..., :3].clamp(-1, 1) * m[..., None]
        old = torch.stack([self.theta, self.ltau, self.lT], -1)
        new = torch.stack([(self.theta + st[..., 0]).clamp(*THETA_R), (self.ltau + st[..., 1]).clamp(*LTAU_R),
                           (self.lT + st[..., 2]).clamp(*LT_R)], -1)
        self.theta, self.ltau, self.lT = new.unbind(-1)
        bi_new = torch.where(m, d[..., 3].round().long().clamp(0, len(BURSTS) - 1), self.bi)
        self.ri = torch.where(m, d[..., 4].round().long().clamp(0, len(REFRAC) - 1), self.ri)
        db = (bi_new - self.bi).float()                                    # log2 b step
        self.bi = bi_new
        self.tune_acc = self.tune_acc + torch.cat([(new - old) / self.c, db[..., None]], -1)
        self.n_tune += int(m.sum())

    # ------------------------------------------------------------------ observation
    def obs(self, alive, gs, N):
        """theta, log tau, log T (scaled), b, r (index / 2), tanh(10 rate), tanh(own (s - p) trace), burst input
        fraction, tanh(TUNE pay EMA). Parameters: hidden places only."""
        h = (self.hid[None] & alive).float()
        lq = self.env.lq.view(self.B, self.N) if getattr(self.env, "lq", None) is not None else torch.zeros_like(h)
        return torch.stack([h * self.theta / 2, h * (self.ltau - math.log(5.0)), h * (self.lT - math.log(0.5)),
                            h * self.bi.float() / 2, h * self.ri.float() / 2, torch.tanh(10 * self.rate),
                            torch.tanh(lq), self.burst_in, torch.tanh(gs * N / 16 * self.tune_ema)], -1)

    def stats(self, alive):
        h = self.hid[None] & alive
        nh = max(int(h.sum()), 1)
        mean = lambda t: float((t * h).sum()) / nh                         # noqa: E731
        return {"spk_rho": mean(self.rate), "spk_theta": mean(self.theta), "spk_tau": mean(self.ltau.exp()),
                "spk_T": mean(self.lT.exp()), "spk_b": mean(torch.tensor(BURSTS)[self.bi]),
                "spk_r": mean(torch.tensor(REFRAC, dtype=torch.float32)[self.ri]), "spk_tunes": self.n_tune}
