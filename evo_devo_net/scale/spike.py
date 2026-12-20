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
z_c = sum_t dop_t q_c,t, q_c = l q_c + (s - p) dlogit/dc (likelihood-ratio eligibility of the own spike only; for theta
dlogit/dtheta = -1/T, so z_theta = -zb / T from the own post trace already kept), plus the log2 b step x sum over own
out-axons of w zn (own synapse evidence, already computed); each scaled by its running size. r has no evidence (its
change is not paid directly). Nothing passes between neurons. Input burst fraction (observed) every BURST_EVERY segments.

Kernels: numba, one fused pass per step (last step's dopamine into the traces, sensors, neuron update with a tabulated
logistic, own traces, compaction of the emitters) + the event-driven scatter (uint16 local targets); else a vectorized
torch version (same arithmetic, torch RNG). Timing note: the fused pass's wall time (forward + own traces) is
booked as forward.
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

# AoS layouts (float32): one row per place.  prm: per-segment constants; tr: per-step state and traces
P_LAM, P_LAMTAU, P_THETA, P_INVT, P_B, P_BIAS, P_REF, P_NS = range(8)
T_V, T_REFC, T_LQ, T_LP, T_ZB, T_Q, T_Z, T_NSPK = 0, 1, 2, 3, 4, 5, 8, 11       # T_Q, T_Z: 3 columns each
KIND_DEAD = 3
BURST_EVERY = 10                                                           # segments between input burst fraction updates
# the logistic, tabulated on [-16, 16) at 1/128 with linear interpolation (max error ~2e-7): no exp per neuron per step
SIG_TAB = (1.0 / (1.0 + np.exp(-(np.arange(4098) / 128.0 - 16.0)))).astype(np.float32)

if HAVE_NUMBA:
    _U12, _U25, _U27 = np.uint64(12), np.uint64(25), np.uint64(27)
    _UM, _U40 = np.uint64(2685821657736338717), np.uint64(40)

    @njit(cache=True, inline="always")
    def _xs(st):
        """xorshift64*: next state, a uniform in [0, 1)."""
        st ^= st >> _U12
        st ^= st << _U25
        st ^= st >> _U27
        return st, np.float32((st * _UM) >> _U40) * np.float32(1.0 / 16777216.0)

    @njit(cache=True, fastmath=True, inline="always")
    def _fsig(m, tab):
        y = (min(max(m, np.float32(-16.0)), np.float32(15.99)) + np.float32(16.0)) * np.float32(128.0)
        k = int(y)
        f = y - np.float32(k)
        return tab[k] + f * (tab[k + 1] - tab[k])

    @njit(cache=True, fastmath=True)
    def _nb_step(obs, gain, S, N, kind, prm, tr, cur, x, crow, col, w, act, rng, ld, dop, has_prev, am, unif, use_unif, tab,
                 do_tr=True):
        """One control step, fused in one pass over the places: (1) last step's traces get last step's dopamine
        (zb += dop lq, z_c += dop q_c); (2) sensors spike and scatter now; (3) motors / hidden update, own traces
        (lq = l lq + post, lp = l lp + x, q_c = l q_c + e_c), emitters compacted into act; (4) emitters' out-rows
        scattered for the next step. Returns the number of scatter adds."""
        n_add = 0
        n_act = 0
        B = kind.shape[0] // N
        st = rng[0]
        for b in range(B):
            d = dop[b] if has_prev else np.float32(0.0)
            for i in range(b * N, (b + 1) * N):
                if has_prev and do_tr:
                    tr[i, 4] += d * tr[i, 2]
                    tr[i, 9] += d * tr[i, 6]
                    tr[i, 10] += d * tr[i, 7]
                kd = kind[i]
                if kd == 0:                                                # sensor: Bernoulli, scattered now
                    pk = _fsig(gain * obs[b * S + i - b * N], tab)
                    if use_unif:
                        u = unif[i]
                    else:
                        st, u = _xs(st)
                    sk = np.float32(1.0) if u < pk else np.float32(0.0)
                    x[i] = sk
                    cur[i] = 0.0
                    tr[i, 2] = ld * tr[i, 2]
                    tr[i, 3] = ld * tr[i, 3] + sk
                    if sk > 0.0:
                        tr[i, 11] += 1.0
                        for a in range(crow[i], crow[i + 1]):
                            cur[b * N + col[a]] += w[a]
                        n_add += crow[i + 1] - crow[i]
                    continue
                if kd == 3:                                                # dead place
                    x[i] = 0.0
                    cur[i] = 0.0
                    tr[i, 2] = ld * tr[i, 2]
                    tr[i, 3] = ld * tr[i, 3]
                    tr[i, 6] = 0.0; tr[i, 7] = 0.0
                    continue
                if kd == 1:                                                # motor: leaky-filtered current, continuous
                    c = am * tr[i, 0] + cur[i] + prm[i, 5]
                    tr[i, 0] = c
                    cur[i] = 0.0
                    if use_unif:
                        g = unif[i]
                    else:
                        st, u1 = _xs(st)
                        st, u2 = _xs(st)
                        g = math.sqrt(-2.0 * math.log(1.0 - u1)) * math.cos(6.283185307179586 * u2)
                    nz = prm[i, 7] * g
                    xi = math.tanh(c + nz)
                    x[i] = xi
                    tr[i, 2] = ld * tr[i, 2] + nz
                    tr[i, 3] = ld * tr[i, 3] + xi
                    act[n_act] = i
                    n_act += 1
                    continue
                if tr[i, 1] > 0.0:                                         # hidden, refractory
                    tr[i, 1] -= 1.0
                    tr[i, 0] = 0.0
                    x[i] = 0.0
                    cur[i] = 0.0
                    tr[i, 2] = ld * tr[i, 2]
                    tr[i, 3] = ld * tr[i, 3]
                    tr[i, 6] = ld * tr[i, 6]; tr[i, 7] = ld * tr[i, 7]
                    continue
                v_old = tr[i, 0]                                           # hidden: stochastic LIF
                vi = prm[i, 0] * v_old + cur[i] + prm[i, 5]
                cur[i] = 0.0
                it = prm[i, 3]
                m = (vi - prm[i, 2]) * it
                pi = _fsig(m, tab)
                if use_unif:
                    u = unif[i]
                else:
                    st, u = _xs(st)
                if u < pi:
                    dd = 1.0 - pi
                    tr[i, 0] = 0.0
                    tr[i, 1] = prm[i, 6]
                    tr[i, 11] += 1.0
                    xi = prm[i, 4]
                    act[n_act] = i
                    n_act += 1
                else:
                    dd = -pi
                    tr[i, 0] = vi
                    xi = 0.0
                x[i] = xi
                if do_tr:                                                  # (do_tr False: timing of the forward alone)
                    tr[i, 2] = ld * tr[i, 2] + dd                          # post = s - p
                    tr[i, 3] = ld * tr[i, 3] + xi
                    # likelihood-ratio eligibility of the own spike: dlogit / dlog tau (one step), dlog T (dlogit / dtheta =
                    # -1 / T: its evidence is -zb / T, from the own post trace already kept)
                    tr[i, 6] = ld * tr[i, 6] + dd * it * v_old * prm[i, 1]
                    tr[i, 7] = ld * tr[i, 7] - dd * m
        rng[0] = st
        return n_add + _nb_scatter(act, n_act, crow, col, w, x, cur, N)    # scatter (event-driven)

    @njit(cache=True, fastmath=True)
    def _nb_scatter(act, n_act, crow, col, w, x, cur, N):
        """The emitters' out-rows into the next step's input current. col: targets local to the env (uint16 when
        N <= 65536: fewer bytes per event)."""
        n_add = 0
        for j in range(n_act):
            i = act[j]
            xi = x[i]
            base = (i // N) * N
            for a in range(crow[i], crow[i + 1]):
                cur[base + col[a]] += w[a] * xi
            n_add += crow[i + 1] - crow[i]
        return n_add

    @njit(cache=True)
    def _nb_flush(dop, N, tr):
        """The last step's dopamine into the evidence (end of segment)."""
        for i in range(tr.shape[0]):
            d = dop[i // N]
            tr[i, 4] += d * tr[i, 2]
            tr[i, 9] += d * tr[i, 6]
            tr[i, 10] += d * tr[i, 7]


def _torch_step(k, obs, dop, has_prev, unif=None):
    """Vectorized torch version of _nb_step (same arithmetic; torch RNG). unif: (BN,) uniforms (also the motors'
    normals) for tests."""
    tr, prm, kind, cur, x = k.tr, k.prm, k.kind_t, k.cur_t, k.x_t
    B, N, S, ld = k.B, k.N, k.env.S, k.ld
    BN = B * N
    if unif is None:
        unif, nrm = torch.rand(BN, generator=k.gen), torch.randn(BN, generator=k.gen)
    else:
        nrm = unif
    if has_prev:
        d = dop.repeat_interleave(N)
        tr[:, T_ZB] += d * tr[:, T_LQ]
        tr[:, T_Z:T_Z + 3] += d[:, None] * tr[:, T_Q:T_Q + 3]
    sen, mot, hid, dead = (kind == KIND_SENS), (kind == KIND_MOT), (kind == KIND_HID), (kind == KIND_DEAD)
    n_add = 0
    # sensors
    ps = torch.sigmoid(k.gain * obs.reshape(-1))
    si = k.sidx_t
    ss = (unif[si] < ps).float()
    x[si] = ss
    tr[si, T_LQ] *= ld
    tr[si, T_LP] = ld * tr[si, T_LP] + ss
    tr[si, T_NSPK] += ss
    cur[si] = 0.0
    if ss.any():
        n_add += _torch_scatter(k, si[ss > 0], ss[ss > 0], cur)
    lq, lp = tr[:, T_LQ].clone(), tr[:, T_LP].clone()
    v_old = tr[:, T_V].clone()
    # motors
    c = k.am * v_old + cur + prm[:, P_BIAS]
    nz = prm[:, P_NS] * nrm
    xm = torch.tanh(c + nz)
    # hidden
    ref = hid & (tr[:, T_REFC] > 0)
    run = hid & ~ref
    vi = prm[:, P_LAM] * v_old + cur + prm[:, P_BIAS]
    it = prm[:, P_INVT]
    m = (vi - prm[:, P_THETA]) * it
    pi = torch.sigmoid(m)
    spk = run & (unif < pi)
    dd = spk.float() - pi
    xh = torch.where(spk, prm[:, P_B], 0.0)
    e = torch.stack([torch.zeros_like(dd), dd * it * v_old * prm[:, P_LAMTAU], -dd * m], -1)
    q = tr[:, T_Q:T_Q + 3]
    tr[:, T_Q:T_Q + 3] = torch.where(run[:, None], ld * q + e, torch.where(ref[:, None], ld * q, torch.where(dead[:, None], 0.0, q)))
    tr[:, T_V] = torch.where(mot, c, torch.where(run, torch.where(spk, 0.0, vi), torch.where(ref, 0.0, v_old)))
    tr[:, T_REFC] = torch.where(spk, prm[:, P_REF], torch.where(ref, tr[:, T_REFC] - 1, tr[:, T_REFC]))
    tr[:, T_NSPK] += spk.float()
    post = torch.where(mot, nz, torch.where(run, dd, 0.0))
    xn = torch.where(mot, xm, torch.where(run, xh, 0.0))
    ns = ~sen
    tr[ns, T_LQ] = (ld * lq + post)[ns]
    tr[ns, T_LP] = (ld * lp + xn)[ns]
    x[ns] = xn[ns]
    cur.zero_()
    actv = (ns & (xn != 0)).nonzero().squeeze(1)
    if actv.numel():
        n_add += _torch_scatter(k, actv, x[actv], cur)
    return n_add


def _torch_scatter(k, rows, val, cur):
    lo, n = k.crow_t[rows], k.crow_t[rows + 1] - k.crow_t[rows]
    tot = int(n.sum())
    if tot == 0:
        return 0
    off = torch.arange(tot) - torch.repeat_interleave(torch.cumsum(n, 0) - n, n)
    idx = torch.repeat_interleave(lo, n) + off
    cur.index_add_(0, k.col_t[idx].long() + (torch.repeat_interleave(rows, n) // k.N) * k.N,
                   k.w_t[idx] * torch.repeat_interleave(val, n))
    return tot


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
        self.kind0 = kind.repeat(B).contiguous()
        self.kind_t = self.kind0.clone()
        self.sidx_t = (torch.arange(B)[:, None] * N + torch.arange(env.S)[None]).reshape(-1).contiguous()
        self.hid = torch.zeros(N, dtype=torch.bool)
        self.hid[env.S + env.M:] = True
        self.c = torch.tensor(TUNE_C)
        self.tune_cats = (len(BURSTS), len(REFRAC))
        if self.numba:
            self._warmup()

    def _warmup(self):
        """JIT-compile (or load the cache) outside any timed region."""
        f32 = np.float32
        kind = np.array([0, 1, 2, 3], np.int8)
        prm, tr = np.full((4, 8), 0.5, f32), np.zeros((4, 12), f32)
        _nb_step(np.zeros(1, f32), f32(1.0), 1, 4, kind, prm, tr, np.zeros(4, f32), np.zeros(4, f32), np.zeros(5, np.int64),
                 np.zeros(0, np.uint16), np.zeros(0, f32), np.zeros(4, np.int64), np.ones(1, np.uint64), f32(0.9),
                 np.zeros(1, f32), True, f32(0.5), np.zeros(4, f32), False, SIG_TAB)
        _nb_flush(np.zeros(1, f32), 4, tr)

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
        self.tr = torch.zeros(BN, 12)
        self.prm = torch.zeros(BN, 8)
        self.cur_t = torch.zeros(BN)
        self.x_t = torch.zeros(BN)
        self.act = torch.zeros(BN, dtype=torch.int64)
        self.rng = torch.zeros(1, dtype=torch.int64)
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
        self.lq_obs = torch.zeros(B, N)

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
        self.tr[m.reshape(-1), :T_ZB] = 0.0
        self.tr[m.reshape(-1), T_Q:T_Q + 3] = 0.0
        self.tune_acc[m] = 0.0

    def kill(self, dead):
        self.tune_acc = torch.where(dead[..., None], 0.0, self.tune_acc)
        self.tr[dead.reshape(-1), T_V:T_REFC + 1] = 0.0

    # ------------------------------------------------------------------ one segment
    def begin_segment(self, env, crow, col, w, bias, alive, lq, lp, trace_reset: bool):
        """Per segment: the out-row CSR (by owner) of the existing axons, per-HN constants (prm), own traces in."""
        self.crow_t = crow.contiguous()
        self.col_t = (col % self.N).to(torch.int32).contiguous()          # targets local to their env (same env as the owner)
        self.col_np = self.col_t.numpy().astype(np.uint16) if self.N <= 65536 else self.col_t.numpy()
        self.w_t = w.contiguous().float()
        lt = torch.exp(-self.ltau).reshape(-1)
        lam = torch.exp(-lt)
        self.prm = torch.stack([lam, lam * lt, self.theta.reshape(-1), torch.exp(-self.lT).reshape(-1),
                                torch.tensor(BURSTS)[self.bi].reshape(-1), bias.reshape(-1).float(),
                                torch.tensor(REFRAC, dtype=torch.float32)[self.ri].reshape(-1),
                                env.noise_scale[None].expand(self.B, -1).reshape(-1)], -1).contiguous()
        self.kind_t = torch.where(alive.reshape(-1) | (self.kind0 == KIND_SENS), self.kind0, KIND_DEAD).contiguous()
        self.ld = float(env.cfg.local_trace_decay or env.cfg.trace_decay)
        tr = self.tr
        tr[:, T_LQ], tr[:, T_LP] = lq, lp
        tr[:, T_ZB] = 0.0
        tr[:, T_Z:T_Z + 3] = 0.0
        tr[:, T_NSPK] = 0.0
        if trace_reset:
            tr[:, T_Q:T_Q + 3] = 0.0
        self.dop_prev = torch.zeros(self.B)
        self.has_prev = False
        self.n_spk_seg = 0.0
        self.n_add_seg = 0.0
        self.rng[0] = int(torch.randint(1, 2 ** 62, (1,), generator=self.gen))
        if self.numba:
            self._nb = dict(kind=self.kind_t.numpy(), prm=self.prm.numpy(), tr=tr.numpy(), cur=self.cur_t.numpy(),
                            x=self.x_t.numpy(), crow=self.crow_t.numpy(), col=self.col_np, w=self.w_t.numpy(),
                            act=self.act.numpy(), rng=self.rng.numpy().view(np.uint64), unif=self.unif_t.numpy())
            k = self._nb
            self._dop_np = np.zeros(self.B, np.float32)
            self._pre = (np.float32(self.gain), self.env.S, self.N, k["kind"], k["prm"], k["tr"], k["cur"], k["x"], k["crow"],
                         k["col"], k["w"], k["act"], k["rng"], np.float32(self.ld), self._dop_np)
            self._post = (np.float32(self.am), k["unif"], False, SIG_TAB)

    def forward(self, obs):
        """One control step (and the last step's dopamine into the traces): x (B, N) (sensors / hidden: spikes x b,
        motors: u), a fresh tensor."""
        if self.numba:                                                     # (pre-bound arguments: little call overhead)
            n_add = _nb_step(obs.numpy().reshape(-1), *self._pre, self.has_prev, *self._post)
            self.n_add_seg += n_add
            return torch.from_numpy(self._nb["x"].copy()).view(self.B, self.N)
        n_add = _torch_step(self, obs, self.dop_prev, self.has_prev)
        self.n_add_seg += n_add
        return self.x_t.view(self.B, self.N).clone()

    def set_dop(self, dop):
        """This step's dopamine (used by the next step's pass, or by flush)."""
        self.dop_prev = dop.float().contiguous()
        if self.numba:
            self._dop_np[:] = self.dop_prev.numpy()
        self.has_prev = True

    def lp(self):
        return self.tr[:, T_LP].clone()

    def dlq(self, dop):
        return dop.repeat_interleave(self.N) * self.tr[:, T_LQ]

    def flush(self, env, zb_acc):
        """End of segment: the last dopamine into the evidence; own traces out (env.lq, env.lp); zb_acc += zb."""
        if self.has_prev:
            if self.numba:
                _nb_flush(self._dop_np, self.N, self._nb["tr"])
            else:
                d = self.dop_prev.repeat_interleave(self.N)
                self.tr[:, T_ZB] += d * self.tr[:, T_LQ]
                self.tr[:, T_Z:T_Z + 3] += d[:, None] * self.tr[:, T_Q:T_Q + 3]
        self.has_prev = False
        env.lq, env.lp = self.tr[:, T_LQ].clone(), self.tr[:, T_LP].clone()
        self.lq_obs = env.lq.view(self.B, self.N)
        zb_acc += self.tr[:, T_ZB]

    def end_segment(self, env, live, src_live, w_live, zn_live, seg):
        """Once per segment: own rate, input burst fraction (observed), TUNE pay (added to own credit). O(N + A)."""
        B, N = self.B, self.N
        nf = self.tr[:, T_NSPK].clone()
        cnt = nf.view(B, N)
        self.n_spk_seg = float(cnt[:, self.hid].sum())
        self.rate = self.rate + 0.05 * (cnt / seg - self.rate)
        self.n_seg = getattr(self, "n_seg", 0) + 1
        self.burst_ops = 0
        if self.n_seg % BURST_EVERY == 1:                                  # input burst fraction: a slow observation
            bf = (self.prm[:, P_B] > 1).float() * nf
            dst_live = self.col_t.long() + (src_live // N) * N             # events received / burst events received
            ev = torch.zeros(B * N).index_add_(0, dst_live, nf[src_live])
            eb = torch.zeros(B * N).index_add_(0, dst_live, bf[src_live])
            self.burst_in = (eb / ev.clamp(min=1)).view(B, N)
            self.burst_ops = 5 * src_live.numel()
        zb_ = torch.zeros(B * N).index_add_(0, src_live, w_live * zn_live).view(B, N)   # sum over own axons of w zn
        zt = -self.prm[:, P_INVT] * self.tr[:, T_ZB]                       # theta: dlogit / dtheta = -1 / T
        z = torch.cat([zt.view(B, N, 1), self.tr[:, T_Z + 1:T_Z + 3].view(B, N, 2), zb_[..., None]], -1)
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
        lq = self.lq_obs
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
