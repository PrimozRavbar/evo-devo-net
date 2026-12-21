"""Metabolic stochastic-spiking hyper-neurons (neuron = "spike"; cheetah.py calls SpikeNet.segment for each segment).

Per control step (fixed dynamics of the neuron; nothing here changes a weight or a parameter):
* sensors: s ~ Bernoulli(sigmoid(spike_sensor_gain * obs)) (obs: the squashed observation in [-1, 1]);
* hidden HNs: v <- lambda v + I + bias, I = sum over spiking presyn of w * b_pre; p = sigmoid((v - theta) / T);
  s ~ Bernoulli(p); on a spike v <- 0 and the HN is refractory (s = 0, v held at 0) for r steps;
* motors: c <- a c + I + bias (a = exp(-1 / spike_motor_tau)), u = tanh(c + motor_noise eps) (continuous; their
  out-axons carry u every step).
The neuron pass is the only per-step O(N) work. Everything else is event-driven:
* forward: only the emitters' (spikers', the 12 motors') out-rows are scattered, straight from the slot table
  (W, candidate index; no per-segment CSR build);
* own traces: S = spike trace (lp = b S is the own pre trace), updated only on own spikes with lazy decay
  (S *= l^(t - t_last)); the own post trace is lq = S - rbar c(t) (rbar: own rate, held for the segment; c(t): the
  closed-form trace of a constant). Motors (12) keep dense traces of u and of their injected noise;
* bias evidence zb = sum_t dop_t lq_t, exact and event-driven: on each own spike S l^(-t_last) (Q(t) - Q(t_last)) is
  added, Q(t) = sum_{u<t} dop_u l^u a per-env prefix (O(B) per step); - rbar sum_t dop_t c(t) once at the end;
* synapse statistic z_k = sum over sampled steps of dop lp_own lq_target: only for the scored agents (those whose
  edits or TUNE are scored by this segment), on their own axons only (O(their axons) per sample);
* credit, normalisation, observed evidence (z_obs), TUNE pay: the scored agents' rows only.

Per-HN parameters theta, log tau, log T, burst b in {1, 2, 4}, refractory r in {1, 2, 4} change ONLY by the agent's
op TUNE (3-d Gaussian steps; categorical b and r). TUNE pay (fixed game rule): own theta step x (-zb / T) (the
likelihood-ratio evidence dlogit/dtheta = -1/T) + own log2 b step x sum over own axons of w zn, each scaled by its
running size. log tau, log T and r steps are not paid directly. Nothing passes between neurons.
Spike-count wake (spike_wake = n > 0): an agent decides after n own spikes, on a dopamine surprise (with prob.
wake_dop), or after spike_wake_max segments without a decision (motors: the last two only).
Needs numba (pip install numba).
"""
from __future__ import annotations

import math
import time

import numpy as np
import torch

try:                                                                       # needed for neuron = "spike"
    from numba import njit
    HAVE_NUMBA = True
except Exception:                                                          # pragma: no cover
    HAVE_NUMBA = False

BURSTS = (1.0, 2.0, 4.0)
REFRAC = (1, 2, 4)
TUNE_C = (0.2, 0.2, 0.2)                                                   # TUNE step sizes: dtheta, dlog tau, dlog T
THETA_R, LTAU_R, LT_R = (-1.0, 5.0), (0.0, math.log(20.0)), (math.log(0.05), math.log(2.0))
KIND_SENS, KIND_MOT, KIND_HID, KIND_DEAD = 0, 1, 2, 3
BURST_EVERY = 10                                                           # segments between input burst fraction updates
# per-place state (float32): v, refractory count, S (spike trace at t_last; motors: trace of u), t_last, own spikes this
# segment, zb accumulator, motors' noise trace
S_V, S_REF, S_S, S_TL, S_N, S_A, S_MQ = range(7)
# per-segment constants: lambda, -, theta, 1/T, b, bias, r, own noise scale
P_LAM, P_LAMTAU, P_THETA, P_INVT, P_B, P_BIAS, P_REF, P_NS = range(8)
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

    @njit(cache=True, fastmath=True, inline="always")
    def _event(st, i, t, qt, Qb, ldp, ldi):
        """Own spike at step t: the zb accumulator gets the decayed trace's dopamine sum since t_last; S jumps."""
        tl = int(st[i, 3])
        sv = st[i, 2]
        st[i, 5] += sv * ldi[tl] * (qt - Qb[tl])
        st[i, 2] = sv * ldp[t - tl] + np.float32(1.0)
        st[i, 3] = t
        st[i, 4] += np.float32(1.0)

    @njit(cache=True, fastmath=True)
    def _nb_scatter_row(i, xi, base, K, W, nb, cur):
        """One emitter's out-row from its slot table (branch-free: an empty slot has w = 0 and adds 0)."""
        row = i * K
        for k in range(K):
            cur[base + nb[row + k]] += W[row + k] * xi
        return K

    @njit(cache=True, fastmath=True)
    def _nb_step(obs, gain, S, N, K, t, kind, prm, st, cur, x, W, nb, act, rng, ldp, ldi, Qp, dop, has_prev, ld, am,
                 unif, use_unif, tab):
        """One control step: one pass over the places (sensors spike and scatter now; motors; hidden LIF with own
        events), then the emitters' rows scattered for the next step. Returns (scatter adds, slots scanned, events)."""
        n_add = 0
        n_scan = 0
        n_ev = 0
        n_act = 0
        B = kind.shape[0] // N
        rs = rng[0]
        for b in range(B):
            d = dop[b] if has_prev else np.float32(0.0)
            Qb = Qp[b]
            qt = Qb[t]
            for i in range(b * N, (b + 1) * N):
                kd = kind[i]
                if kd == 2:                                                # hidden: stochastic LIF
                    if st[i, 1] > 0.0:
                        st[i, 1] -= 1.0
                        st[i, 0] = 0.0
                        x[i] = 0.0
                        cur[i] = 0.0
                        continue
                    vi = prm[i, 0] * st[i, 0] + cur[i] + prm[i, 5]
                    cur[i] = 0.0
                    pi = _fsig((vi - prm[i, 2]) * prm[i, 3], tab)
                    if use_unif:
                        u = unif[i]
                    else:
                        rs, u = _xs(rs)
                    if u < pi:
                        st[i, 0] = 0.0
                        st[i, 1] = prm[i, 6]
                        _event(st, i, t, qt, Qb, ldp, ldi)
                        n_ev += 1
                        x[i] = prm[i, 4]
                        act[n_act] = i
                        n_act += 1
                    else:
                        st[i, 0] = vi
                        x[i] = 0.0
                elif kd == 0:                                              # sensor: Bernoulli, scattered now
                    pk = _fsig(gain * obs[b * S + i - b * N], tab)
                    if use_unif:
                        u = unif[i]
                    else:
                        rs, u = _xs(rs)
                    cur[i] = 0.0
                    if u < pk:
                        x[i] = 1.0
                        _event(st, i, t, qt, Qb, ldp, ldi)
                        n_ev += 1
                        n_add += _nb_scatter_row(i, np.float32(1.0), b * N, K, W, nb, cur)
                        n_scan += K
                    else:
                        x[i] = 0.0
                elif kd == 1:                                              # motor: leaky-filtered current, continuous
                    if has_prev:
                        st[i, 5] += d * st[i, 6]
                    c = am * st[i, 0] + cur[i] + prm[i, 5]
                    st[i, 0] = c
                    cur[i] = 0.0
                    if use_unif:
                        g = unif[i]
                    else:
                        rs, u1 = _xs(rs)
                        rs, u2 = _xs(rs)
                        g = math.sqrt(-2.0 * math.log(1.0 - u1)) * math.cos(6.283185307179586 * u2)
                    nz = prm[i, 7] * g
                    xi = math.tanh(c + nz)
                    x[i] = xi
                    st[i, 6] = ld * st[i, 6] + nz
                    st[i, 2] = ld * st[i, 2] + xi
                    act[n_act] = i
                    n_act += 1
                else:                                                      # dead place
                    x[i] = 0.0
                    cur[i] = 0.0
        rng[0] = rs
        for j in range(n_act):                                             # scatter (event-driven, for the next step)
            i = act[j]
            n_add += _nb_scatter_row(i, x[i], (i // N) * N, K, W, nb, cur)
            n_scan += K
        return n_add, n_scan, n_ev

    @njit(cache=True, fastmath=True)
    def _nb_flush(N, seg, kind, st, ldi, Qp, dop, has_prev):
        """End of segment: the zb accumulators get the dopamine since each own last spike (motors: the last step)."""
        for i in range(kind.shape[0]):
            b = i // N
            kd = kind[i]
            if kd == 1:
                if has_prev:
                    st[i, 5] += dop[b] * st[i, 6]
            elif kd != 3:
                tl = int(st[i, 3])
                st[i, 5] += st[i, 2] * ldi[tl] * (Qp[b, seg] - Qp[b, tl])


    @njit(cache=True, fastmath=True)
    def _nb_post(t, d, Qp, ldp, Cacc, c, dop, samp, zr, rows, kr, jfl, kj, st, bval, rbar, K):
        """After step t's dopamine d (B,): the prefix Qp and the C sum, and (on sample steps) the scored agents'
        synapse statistic d * own pre trace * target post trace, all lazy (O(B) + O(scored axons))."""
        B = d.shape[0]
        for b in range(B):
            Qp[b, t + 1] = Qp[b, t] + d[b] * ldp[t]
            Cacc[b] += d[b] * c
            dop[b] = d[b]
        if samp:
            N = st.shape[0] // B
            for r in range(rows.shape[0]):
                i = rows[r]
                if kr[r] == 1:
                    lp = st[i, 2]
                else:
                    lp = bval[i] * st[i, 2] * ldp[max(t - int(st[i, 3]), 0)]
                f = d[i // N] * lp
                if f == 0.0:
                    continue
                for k in range(K):
                    j = jfl[r * K + k]
                    kd = kj[r * K + k]
                    if kd == 1:
                        lq = st[j, 6]
                    elif kd == 0:
                        lq = np.float32(0.0)
                    else:
                        lq = st[j, 2] * ldp[max(t - int(st[j, 3]), 0)] - rbar[j] * c
                    zr[r, k] += f * lq

    @njit(cache=True)
    def _nb_out_price(p, order, crow, E, K):
        """Each priced target's price added to the owners of its existing incoming axons (unpriced targets: skipped)."""
        out = np.zeros(p.shape[0], np.float32)
        for t in range(p.shape[0]):
            pt = p[t]
            if pt == 0.0:
                continue
            for q in range(crow[t], crow[t + 1]):
                sl = order[q]
                if E[sl]:
                    out[sl // K] += pt
        return out


class SpikeNet:
    """State and kernels of the spiking HNs of one CheetahEnv (B envs x N places, flat B*N)."""

    def __init__(self, env):
        if not HAVE_NUMBA:
            raise ImportError("neuron spike needs numba (pip install numba)")
        cfg, B, N = env.cfg, env.B, env.N
        self.env, self.B, self.N = env, B, N
        self.gain = cfg.spike_sensor_gain
        self.am = math.exp(-1.0 / cfg.spike_motor_tau)
        kind = torch.full((N,), KIND_HID, dtype=torch.int8)
        kind[:env.S] = KIND_SENS
        kind[env.out_slice] = KIND_MOT
        self.kind0 = kind.repeat(B).contiguous()
        self.hid = torch.zeros(N, dtype=torch.bool)
        self.hid[env.S + env.M:] = True
        self.c = torch.tensor(TUNE_C)
        self.tune_cats = (len(BURSTS), len(REFRAC))
        self._nbr_key = None
        self._warmup()

    def _warmup(self):
        """JIT-compile (or load the cache) outside any timed region."""
        f32 = np.float32
        kind = np.array([0, 1, 2, 3], np.int8)
        st, prm = np.zeros((4, 7), f32), np.full((4, 8), 0.5, f32)
        ldp = np.ones(4, f32)
        Qp = np.zeros((1, 4), f32)
        _nb_step(np.zeros(1, f32), f32(1.0), 1, 4, 2, 0, kind, prm, st, np.zeros(4, f32), np.zeros(4, f32), np.zeros(8, f32),
                 np.zeros(8, np.uint16), np.zeros(4, np.int64), np.ones(1, np.uint64), ldp, ldp, Qp, np.zeros(1, f32), True,
                 f32(0.9), f32(0.5), np.zeros(4, f32), False, SIG_TAB)
        _nb_flush(4, 2, kind, st, ldp, Qp, np.zeros(1, f32), True)
        i64 = np.zeros(1, np.int64)
        _nb_post(0, np.zeros(1, f32), Qp, ldp, np.zeros(1, f32), f32(1.0), np.zeros(1, f32), True, np.zeros((1, 2), f32),
                 i64, np.zeros(1, np.int8), np.zeros(2, np.int64), np.zeros(2, np.int8), st, np.ones(4, f32),
                 np.zeros(4, f32), 2)
        _nb_out_price(np.zeros(2, f32), np.zeros(4, np.int64), np.zeros(3, np.int64), np.zeros(4, np.bool_), 2)

    # ------------------------------------------------------------------ state
    def init_state(self, gen):
        """A new net: per-HN parameters drawn so the net is active (rho ~ 2-8 %), membrane state at rest."""
        env, B, N = self.env, self.B, self.N
        BN = B * N
        self.gen = gen
        self.theta = torch.zeros(B, N)
        self.ltau = torch.zeros(B, N)
        self.lT = torch.zeros(B, N)
        self.bi = torch.zeros(B, N, dtype=torch.long)
        self.ri = torch.zeros(B, N, dtype=torch.long)
        self._fresh(torch.ones(B, N, dtype=torch.bool))
        self.st = torch.zeros(BN, 7)
        self.cur_t = torch.zeros(BN)
        self.x_t = torch.zeros(BN)
        self.act = torch.zeros(BN, dtype=torch.int64)
        self.rng = torch.zeros(1, dtype=torch.int64)
        self.unif_t = torch.zeros(1)
        self.rate = torch.full((B, N), 0.05)                               # own spikes per step, slow average (observed)
        self.burst_in = torch.zeros(B, N)                                  # fraction of own input events from bursts
        self.lq_obs = torch.zeros(B, N)                                    # own post trace at the segment's end (observed)
        self.z_sq = torch.full((B, N, 2), 1e-8)                            # running size of own TUNE evidence (theta, b)
        self.tune_acc = torch.zeros(B, N, 4)                               # own TUNE steps to score (theta, ltau, lT, log2 b)
        self.tune_ema = torch.zeros(B, N)
        self.sdW = torch.zeros(B, N, env.K)                                # own edits since the last segment (rows only)
        self.sdb = torch.zeros(B, N)
        self.scored = torch.zeros(B, N, dtype=torch.bool)                  # edited / tuned since the last segment
        self.znf = torch.zeros(B, N, env.K)                                # own axons' last scaled evidence (observed)
        self.since = torch.zeros(B, N)                                     # own spikes since the last decision (wake)
        self.idle = torch.zeros(B, N)                                      # segments since the last decision (wake)
        self.n_tune = 0
        self.n_seg = 0
        self.n_spk_seg = 0.0
        self._wk = None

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
        self.st[f] = 0.0
        self.tune_acc[m] = 0.0
        self.sdW[m] = 0.0
        self.sdb[m] = 0.0
        self.scored[m] = False

    def kill(self, dead):
        self.tune_acc = torch.where(dead[..., None], 0.0, self.tune_acc)
        self.st[dead.reshape(-1)] = 0.0
        self.scored = self.scored & ~dead

    # ------------------------------------------------------------------ the agents' edits (rows only)
    def pre_step(self, env, op):
        """Before the decisions are applied: the SET_B deciders' biases (their rows only)."""
        from .env import OP_SET_B
        self._brow = (op == OP_SET_B).nonzero(as_tuple=True)
        self._b0 = env.bias[self._brow].clone()

    def post_edit(self, env, op, W_before):
        """After the decisions are applied (before the segment): own edits of the weight / bias deciders, their rows
        only (O(deciders x K)); they will be scored by the coming segment's evidence."""
        from .env import OP_EDIT, OP_PRUNE, OP_SET_W
        bw, iw = ((op == OP_SET_W) | (op == OP_PRUNE) | (op == OP_EDIT)).nonzero(as_tuple=True)
        if bw.numel():
            self.sdW[bw, iw] += env.W[bw, iw] - W_before[bw, iw]
            self.scored[bw, iw] = True
        bb, ib = getattr(self, "_brow", (bw[:0], iw[:0]))
        if bb.numel():
            self.sdb[bb, ib] += env.bias[bb, ib] - self._b0
            self.scored[bb, ib] = True
        self._brow = (bw[:0], iw[:0])
        self.n_rows_edit = bw.numel() + bb.numel()

    def _layout(self, env):
        if self._nbr_key is not env.nbr:                                   # candidates changed (new layout)
            self.nb_np = (env.nbr.reshape(-1) % self.N).to(torch.int32).numpy().astype(
                np.uint16 if self.N <= 65536 else np.int32)
            self._nbr_key = env.nbr

    # ------------------------------------------------------------------ one segment
    def segment(self, env, final=False, rewards=True):
        """Run the body seg control steps on the current net; set G, own credit (scored agents), features."""
        from .cheetah import CTRL_COST
        cfg, B, N, S, M, K, seg = env.cfg, self.B, self.N, env.S, env.M, env.K, env.seg
        tm = env.tm if cfg.timing else None
        clk = time.perf_counter
        if env.t == 0 and env.age == 0:
            env._hebb_init()
        env._local_init_check()
        BN = B * N
        t_set = clk()
        self._layout(env)
        lt = torch.exp(-self.ltau).reshape(-1)
        lam = torch.exp(-lt)
        bval = torch.tensor(BURSTS)[self.bi].reshape(-1)
        prm = torch.stack([lam, lam * lt, self.theta.reshape(-1), torch.exp(-self.lT).reshape(-1), bval,
                           env.bias.reshape(-1).float(), torch.tensor(REFRAC, dtype=torch.float32)[self.ri].reshape(-1),
                           env.noise_scale[None].expand(B, -1).reshape(-1)], -1).contiguous()
        kind = torch.where(env.alive.reshape(-1) | (self.kind0 == KIND_SENS), self.kind0, KIND_DEAD).contiguous()
        ld = float(cfg.local_trace_decay or cfg.trace_decay)
        ar = torch.arange(seg + 2, dtype=torch.float64)
        ldp, ldi = (ld ** ar).float(), (ld ** -ar).float()
        st = self.st
        mot = kind == KIND_MOT
        if cfg.local_trace_reset:                                          # fresh, independent evidence each segment
            st[:, S_S] = 0.0
            st[:, S_MQ] = 0.0
        else:                                                              # carry the traces: S at the new t = 0
            st[:, S_S] = torch.where(mot, st[:, S_S], st[:, S_S] * ldp[(seg - st[:, S_TL]).long().clamp(0, seg + 1)])
        st[:, S_TL] = 0.0
        st[:, S_N] = 0.0
        st[:, S_A] = 0.0
        cfun = (1 - ldp[1:seg + 1]) / (1 - ld) if cfg.local_trace_reset else torch.full((seg,), 1.0 / (1 - ld))
        Qp = torch.zeros(B, seg + 1)
        Cacc = torch.zeros(B)
        rbar = self.rate.reshape(-1).clone()
        rb, ri = self.scored.nonzero(as_tuple=True)                        # the scored agents' own axons
        n = rb.numel()
        if n:
            rows = rb * N + ri
            Er = env.E[rb, ri]
            jfl = (rb[:, None] * N + env.nbr[rb, ri]).reshape(-1)
            zr = torch.zeros(n, K)
            kr, kj = kind[rows], kind[jfl]
        ks = min(cfg.corr_samples, seg)
        snap_at = set(torch.linspace(0, seg - 1, ks).long().tolist())
        snaps, us, rs = [], [], []
        W_np = env.W.reshape(-1).contiguous().numpy()
        k_np = dict(kind=kind.numpy(), prm=prm.numpy(), st=st.numpy(), cur=self.cur_t.numpy(), x=self.x_t.numpy(),
                    act=self.act.numpy(), rng=self.rng.numpy().view(np.uint64), ldp=ldp.numpy(), ldi=ldi.numpy(),
                    Qp=Qp.numpy(), unif=self.unif_t.numpy())
        self.rng[0] = int(torch.randint(1, 2 ** 62, (1,), generator=self.gen))
        Cacc_np, cfun_np, rbar_np, bval_np = Cacc.numpy(), cfun.numpy(), rbar.numpy(), bval.float().contiguous().numpy()
        if n:
            zr_np, rows_np, kr_np, jfl_np, kj_np = (zr.numpy(), rows.numpy(), kr.numpy(), jfl.contiguous().numpy(),
                                                    kj.contiguous().numpy())
        else:
            zr_np = np.zeros((1, K), np.float32)
            rows_np, jfl_np = np.zeros(0, np.int64), np.zeros(0, np.int64)
            kr_np, kj_np = np.zeros(0, np.int8), np.zeros(0, np.int8)
        dop_np = np.zeros(B, np.float32)
        has_prev = False
        n_add = n_scan = n_ev = 0
        n_samp = 0
        tw = {"fwd": 0.0, "body": 0.0, "hebb": clk() - t_set}
        for t in range(seg):
            ta = clk()
            s = env._s_next if getattr(env, "_s_next", None) is not None else env._obs()
            a_, sc_, ev_ = _nb_step(s.numpy().reshape(-1), np.float32(self.gain), S, N, K, t, k_np["kind"], k_np["prm"],
                                    k_np["st"], k_np["cur"], k_np["x"], W_np, self.nb_np, k_np["act"], k_np["rng"],
                                    k_np["ldp"], k_np["ldi"], k_np["Qp"], dop_np, has_prev, np.float32(ld),
                                    np.float32(self.am), k_np["unif"], False, SIG_TAB)
            n_add += a_; n_scan += sc_; n_ev += ev_
            x = self.x_t.view(B, N)
            u = x[:, env.out_slice].clone()
            tb = clk()
            r = env._act(u)
            if env.r_base is None:
                env.r_base = r.clone()
            env._s_next = env._obs()
            dop = env._dopamine(s, r)
            tc = clk()
            samp = bool(n) and t % cfg.local_stride == 0                   # synapse statistic: scored agents' axons only
            _nb_post(t, dop.float().numpy(), k_np["Qp"], k_np["ldp"], Cacc_np, np.float32(cfun_np[t]), dop_np, samp,
                     zr_np, rows_np, kr_np, jfl_np, kj_np, k_np["st"], bval_np, rbar_np, K)
            has_prev = True
            n_samp += samp
            if t in snap_at:
                snaps.append(x.clone())
            us.append(u), rs.append(r)
            td = clk()
            tw["fwd"] += tb - ta; tw["body"] += tc - tb; tw["hebb"] += td - tc
        te = clk()
        _nb_flush(N, seg, k_np["kind"], k_np["st"], k_np["ldi"], k_np["Qp"], dop_np, has_prev)
        cnt = st[:, S_N].view(B, N).clone()
        self.n_spk_seg = float(cnt[:, self.hid].sum())
        nonmot = (~mot).float()
        zb = (st[:, S_A] - nonmot * rbar * Cacc.repeat_interleave(N)).view(B, N)
        # own post trace at the end (observed), own rate
        tlast = st[:, S_TL].long()
        self.lq_obs = torch.where(mot, st[:, S_MQ], st[:, S_S] * ldp[(seg - 1 - tlast).clamp(min=0)] - rbar * cfun[-1]).view(B, N)
        self.rate = self.rate + 0.05 * (cnt / seg - self.rate)
        self.since += cnt
        self.idle += 1
        tf = clk()
        # ---- credit: the scored agents only
        credit = torch.zeros(B, N)
        n_tu = 0
        if n:
            z = zr * Er
            cntk = Er.sum(-1).clamp(min=1).float()
            rms = ((z * z).sum(-1) / cntk).sqrt()
            zn = z / (rms[:, None] + 1e-12)
            scale = cfg.w_delta * cfg.w_max if cfg.w_delta > 0 else 1.0
            zbr = zb[rb, ri]
            zsq = env.zb_sq[rb, ri]
            zsq = zsq + cfg.earn_rate * (zbr * zbr - zsq)
            env.zb_sq[rb, ri] = zsq
            zbn = zbr / (zsq.sqrt() + 1e-12)
            dW, db = self.sdW[rb, ri], self.sdb[rb, ri]
            cr = (dW * zn).sum(-1) / scale + db * zbn / scale
            if cfg.edit_cost > 0:
                cr = cr - cfg.edit_cost * (dW.abs().sum(-1) + db.abs()) / scale
            cr = cr / seg
            # TUNE pay (fixed game rule): own theta step x (-zb / T), own log2 b step x sum over own axons of w zn
            ta_ = self.tune_acc[rb, ri]
            tu = (ta_.abs().sum(-1) > 0)
            n_tu = int(tu.sum())
            if n_tu:
                zt = torch.stack([-prm[rows, P_INVT] * zbr, (env.W[rb, ri] * zn).sum(-1)], -1)
                zq = self.z_sq[rb, ri]
                zq = torch.where(tu[:, None], zq + cfg.earn_rate * (zt * zt - zq), zq)
                self.z_sq[rb, ri] = zq
                ztn = zt / (zq.sqrt() + 1e-12)
                pay = (ta_[:, 0] * ztn[:, 0] + ta_[:, 3] * ztn[:, 1]) * self.hid[ri].float() * tu.float() / seg
                self.tune_ema[rb, ri] = torch.where(tu, self.tune_ema[rb, ri] + cfg.earn_rate * (pay - self.tune_ema[rb, ri]),
                                                    self.tune_ema[rb, ri])
                cr = cr + pay
            credit[rb, ri] = cr
            a = env.z_obs[rb, ri]                                          # what each scored agent observes of its axons
            if n > 1:
                aa, bb_ = a[Er], zn[Er]
                env.zcorr = float(((aa - aa.mean()) * (bb_ - bb_.mean())).mean() / (aa.std() * bb_.std() + 1e-12))
            env.z_obs[rb, ri] = (a + cfg.earn_rate * (zn - a)) * Er
            self.znf[rb, ri] = zn
            zo = env.zb_obs[rb, ri]
            env.zb_obs[rb, ri] = zo + cfg.earn_rate * (zbn - zo)
            self.sdW[rb, ri] = 0.0
            self.sdb[rb, ri] = 0.0
            self.tune_acc[rb, ri] = 0.0
            self.scored[rb, ri] = False
        env.credit = credit
        env.credit_dop = credit
        env.earn_avg, env.earn_avg_d, env.own_avg_d = env.z_obs, self.znf, env.zb_obs
        tg = clk()
        # ---- input burst fraction (slow observation)
        self.n_seg += 1
        burst_ops = 0
        if self.n_seg % BURST_EVERY == 1:
            nf = st[:, S_N]
            Ef = (env.W.reshape(-1) != 0)
            src_n = nf.view(B, N, 1).expand(B, N, K).reshape(-1)
            src_b = (src_n * (bval.view(B, N, 1).expand(B, N, K).reshape(-1) > 1).float())
            ev = torch.zeros(BN).index_add_(0, env.dst, src_n * Ef)
            eb = torch.zeros(BN).index_add_(0, env.dst, src_b * Ef)
            self.burst_in = (eb / ev.clamp(min=1)).view(B, N)
            burst_ops = 6 * BN * K
        th = clk()
        # ---- the body's results, costs, G, flows (the cheetah tail, for this neuron model)
        env.x = self.x_t.view(B, N).clone()
        u, r = torch.stack(us), torch.stack(rs)
        env.score = r.mean(0)
        env.found = (r + CTRL_COST * u.pow(2).sum(-1)).mean(0)
        env.u_rms = u.pow(2).mean((0, 2)).sqrt()
        cost = env.own_cost()
        if cfg.upkeep > 0:
            cost = cost + cfg.upkeep * (env.alive & env.hidden)
        env.cost = cost
        env.G = env.score - cost.sum(-1)
        env.phi_G = env.phi_G + env.G
        env.phi_own = env.phi_own + env.credit - env.cost
        if cfg.upkeep > 0 and rewards:
            env.bank = torch.where(env.alive & env.hidden, env.bank + seg * (env.credit - env.cost), 0.0)
            env._life()
        if env.ep_n == 0:
            env._first_G = env.G
        env.ep_sum, env.ep_ret, env.ep_n = env.ep_sum + env.G, env.ep_ret + r.sum(0), env.ep_n + 1
        env.body_ctr += seg
        if cfg.continuous and env.body_ctr >= cfg.body_steps:             # the body's episode ends; the net lives on
            env.done_rets.append(env.ep_ret.clone())
            if env.csc:
                env.csc_done.s += env.csc_cur.s
                env.csc_done.n += env.csc_cur.n
            env._new_bodies()
        ti = clk()
        # ---- activity features from own spike counts (hidden, sensors) and the motors' torques; 4 snapshots for corr
        m_ = cnt / seg
        bv = bval.view(B, N)
        am_ = bv * m_
        as_ = bv * (m_ * (1 - m_)).clamp(min=0).sqrt()
        am_[:, env.out_slice] = u.mean(0)
        as_[:, env.out_slice] = u.std(0)
        env.act_mean, env.act_std = am_, as_
        zz = torch.stack(snaps, -1)
        env.act_z = (zz - zz.mean(-1, keepdim=True)) / (zz.std(-1, keepdim=True) + 1e-4)
        env.gW = env.gb = None
        tj = clk()
        if tm is not None:
            oc = env.op_count
            tm["fwd"] += tw["fwd"]
            tm["body_dop"] += tw["body"]
            tm["hebb"] += tw["hebb"] + (tf - te)
            tm["credit"] += (tg - tf) + (ti - th)
            tm["ext"] += th - tg
            tm["corr"] += tj - ti
            oc["fwd"] += seg * (12 * B * (N - S) + 6 * B * S) + 2 * n_add   # neuron pass, scatter (K slots per emitter)
            outdeg, _ = env.degrees()
            oc["fwd_rate"] += seg * (2 * float(outdeg.sum()) + 3 * BN)           # the rate forward on the same wiring
            oc["hebb"] += 12 * n_ev + seg * (8 * B * M + 6 * B) + 10 * BN + n_samp * n * K * 12   # events, motors, flush, samples
            oc["credit"] += 16 * n * K + 40 * n + 12 * BN                  # scored rows; zb, rate, lq obs
            oc["corr"] += ks * BN * 7 + 10 * BN
            oc["ext"] += burst_ops + 6 * n_tu * K + 30 * n_tu
            self.ops_seg = dict(n_add=n_add, n_scan=n_scan, n_ev=n_ev, n_scored=n)

    def _lp(self, rows, kr, t, bval, ldp):
        """Own pre trace of the scored agents at step t (lazy): b S l^(t - t_last); motors: trace of u."""
        st = self.st[rows]
        lazy = bval[rows] * st[:, S_S] * ldp[(t - st[:, S_TL]).long().clamp(min=0)]
        return torch.where(kr == KIND_MOT, st[:, S_S], lazy)

    def _lq(self, j, kj, t, rbar, c, ldp):
        """Targets' post trace at step t (lazy): S l^(t - t_last) - rbar c(t); motors: their noise trace; sensors: 0."""
        st = self.st[j]
        lazy = st[:, S_S] * ldp[(t - st[:, S_TL]).long().clamp(min=0)] - rbar[j] * c
        return torch.where(kj == KIND_MOT, st[:, S_MQ], torch.where(kj == KIND_SENS, 0.0, lazy))

    def out_price(self, env, p):
        """(B,N) the game's axon fee: each priced target's price added to the senders of its existing incoming axons
        (only the priced targets' candidate slots are read; the slots-by-target index is built once per candidate set)."""
        BN, K = self.B * self.N, env.K
        if getattr(self, "_bt_key", None) is not env.dst:
            order = torch.argsort(env.dst, stable=True)
            crow = torch.zeros(BN + 1, dtype=torch.int64)
            crow[1:] = torch.cumsum(torch.bincount(env.dst, minlength=BN), 0)
            self._bt, self._bt_key = (order, crow), env.dst
        order, crow = self._bt
        pf = p.reshape(-1).float().contiguous().numpy()
        out = _nb_out_price(pf, order.numpy(), crow.numpy(), env.E.reshape(-1).numpy(), K)
        return torch.from_numpy(out).view(self.B, self.N)

    # ------------------------------------------------------------------ spike-count wake
    def wake(self, env):
        """(B, N): decide after spike_wake own spikes, on a dopamine surprise (prob. wake_dop), or after spike_wake_max
        segments without a decision. Everyone decides at the start of a new net."""
        cfg = env.cfg
        if self._wk is None or (env.t == 0 and env.age == 0):
            self._wk = {"g_mean": env.G.clone(), "g_var": torch.full_like(env.G, 1e-6)}
            self.since.zero_(); self.idle.zero_()
            return torch.ones(self.B, self.N, dtype=torch.bool)
        st_ = self._wk
        zg = (env.G - st_["g_mean"]) / (st_["g_var"].sqrt() + 1e-6)
        w = (self.since >= cfg.spike_wake) | (self.idle >= cfg.spike_wake_max)
        dop = (zg.abs() > cfg.wake_z)[:, None]
        w |= dop & (torch.rand(self.B, self.N, generator=env.trial_gen) < cfg.wake_dop)
        r = cfg.wake_rate
        dg = env.G - st_["g_mean"]
        st_["g_mean"], st_["g_var"] = st_["g_mean"] + r * dg, (1 - r) * (st_["g_var"] + r * dg * dg)
        self.since = torch.where(w, 0.0, self.since)
        self.idle = torch.where(w, 0.0, self.idle)
        if cfg.timing:
            env.op_count["cand_obs"] += 8 * self.B * self.N                # (wake rule: counted with the decisions)
        return w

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
        self.scored = self.scored | m
        self.n_tune += int(m.sum())

    # ------------------------------------------------------------------ observation
    def obs(self, alive, gs, N):
        """theta, log tau, log T (scaled), b, r (index / 2), tanh(10 rate), tanh(own post trace), burst input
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
