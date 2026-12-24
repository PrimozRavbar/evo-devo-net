"""The hypernet of the Genome game: hyper-neurons (HNs) on a 2D grid, one HN per cell.

HN id == its cell index (y * W + x). role: -1 free cell, 0 sensor, 1 motor, 2 hidden.
Neuron: x = tanh(sum w * x_in + bias), one hop per control step, recurrent allowed.
Axons are stored at the receiver (in_src / in_w, fan-in cap FI) and mirrored at the sender
(out_dst, fan-out cap FO). The net is written ONLY by `apply_ops` (the policy's decisions) and by
`Net.__init__` (the fixed seed). Nothing else changes W, bias, axons or who is alive.
"""
from __future__ import annotations

import numpy as np

try:
    import numba
    njit = numba.njit(cache=True, nogil=True)
    HAVE_NUMBA = True
except Exception:                                                          # fallback: plain Python (slow)
    def njit(f):
        return f
    HAVE_NUMBA = False

SENSOR, MOTOR, HIDDEN, FREE = 0, 1, 2, -1
EDIT_W, WIRE, CUT, SET_BIAS, DIVIDE, DIE, NOOP, QUIESCE = range(8)
OP_NAMES = ["EDIT_W", "WIRE", "CUT", "SET_BIAS", "DIVIDE", "DIE", "NOOP", "QUIESCE"]
N_OPS = 8                                                                  # base ops
SECRETE, SET_STATE = 8, 9                                                  # morph ops
N_OPS_ALL = 10
OP_NAMES = OP_NAMES + ["SECRETE", "SET_STATE"]
SLEEP = 10                                                                 # sleep op (scheduler only, never writes the net)
N_OPS_TOT = 11
OP_NAMES = OP_NAMES + ["SLEEP"]
RF_WIRE = 11                                                               # --rf-wire: receptive-field WIRE (last op logit)
N_OPS_RF = 12
OP_NAMES = OP_NAMES + ["RF_WIRE"]
RF_RADII = (3, 5, 8)                                                       # --rf-wire: r = RF_RADII[slot head] (policy picks r)
RF_RMAX = 8                                                                # fixed cap R_max (assert max(RF_RADII) <= RF_RMAX)
RF_NCLS = 7                                                                # source class one-hot: sensor channel 0..5, 6 = HN (hidden/motor)
RF_IN = 2 + RF_NCLS + 4                                                    # head input: dy, dx (/ R_max), class one-hot 7, receiver m (4)
RF_H = 4                                                                   # head hidden width (tanh); outputs (weight, gate)
RF_GATE_TH = 0.0                                                           # keep the source iff gate output > 0 (fixed threshold)
RF_HEAD_P = RF_IN * RF_H + RF_H + RF_H * 2 + 2                             # 66 params appended to theta
RF_MACS = RF_IN * RF_H + RF_H * 2                                          # 60 multiply-adds per candidate
RF_CAND_FL = 2 * RF_MACS + RF_H + 2 + 1 + RF_IN                            # per candidate: MACs x2, tanh hidden, tanh(w), compare, input build
HNID_DIM = 8                                                               # --hn-id: identity vector size (obs)
HNID_T = 5 * 10 ** 7                                                       # --hn-id hash key offset (never a decision/noise draw key)
LAT_T = 10                                                                 # --lat-sig: a neighbour's last op is visible for 10 steps
EV_CENTRE, EV_OWN_AXON, EV_BIRTH = 0, 1, 2                                 # event kinds recorded for the sleep scheduler
OBS_MORPH = 12                                                             # morph obs: pos 2, chem 2, grad 4, m 4
M_DIM, KEY_DIM = 4, 6                                                      # type state m; WIRE key (m 4 + chem 2)
CHEM_R, CHEM_DECAY = 3, 2.0                                                # SECRETE stamps amount * exp(-d / 2), d <= 3
BUNDLE = 8                                                                 # WIRE: up to 8 axons per decision (default of --bundle)
OBS_DIM = 22
W_MAX = 3.0                                                                # fixed declared weight bound
B_MAX = 1.0                                                                # fixed declared bias bound (= tanh range of amount)
EDIT_SCALE = 0.5                                                           # EDIT_W: w += 0.5 * amount
WIRE_SCALE = 1.0                                                           # WIRE: w = 1.0 * amount
N_SLOTS = 3                                                                # own outgoing axons in view
MULTI_K, MULTI_CAP = 12, 24                                                # multi_divide: ceil(12 * (amount + 1)) children, cap 24
MU_SCALE = 256.0                                                           # motor_units: torque_j = clip(sum x / 256, -1, 1) * joint limit
JOINT_LIMIT = 1.0                                                          # tau_max: HalfCheetah ctrl range [-1, 1]
RF_SIGMA = 0.1                                                             # rf_sensors: exp(-(o_i - c)^2 / (2 * 0.1^2))
RF_C_RANGE = (-2.0, 2.0)                                                   # rf_sensors: c = linspace over the block's columns
POP_REP_CONTROL = 16                                                       # CONTROL only: ideal averaging, 16 replicas per I/O HN
BODY_MAP_SEED = 20261222                                                   # pools: fixed sensor map g_c ~ U[0.5, 3], th_c ~ N(0, 1)
BIN_TH_SEED = 20261223                                                     # binary: theta_c = hash(cell) -> [-2 sd, +2 sd] of its channel
BIN_TH_SD = 2.0                                                            # binary: threshold range +-2 sd_c (fixed sd table, body.obs_sd)
SIGN_ZERO = 0.0                                                            # binary: sign(0) = 0 (sign(s) = +1 if s > 0, -1 if s < 0, else 0)
CHILD_INIT = "bias 0, x 0, no axons, not quiescent"
SYN_FAIL_T, HN_FAIL_T = 3 * 10 ** 7, 4 * 10 ** 7                           # failure-gate hash offsets (never decision/noise draws)
SF_HEADS = 3                                                               # --sf-wire: policy heads b, c, d
SF_AXON_FL = 16                                                            # --sf-wire per made axon: read x_j 1, offset j//W, j%W, 2 sub, 2 div by r, 3 mul, 3 add, ws mul, clip 2
FAIL_OPS = 24                                                              # ops per hash draw (key build + splitmix + compare)


# ---------------------------------------------------------------------------------------- kernels
@njit
def forward(x, xn, role, bias, in_src, in_w, in_cnt, norm, motor_mean, binary=0):
    """One hop: xn[i] = tanh(bias + sum w x[src]) for motors and hidden; sensors keep their clamp.
    norm: hidden x = tanh(sum w x / sqrt(max(k, 1)) + bias), k = fan-in.
    motor_mean: motor x = clip(mean over its k inputs of w x, -1, 1) (0 if k = 0; no bias).
    binary: hidden x = sign(sum w x + bias) (sign(0) = 0, norm ignored); motor x as motor_mean.
    Returns the forward flops (2 per axon, 1 per tanh, 2 per normalisation, 3 per motor mean)."""
    C = x.shape[0]
    fl = 0
    for i in range(C):
        r = role[i]
        if r == SENSOR:
            xn[i] = x[i]
        elif r < 0:
            xn[i] = 0.0
        else:
            n = in_cnt[i]
            mean_m = r == MOTOR and (motor_mean or binary)
            nrm = norm and r == HIDDEN and not binary
            s = 0.0 if (mean_m or nrm) else bias[i]                        # flags off: same order as before
            for k in range(n):
                s += in_w[i, k] * x[in_src[i, k]]
            fl += 2 * n
            if binary and r == HIDDEN:                                     # all-or-none: one compare
                xn[i] = 1.0 if s > 0.0 else (-1.0 if s < 0.0 else SIGN_ZERO)
                fl += 1
            elif mean_m:
                xn[i] = min(max(s / max(n, 1), -1.0), 1.0)
                fl += 3
            elif nrm:
                xn[i] = np.tanh(s / np.sqrt(max(n, 1)) + bias[i])
                fl += 3
            else:
                xn[i] = np.tanh(s)
                fl += 1
    return fl


@njit
def ema_update(x, ema_m, ema_v, role, a):
    """Running activity stats (observation only). Returns flops."""
    fl = 0
    for i in range(x.shape[0]):
        if role[i] >= 0:
            dm = x[i] - ema_m[i]
            ema_m[i] += a * dm
            ema_v[i] += a * (dm * dm - ema_v[i])
            fl += 6
    return fl


@njit
def build_obs(dec, obs, x, ema_m, ema_v, bias, born, role, in_src, in_w, in_cnt, out_dst, out_cnt,
              H, W, R, FI, FO, t, T_g, base, dopamine, morph, m, chem, cx, pos_scale, wm, recv=0, lazy=0):
    """Local observation of each deciding HN (+ dopamine). Returns flops (reads/compares counted).
    morph: + own position (row, column offset from the sensor centre), 2 chemical concentrations and
    their gradients (dy, dx) at its cell, own type state m.
    recv (--wire-recv 1): the 3 axon slots show the HN's own INPUT axons in_src[i, (base + s) % in_cnt[i]]
    (weight / wm, source activity ema) instead of its outgoing axons.
    lazy (--obs-lazy 1): a slot shows the source's / target's CURRENT activity x (no EMA kept for it); own
    ema_m / ema_v are kept only while the HN has a decision pending (episode.py)."""
    fl = 0
    for n in range(dec.shape[0]):
        i = dec[n]
        y, xx = i // W, i % W
        o = obs[n]
        o[0] = x[i]
        o[1] = ema_m[i]
        o[2] = np.sqrt(max(ema_v[i], 0.0))
        o[3] = bias[i]
        o[4] = (t - born[i]) / T_g
        o[5] = in_cnt[i] / FI
        o[6] = out_cnt[i] / FO
        o[7] = 1.0 if role[i] == SENSOR else 0.0
        o[8] = 1.0 if role[i] == MOTOR else 0.0
        o[9] = 1.0 if role[i] == HIDDEN else 0.0
        fl += 12
        oc = out_cnt[i]
        ic = in_cnt[i]
        for s in range(N_SLOTS):
            o[10 + 2 * s] = 0.0
            o[11 + 2 * s] = 0.0
            if recv:                                                       # receiver-owned view: own inputs
                if s < ic:
                    k = (base + s) % ic
                    o[10 + 2 * s] = in_w[i, k] / wm
                    o[11 + 2 * s] = x[in_src[i, k]] if lazy else ema_m[in_src[i, k]]
                    fl += 4
                continue
            if s < oc:
                j = out_dst[i, (base + s) % oc]
                for k in range(in_cnt[j]):
                    fl += 1
                    if in_src[j, k] == i:
                        o[10 + 2 * s] = in_w[j, k] / wm
                        break
                o[11 + 2 * s] = x[j] if lazy else ema_m[j]
                fl += 3
        ncell, occ, free = 0, 0, 0.0
        sx, dens = 0.0, 0.0
        for dy in range(-R, R + 1):
            for dx in range(-R, R + 1):
                if dy == 0 and dx == 0:
                    continue
                yy, x2 = y + dy, xx + dx
                if yy < 0 or yy >= H or x2 < 0 or x2 >= W:
                    continue
                ncell += 1
                j = yy * W + x2
                fl += 4
                if role[j] >= 0:
                    occ += 1
                    sx += x[j]
                    dens += in_cnt[j]
                else:
                    free = 1.0
        o[16] = sx / max(occ, 1)
        o[17] = occ / max(ncell, 1)
        o[18] = free
        o[19] = dens / (max(occ, 1) * FI)
        o[20] = dopamine
        o[21] = t / T_g
        fl += 8
        if morph:
            o[22] = y / max(H - 1, 1)
            o[23] = (xx - cx) / pos_scale
            for c in range(2):
                o[24 + c] = chem[c, i]
                up = chem[c, i - W] if y > 0 else chem[c, i]
                dn = chem[c, i + W] if y < H - 1 else chem[c, i]
                lf = chem[c, i - 1] if xx > 0 else chem[c, i]
                rt = chem[c, i + 1] if xx < W - 1 else chem[c, i]
                o[26 + 2 * c] = 0.5 * (dn - up)
                o[27 + 2 * c] = 0.5 * (rt - lf)
            for k in range(M_DIM):
                o[30 + k] = m[i, k]
            fl += 24
    return fl


ELIG_RATE = 0.05                                                           # --elig-obs: fixed EMA rate of the traces and of da_bar
ELIG_OBS = 6                                                               # --elig-obs: (e1, e2) for each of the N_SLOTS observed input slots


@njit
def elig_update(t, x, role, quiet, in_src, in_cnt, born, nd, K, kmode, T_g, da_c, a, tr_src, tr_born, e1, e2):
    """--elig-obs (receiver-owned slots): for every live non-quiet hidden/motor HN with a future decision, the N_SLOTS
    input slots it will observe at that decision (k = (base + s) % in_cnt, base = (t_next // K) * 3, as build_obs)
    keep e1 = ema(pre * post) and e2 = ema(pre * post * da_c) (pre = source x, post = own x, da_c = dopamine - da_bar).
    A trace is reset to 0 when its slot's axon changes (source id or the source's birth step). t_next: kmode 1 (sched k)
    the next phase step t + (i % K - t) % K; kmode 0 (birth2/birth1) nd[i] (-1: none). Returns ops."""
    fl = 0
    for i in range(role.shape[0]):
        r = role[i]
        if r != MOTOR and r != HIDDEN:
            continue
        fl += 2                                                            # live check + pending-decision check
        if quiet[i]:
            continue
        ndi = t + ((i % K) - t) % K if kmode else nd[i]
        if ndi < t or ndi >= T_g:
            continue
        base = (ndi // K) * 3
        ic = in_cnt[i]
        post = x[i]
        fl += 3
        for s in range(N_SLOTS):
            j, bj = -1, -1
            if s < ic:
                j = in_src[i, (base + s) % ic]
                bj = born[j]
            fl += 5
            if j != tr_src[i, s] or bj != tr_born[i, s]:                   # slot's axon changed: reset
                tr_src[i, s] = j
                tr_born[i, s] = bj
                e1[i, s] = 0.0
                e2[i, s] = 0.0
                fl += 4
            if j >= 0:
                h = x[j] * post
                e1[i, s] += a * (h - e1[i, s])
                e2[i, s] += a * (h * da_c - e2[i, s])
                fl += 8
    return fl


@njit
def elig_obs(dec, obs, off, in_src, in_cnt, born, base, tr_src, tr_born, e1, e2):
    """--elig-obs: obs[n, off + 2 s] = e1, obs[n, off + 2 s + 1] = e2 of observed input slot s (the slot build_obs shows
    with recv), 0 if that slot's axon is not the tracked one or the slot is empty. Returns ops."""
    fl = 0
    for n in range(dec.shape[0]):
        i = dec[n]
        ic = in_cnt[i]
        for s in range(N_SLOTS):
            v1, v2 = 0.0, 0.0
            if s < ic:
                j = in_src[i, (base + s) % ic]
                if j == tr_src[i, s] and born[j] == tr_born[i, s]:
                    v1, v2 = e1[i, s], e2[i, s]
            obs[n, off + 2 * s] = v1
            obs[n, off + 2 * s + 1] = v2
            fl += 6
    return fl


@njit
def _find_in(in_src, in_cnt, j, i):
    for k in range(in_cnt[j]):
        if in_src[j, k] == i:
            return k
    return -1


@njit
def _remove_axon(i, j, in_src, in_w, in_cnt, out_dst, out_cnt):
    """Remove axon i -> j from both lists (swap-with-last). Returns its ops."""
    fl = in_cnt[j] + out_cnt[i] + 8
    k = _find_in(in_src, in_cnt, j, i)
    if k >= 0:
        last = in_cnt[j] - 1
        in_src[j, k] = in_src[j, last]
        in_w[j, k] = in_w[j, last]
        in_src[j, last] = -1
        in_w[j, last] = 0.0
        in_cnt[j] = last
    for s in range(out_cnt[i]):
        if out_dst[i, s] == j:
            last = out_cnt[i] - 1
            out_dst[i, s] = out_dst[i, last]
            out_dst[i, last] = -1
            out_cnt[i] = last
            break
    return fl


@njit
def _birth(c, birth_role, t, role, bias, x, ema_m, ema_v, born, quiet, in_cnt, out_cnt, m, m_new):
    """A child in free cell c: fixed initial values, no axons; its role is fixed by its cell
    (birth_role, set once from the game flags: hidden unless the cell is in a sensor/motor row map)."""
    role[c] = birth_role[c]
    bias[c] = 0.0
    x[c] = 0.0
    ema_m[c] = 0.0
    ema_v[c] = 0.0
    born[c] = t
    quiet[c] = False
    in_cnt[c] = 0
    out_cnt[c] = 0
    for k in range(m.shape[1]):                                            # type state: the decision's output (morph) or 0
        m[c, k] = m_new[k]


@njit
def _rec(ev_cell, ev_kind, ev_n, c, kind):
    n = ev_n[0]
    if n < ev_cell.shape[0]:
        ev_cell[n] = c
        ev_kind[n] = kind
        ev_n[0] = n + 1
    return 2


@njit
def wake_events(ev_cell, ev_kind, n_ev, t, H, W, R, role, quiet, asleep, wake_t, woke):
    """Early wake of sleepers on local events: within radius R of a divide/die centre, or the owner of an
    axon removed by a death. A woken HN decides at t + 1 and is no longer asleep, so it wakes at most once
    per event step. Event-driven: only cells near recorded events are touched. Returns (n woken, ops)."""
    nw = 0
    fl = 0
    for e in range(n_ev):
        c, kd = ev_cell[e], ev_kind[e]
        fl += 2
        if kd == EV_BIRTH:
            continue
        if kd == EV_OWN_AXON:
            y0, x0, r = c // W, c % W, 0
        else:
            y0, x0, r = c // W, c % W, R
        for ey in range(-r, r + 1):
            for ex in range(-r, r + 1):
                yy, x2 = y0 + ey, x0 + ex
                fl += 4
                if yy < 0 or yy >= H or x2 < 0 or x2 >= W:
                    continue
                j = yy * W + x2
                if role[j] < 0 or quiet[j] or not asleep[j] or wake_t[j] <= t + 1:
                    continue
                asleep[j] = False
                wake_t[j] = t + 1
                woke[nw] = j
                nw += 1
                fl += 4
    return nw, fl


@njit
def apply_ops(dec, op, slot, dy, dx, amt, x, ema_m, ema_v, bias, born, role, in_src, in_w, in_cnt,
              out_dst, out_cnt, H, W, R, FI, FO, t, base, done, quiet, birth_role, multi, FI_m,
              morph, m, chem, m_out, key, ev_cell, ev_kind, ev_n, wn, wm, recv=0, wR=0, sfw=0, sf=None,
              tagD=0, tg=None, tk=None, te=None):
    """Apply each decider's sampled op in id order. Invalid ops are no-ops. done[op] counts the
    ops that changed the net. This is the only function that writes the net after the seed.
    Returns its own op count (checks, scans, searches, writes).
    ev_cell/ev_kind (len 0: off): local events for the sleep scheduler (divide/die centre, owner of
    an axon removed by a death, newborn), ev_n[0] = count; each record is counted (2 ops).
    wn[n]: max axons decision n's WIRE adds (BUNDLE by default; --bundle B; the policy's count head with --wire-count).
    wm: weight bound (--w-max, default W_MAX); EDIT_W step and WIRE weight scale by wm / W_MAX (fixed).
    A WIRE whose targets are all at their fan-in cap (or the sender at its fan-out cap) adds nothing.
    recv (--wire-recv 1): WIRE is receiver-owned: the deciding hidden/motor HN i adds up to wn[n] inputs j -> i from
    live HNs of any role within R (sector scan, or key ranking with morph: same as the sender path with the roles of
    i and j swapped), skipping sources at the fan-out cap, stopping at i's fan-in cap; CUT removes i's own input
    in_src[i, (base + slot) % in_cnt[i]] and EDIT_W changes its weight (the slot build_obs shows with recv).
    wR > 0 (--wire-R): WIRE (receiver-owned, or sender-owned sector / key-ranked) scans radius wR instead of R
    (DIVIDE, CUT, obs, dy/dx heads keep R).
    sfw (--sf-wire 1) with sf (n, 3) = policy heads (b, c, d): signed-field WIRE. Each axon the WIRE makes (receiver-owned
    j -> i, or sender-owned i -> j, sector or key-ranked) gets its own weight w_j = clip(ws * (a + b x_j + c ey / r + d ex / r),
    +-wm), j = the other end (source if recv, target if sender-owned), x_j = j's current activity, (ey, ex) = j's offset
    from the decider i, r = scan radius (wR or R); computed only for made axons
    (SF_AXON_FL = 16 ops each: read x_j, offset, field, clip). b = c = d = 0 gives the same weight as the bundle weight ws * a.
    tagD > 0 (--io-tag D, morph key-ranked WIRE only): tg (C, D) fixed public I/O tags (0 for hidden), tk (n, D) the policy's
    tag-key head: candidate score += tk[n] . tg[j] (2 D ops per candidate); with sfw, te (n, D) the policy's e head: field
    += te[n] . tg[j] (2 D ops per made axon). tagD = 0: identical to before."""
    fl = 0
    es = EDIT_SCALE * (wm / W_MAX)
    ws = WIRE_SCALE * (wm / W_MAX)
    rec = ev_cell.shape[0] > 0
    for n in range(dec.shape[0]):
        i = dec[n]
        fl += 3
        if role[i] < 0:                                                    # died earlier in this batch
            continue
        o = op[n]
        a = amt[n]
        if (o == CUT or o == EDIT_W) and recv:                             # receiver-owned EDIT_W / CUT: the observed input slot
            ic = in_cnt[i]
            if ic == 0 or slot[n] >= ic:
                continue
            k = (base + slot[n]) % ic
            if o == EDIT_W:
                w = in_w[i, k] + es * a
                in_w[i, k] = min(max(w, -wm), wm)
                fl += 4
            else:
                fl += _remove_axon(in_src[i, k], i, in_src, in_w, in_cnt, out_dst, out_cnt)
            done[o] += 1
            fl += 8
        elif o == WIRE and recv:                                           # receiver-owned WIRE (bundle of inputs)
            if role[i] != MOTOR and role[i] != HIDDEN:
                continue
            cap_i = FI_m if role[i] == MOTOR else FI
            sy, sx = dy[n], dx[n]
            if not morph and sy == 0 and sx == 0:
                continue
            y0, x0 = i // W, i % W
            w = min(max(ws * a, -wm), wm)
            nc = 0
            rw = wR if wR > 0 else R
            cand = np.empty((2 * rw + 1) ** 2, np.int64)
            score = np.empty((2 * rw + 1) ** 2)
            for ey in range(-rw, rw + 1):                                  # fixed row-major scan (sector or all of rw)
                for ex in range(-rw, rw + 1):
                    fl += 4
                    if not morph and ey * sy + ex * sx <= 0:
                        continue
                    yy, x2 = y0 + ey, x0 + ex
                    if (ey == 0 and ex == 0) or yy < 0 or yy >= H or x2 < 0 or x2 >= W:
                        continue
                    j = yy * W + x2
                    if role[j] < 0 or out_cnt[j] >= FO:
                        continue
                    fl += in_cnt[i]
                    if _find_in(in_src, in_cnt, i, j) >= 0:
                        continue
                    sc = 0.0
                    if morph:
                        for k in range(M_DIM):
                            sc += key[n, k] * m[j, k]
                        sc += key[n, 4] * chem[0, j] + key[n, 5] * chem[1, j]
                        fl += 2 * KEY_DIM
                        if tg is not None:                                 # --io-tag: tag-key head . target tag
                            for k in range(tagD):
                                sc += tk[n, k] * tg[j, k]
                            fl += 2 * tagD
                    cand[nc] = j
                    score[nc] = sc
                    nc += 1
            made = 0
            while made < wn[n] and in_cnt[i] < cap_i and nc > 0:
                b = 0
                if morph:
                    for q in range(1, nc):                                 # highest score; ties: first in scan order
                        if score[q] > score[b]:
                            b = q
                    fl += nc
                j = cand[b]
                wj = w
                if sf is not None:
                    if sfw:                                                # signed field over (x_j, offset / r)
                        v = a + sf[n, 0] * x[j] + sf[n, 1] * ((j // W - y0) / rw) + sf[n, 2] * ((j % W - x0) / rw)
                        if tg is not None:                                 # --io-tag: + e . tag_j
                            if te is not None:
                                if tagD > 0:
                                    et = 0.0
                                    for k in range(tagD):
                                        et += te[n, k] * tg[j, k]
                                    v += et
                                    fl += 2 * tagD
                        wj = min(max(ws * v, -wm), wm)
                        fl += SF_AXON_FL
                in_src[i, in_cnt[i]] = j
                in_w[i, in_cnt[i]] = wj
                in_cnt[i] += 1
                out_dst[j, out_cnt[j]] = i
                out_cnt[j] += 1
                made += 1
                fl += 6
                for q in range(b, nc - 1):                                 # remove b, keep scan order
                    cand[q] = cand[q + 1]
                    score[q] = score[q + 1]
                nc -= 1
                fl += nc - b
            if made > 0:
                done[o] += 1
            fl += 8
        elif o == EDIT_W or o == CUT:
            oc = out_cnt[i]
            if oc == 0 or slot[n] >= oc:
                continue
            j = out_dst[i, (base + slot[n]) % oc]
            if o == EDIT_W:
                fl += in_cnt[j] + 4
                k = _find_in(in_src, in_cnt, j, i)
                w = in_w[j, k] + es * a
                in_w[j, k] = min(max(w, -wm), wm)
            else:
                fl += _remove_axon(i, j, in_src, in_w, in_cnt, out_dst, out_cnt)
            done[o] += 1
            fl += 8
        elif o == SET_BIAS:
            if role[i] == SENSOR:
                continue
            bias[i] = min(max(B_MAX * a, -B_MAX), B_MAX)
            done[o] += 1
            fl += 8
        elif o == WIRE and morph:                                          # key-ranked bundle: top wn[n] dot(key, tag)
            y0, x0 = i // W, i % W
            w = min(max(ws * a, -wm), wm)
            nc = 0
            rs = wR if wR > 0 else R                                       # --wire-R: sender scan radius
            cand = np.empty((2 * rs + 1) ** 2, np.int64)
            score = np.empty((2 * rs + 1) ** 2)
            for ey in range(-rs, rs + 1):                                    # fixed row-major scan
                for ex in range(-rs, rs + 1):
                    fl += 4
                    yy, x2 = y0 + ey, x0 + ex
                    if (ey == 0 and ex == 0) or yy < 0 or yy >= H or x2 < 0 or x2 >= W:
                        continue
                    j = yy * W + x2
                    if role[j] != MOTOR and role[j] != HIDDEN:
                        continue
                    cap = FI_m if role[j] == MOTOR else FI
                    fl += in_cnt[j]
                    if in_cnt[j] >= cap or _find_in(in_src, in_cnt, j, i) >= 0:
                        continue
                    sc = 0.0
                    for k in range(M_DIM):
                        sc += key[n, k] * m[j, k]
                    sc += key[n, 4] * chem[0, j] + key[n, 5] * chem[1, j]
                    fl += 2 * KEY_DIM
                    if tg is not None:                                     # --io-tag: tag-key head . target tag
                        for k in range(tagD):
                            sc += tk[n, k] * tg[j, k]
                        fl += 2 * tagD
                    cand[nc] = j
                    score[nc] = sc
                    nc += 1
            made = 0
            while made < wn[n] and out_cnt[i] < FO and nc > 0:
                b = 0
                for q in range(1, nc):                                     # highest score; ties: first in scan order
                    if score[q] > score[b]:
                        b = q
                fl += nc
                j = cand[b]
                wj = w
                if sf is not None:
                    if sfw:                                                # signed field over (target x_j, offset / r)
                        v = a + sf[n, 0] * x[j] + sf[n, 1] * ((j // W - y0) / rs) + sf[n, 2] * ((j % W - x0) / rs)
                        if tg is not None:                                 # --io-tag: + e . tag_j
                            if te is not None:
                                if tagD > 0:
                                    et = 0.0
                                    for k in range(tagD):
                                        et += te[n, k] * tg[j, k]
                                    v += et
                                    fl += 2 * tagD
                        wj = min(max(ws * v, -wm), wm)
                        fl += SF_AXON_FL
                in_src[j, in_cnt[j]] = i
                in_w[j, in_cnt[j]] = wj
                in_cnt[j] += 1
                out_dst[i, out_cnt[i]] = j
                out_cnt[i] += 1
                made += 1
                fl += 6
                for q in range(b, nc - 1):                                 # remove b, keep scan order (ties)
                    cand[q] = cand[q + 1]
                    score[q] = score[q + 1]
                nc -= 1
                fl += nc - b
            if made > 0:
                done[o] += 1
        elif o == WIRE:                                                    # bundle: up to wn[n] axons in the chosen sector
            sy, sx = dy[n], dx[n]
            if sy == 0 and sx == 0:
                continue
            y0, x0 = i // W, i % W
            w = min(max(ws * a, -wm), wm)
            made = 0
            rs = wR if wR > 0 else R                                       # --wire-R: sender scan radius
            for ey in range(-rs, rs + 1):                                    # fixed row-major scan of the sector
                for ex in range(-rs, rs + 1):
                    fl += 4
                    if made >= wn[n] or out_cnt[i] >= FO:
                        break
                    if ey * sy + ex * sx <= 0:                             # sector: positive dot with (dy, dx)
                        continue
                    yy, x2 = y0 + ey, x0 + ex
                    if yy < 0 or yy >= H or x2 < 0 or x2 >= W:
                        continue
                    j = yy * W + x2
                    if role[j] != MOTOR and role[j] != HIDDEN:             # free cell or sensor (clamped)
                        continue
                    fl += in_cnt[j]
                    cap = FI_m if role[j] == MOTOR else FI
                    if in_cnt[j] >= cap or _find_in(in_src, in_cnt, j, i) >= 0:
                        continue
                    wj = w
                    if sf is not None:
                        if sfw:                                            # signed field over (target x_j, offset / r)
                            wj = min(max(ws * (a + sf[n, 0] * x[j] + sf[n, 1] * (ey / rs) + sf[n, 2] * (ex / rs)), -wm), wm)
                            fl += SF_AXON_FL
                    in_src[j, in_cnt[j]] = i
                    in_w[j, in_cnt[j]] = wj
                    in_cnt[j] += 1
                    out_dst[i, out_cnt[i]] = j
                    out_cnt[i] += 1
                    made += 1
                    fl += 6
            if made > 0:
                done[o] += 1
            fl += 8
        elif o == DIVIDE:
            if role[i] != HIDDEN:
                continue
            y0, x0 = i // W, i % W
            if multi:                                                      # several children, fixed row-major fill order
                want = min(int(np.ceil(MULTI_K * (a + 1.0))), MULTI_CAP)
                made = 0
                for ey in range(-R, R + 1):
                    for ex in range(-R, R + 1):
                        fl += 4
                        if made >= want:
                            break
                        yy, x2 = y0 + ey, x0 + ex
                        if (ey == 0 and ex == 0) or yy < 0 or yy >= H or x2 < 0 or x2 >= W:
                            continue
                        c = yy * W + x2
                        if role[c] >= 0:
                            continue
                        _birth(c, birth_role, t, role, bias, x, ema_m, ema_v, born, quiet, in_cnt, out_cnt, m, m_out[n])
                        made += 1
                        fl += 8
                        if rec:
                            fl += _rec(ev_cell, ev_kind, ev_n, c, EV_BIRTH)
                if made > 0:
                    done[o] += 1
                    if rec:
                        fl += _rec(ev_cell, ev_kind, ev_n, i, EV_CENTRE)
                continue
            c = -1
            yy, x2 = y0 + dy[n], x0 + dx[n]
            if (dy[n] != 0 or dx[n] != 0) and 0 <= yy < H and 0 <= x2 < W and role[yy * W + x2] < 0:
                c = yy * W + x2
            else:                                                          # chosen cell taken: first free cell in fixed order
                for ey in range(-R, R + 1):
                    if c >= 0:
                        break
                    for ex in range(-R, R + 1):
                        fl += 4
                        yy, x2 = y0 + ey, x0 + ex
                        if (ey == 0 and ex == 0) or yy < 0 or yy >= H or x2 < 0 or x2 >= W:
                            continue
                        if role[yy * W + x2] < 0:
                            c = yy * W + x2
                            break
            if c < 0:
                continue                                                   # no free cell: no-op
            _birth(c, birth_role, t, role, bias, x, ema_m, ema_v, born, quiet, in_cnt, out_cnt, m, m_out[n])
            done[o] += 1
            fl += 8
            if rec:
                fl += _rec(ev_cell, ev_kind, ev_n, i, EV_CENTRE) + _rec(ev_cell, ev_kind, ev_n, c, EV_BIRTH)
        elif o == DIE:
            if role[i] != HIDDEN:
                continue
            if rec:
                fl += _rec(ev_cell, ev_kind, ev_n, i, EV_CENTRE)
                for k in range(in_cnt[i]):                                 # senders lose an own axon
                    fl += _rec(ev_cell, ev_kind, ev_n, in_src[i, k], EV_OWN_AXON)
            while in_cnt[i] > 0:
                fl += _remove_axon(in_src[i, in_cnt[i] - 1], i, in_src, in_w, in_cnt, out_dst, out_cnt)
            while out_cnt[i] > 0:
                fl += _remove_axon(i, out_dst[i, out_cnt[i] - 1], in_src, in_w, in_cnt, out_dst, out_cnt)
            role[i] = FREE
            for k in range(m.shape[1]):
                m[i, k] = 0.0
            bias[i] = 0.0
            x[i] = 0.0
            ema_m[i] = 0.0
            ema_v[i] = 0.0
            quiet[i] = False
            done[o] += 1
            fl += 8
        elif o == QUIESCE:                                                 # no more decisions this growth phase
            quiet[i] = True
            done[o] += 1
            fl += 8
        elif o == SECRETE and morph:                                       # stamp a fixed kernel into the field
            c = slot[n] % 2
            y0, x0 = i // W, i % W
            for ey in range(-CHEM_R, CHEM_R + 1):
                for ex in range(-CHEM_R, CHEM_R + 1):
                    yy, x2 = y0 + ey, x0 + ex
                    fl += 4
                    if yy < 0 or yy >= H or x2 < 0 or x2 >= W:
                        continue
                    d = np.sqrt(ey * ey + ex * ex)
                    if d > CHEM_R:
                        continue
                    chem[c, yy * W + x2] += a * np.exp(-d / CHEM_DECAY)
                    fl += 6
            done[o] += 1
        elif o == SET_STATE and morph:
            for k in range(M_DIM):
                m[i, k] = m_out[n, k]
            done[o] += 1
            fl += 8
    return fl


# ---------------------------------------------------------------------------------------- the net
class Net:
    def __init__(self, H: int, W: int, R: int, FI: int, FO: int, n_hidden0: int = 16, pools: int = 0,
                 sensor_span: int = 272, motor_span: int = 96, norm: int = 0, motor_mean: int = 0,
                 FI_motor: int = 256, motor_units: int = 0, mu_span: int = 6 * 512, rf_sensors: int = 0,
                 rf_span: int = 17 * 64, unit_noise: float = 0.0, pop: int = 0, pop_noise: float = 0.0,
                 binary: int = 0, periph_noise: float = 0.0, n_obs: int = 17, px_layout=None, motor_tile: int = 0):
        self.H, self.W, self.R, self.FI, self.FO = H, W, R, FI, FO
        self.norm, self.motor_mean = int(norm), int(motor_mean)
        self.FI_m = FI_motor if motor_mean else FI                         # motor fan-in cap
        # storage: a WIRE target is within radius R, so no fan-in can exceed (2R+1)^2 - 1
        FS = max(FI, min(self.FI_m, (2 * R + 1) ** 2 - 1))
        self.pools = int(pools)
        self.motor_units = int(motor_units)
        assert not (self.pools and self.motor_units), "pools and motor_units are exclusive"
        self.rf = int(rf_sensors)
        assert not (self.pools and self.rf), "pools and rf_sensors are exclusive"
        self.unit_noise = float(unit_noise)
        self.pop, self.pop_noise = int(pop), float(pop_noise)
        self.binary = int(binary)
        assert not self.binary or self.pools, "binary needs pools (sensor row with body map)"
        assert not (self.pop and (self.pools or self.motor_units or self.rf or self.unit_noise)), \
            "pop is exclusive with pools, motor_units, rf_sensors, unit_noise"
        self.periph_noise = float(periph_noise)
        assert not self.periph_noise or (self.pools and not self.binary), "periph_noise needs pools (not binary)"
        assert not (self.periph_noise and (self.pop or self.unit_noise)), "periph_noise excludes pop / unit_noise"
        self.io_rep_CONTROL = 1                                            # CONTROL only (ideal averaging); 1 in the system
        self.noise_acc = 0                                                 # sensor-noise ops (logged as noise, not forward)
        self.enc_acc = 0                                                   # sensor-encoding ops inside step()'s forward count (log split)
        self.noise_seed = 0                                                # set per episode (episode seed)
        self.mu_mask = None                                                # CONTROL lesion only (never set in the system)
        self.in_w_fwd = None                                               # scoring-phase gate (syn_fail / hn_fail): masked COPY of in_w
        C = H * W
        self.C = C
        self.role = np.full(C, FREE, np.int8)
        self.bias = np.zeros(C)
        self.x = np.zeros(C)
        self.xn = np.zeros(C)
        self.ema_m = np.zeros(C)
        self.ema_v = np.zeros(C)
        self.born = np.zeros(C, np.int64)
        self.in_src = np.full((C, FS), -1, np.int32)
        self.in_w = np.zeros((C, FS))
        self.in_cnt = np.zeros(C, np.int32)
        self.out_dst = np.full((C, FO), -1, np.int32)
        self.out_cnt = np.zeros(C, np.int32)
        self.quiet = np.zeros(C, np.bool_)                                 # QUIESCE'd: no more decisions
        self.m = np.zeros((C, M_DIM))                                      # type state (morph; observed, public tag)
        self.chem = np.zeros((2, C))                                       # chemical field (morph; written only by SECRETE)
        self.cx, self.pos_scale = W // 2, sensor_span / 2.0
        cx = W // 2
        self.px = px_layout is not None                                    # MinAtar pixel sheet (minatar_game.layout)
        if self.px:
            assert not (self.pools or self.motor_units or self.rf or self.pop or self.binary or self.periph_noise or self.unit_noise)
            pH, pW, ps, pm, ph = px_layout
            assert (pH, pW) == (H, W) and n_obs == ps.size, "minatar grid / sensor count mismatch"
            self.pos_scale = W / 2.0
        assert self.px or n_obs in (17, 18) and (n_obs == 17 or not (self.pools or self.rf or self.pop or self.binary)), \
            "n_obs 18 (cmd channel) only with the plain sensor row"
        self.n_obs = n_obs
        self.mt = int(motor_tile)                                          # minatar motor tile (minatar_game.motor_rows / motor_group)
        assert not self.mt or self.px, "motor_tile needs the minatar pixel sheet"
        self.sens_ch = np.full(C, -1, np.int64)                            # --rf-wire: channel of each sensor cell (minatar)
        if self.px:
            self.sensors, self.motors = ps.copy(), pm.copy()
            n_ch = n_obs // 100                                            # sensor k = (r * 10 + c) * n_ch + ch
            assert n_ch * 100 == n_obs and n_ch <= RF_NCLS - 1
            self.sens_ch[ps] = np.arange(n_obs) % n_ch
        elif self.pools:
            # body map: sensor row 0, columns [s0, s0 + 17 bs) in 17 blocks; motor row H-1, [m0, m0 + 6 bm) in 6 blocks
            bs, bm = sensor_span // 17, motor_span // 6
            s0, m0 = cx - sensor_span // 2, cx - motor_span // 2
            assert s0 >= 0 and m0 >= 0 and s0 + 17 * bs <= W, "grid too narrow for the body map"
            self.s_blk = np.full(W, -1, np.int64)
            self.s_blk[s0:s0 + 17 * bs] = np.arange(17 * bs) // bs
            self.m_blk = np.full(W, -1, np.int64)
            self.m_blk[m0:m0 + 6 * bm] = np.arange(6 * bm) // bm
            rng = np.random.default_rng(BODY_MAP_SEED)
            self.s_g = rng.uniform(0.5, 3.0, W)
            self.s_th = rng.standard_normal(W)
            self.sensors = np.array([s0 + bs * k + bs // 2 for k in range(17)], np.int64)        # one per block (seed)
            self.motors = np.array([(H - 1) * W + m0 + bm * k + bm // 2 for k in range(6)], np.int64)
            if self.binary:                                                # fixed thresholds, one-off (not counted per step)
                from .body import obs_scale, obs_sd
                from .policy import hash_uniform
                u = hash_uniform(BIN_TH_SEED, 0, np.arange(W, dtype=np.int64), 1)[:, 0]   # row-0 cell id = column
                ch = np.clip(self.s_blk, 0, 16)
                sd, sc = obs_sd()[ch], obs_scale()[ch]
                self.b_th = np.where(self.s_blk >= 0, (2 * u - 1) * BIN_TH_SD * sd / sc, 0.0)   # in obs/scale units
        elif self.motor_units:
            bm = mu_span // 6
            m0 = cx - mu_span // 2
            assert m0 >= 0 and m0 + 6 * bm <= W, "grid too narrow for the motor span"
            self.m_blk = np.full(W, -1, np.int64)
            self.m_blk[m0:m0 + 6 * bm] = np.arange(6 * bm) // bm
            self.sensors = np.array([0 * W + cx - 8 + k for k in range(n_obs)], np.int64)   # 18th (cmd): cx + 9
            self.motors = np.array([(H - 1) * W + m0 + bm * k + bm // 2 for k in range(6)], np.int64)   # block centres
        else:
            self.sensors = np.array([0 * W + cx - 8 + k for k in range(n_obs)], np.int64)   # 18th (cmd): cx + 9
            self.motors = np.array([(H - 1) * W + cx - 3 + k for k in range(6)], np.int64)
        if self.pop:                                                       # interleaved blocks: seed I/O cells unchanged
            self.s_blk = (np.arange(W) - (cx - 8)) % 17                    # row-0 column c reads sensor (c - cx + 8) mod 17
            self.m_blk = (np.arange(W) - (cx - 3)) % 6                     # row-(H-1) column c drives motor (c - cx + 3) mod 6
        if self.rf:                                                        # row 0: 17 blocks of rf_span // 17 columns, centred
            bs = rf_span // 17
            s0 = cx - rf_span // 2
            assert s0 >= 0 and s0 + 17 * bs <= W, "grid too narrow for the rf map"
            self.s_blk = np.full(W, -1, np.int64)
            self.s_blk[s0:s0 + 17 * bs] = np.arange(17 * bs) // bs
            self.rf_c = np.zeros(W)
            self.rf_c[s0:s0 + 17 * bs] = np.tile(np.linspace(*RF_C_RANGE, bs), 17)
            self.sensors = np.array([s0 + bs * k + bs // 2 for k in range(17)], np.int64)        # seed: block centres
        # role a child takes in each cell (fixed by the flags)
        self.birth_role = np.full(C, HIDDEN, np.int8)
        if self.pools:
            self.birth_role[:W] = SENSOR
        if self.pools or self.motor_units or self.pop:
            self.birth_role[(H - 1) * W:] = MOTOR
        if self.pop:
            self.birth_role[:W] = SENSOR
        if self.rf:
            self.birth_role[:W][self.s_blk >= 0] = SENSOR
        if self.mt:                                                        # motor rows: any HN born there is a motor
            from .minatar_game import motor_group, motor_rows
            self.mt_rows = motor_rows(H, self.mt)
            for y in self.mt_rows:
                self.birth_role[y * W:(y + 1) * W] = MOTOR
            self.mt_grp = np.tile(motor_group(W), H)                       # group of every cell (used on motor cells only)
        # hidden block at the centre, rows 1..H-2 only (never on the sensor or motor row)
        side = int(np.ceil(np.sqrt(n_hidden0)))
        rows = max(1, min(side, H - 2))
        cols = int(np.ceil(n_hidden0 / rows))
        r0 = max(1, H // 2 - rows // 2)
        hid = [(r0 + k // cols) * W + cx - cols // 2 + k % cols for k in range(n_hidden0)] if not self.px else list(ph)
        self.role[self.sensors] = SENSOR
        self.role[self.motors] = MOTOR
        self.role[np.array(hid, np.int64)] = HIDDEN

    def n_alive(self) -> int:
        return int((self.role >= 0).sum())

    def n_axons(self) -> int:
        return int(self.in_cnt.sum())

    def snapshot(self):
        return tuple(a.copy() for a in (self.role, self.bias, self.in_src, self.in_w, self.in_cnt,
                                        self.out_dst, self.out_cnt, self.m, self.chem))

    def gauss(self, t: int, ids: np.ndarray, rep: int = 1):
        """N(0, 1) per id keyed on (episode seed, id, t); rep > 1 (CONTROL): mean of rep independent
        draws (ids offset by k * C). Returns the draws and their ops."""
        from .policy import hash_uniform
        z = np.zeros(ids.size)
        for k in range(rep):
            u = hash_uniform(self.noise_seed, t, ids + k * self.C, 2)
            z += np.sqrt(-2 * np.log(u[:, 0])) * np.cos(2 * np.pi * u[:, 1])
        return z / rep, rep * ids.size * (2 * 12 + 20 + 2)

    def step(self, obs_n: np.ndarray, t: int = 0) -> int:
        """obs_n = obs / scale (normalized observation). Sensors read the body, then one hop for
        everyone else. Returns forward flops (incl. the sensor map)."""
        fl = 0
        if self.pools and self.binary:                                     # sensor unit c: sign(obs_n[ch] - theta_c)
            row = self.role[: self.W] == SENSOR
            cols = np.flatnonzero(row & (self.s_blk >= 0))
            xs = np.zeros(self.W)
            d = obs_n[self.s_blk[cols]] - self.b_th[cols]
            xs[cols] = np.where(d > 0, 1.0, np.where(d < 0, -1.0, SIGN_ZERO))
            self.x[np.flatnonzero(row)] = xs[np.flatnonzero(row)]           # sensors outside the map read 0
            fl += 2 * cols.size                                            # subtract + compare per unit
        elif self.pools:
            row = self.role[: self.W] == SENSOR
            cols = np.flatnonzero(row & (self.s_blk >= 0))
            xs = np.zeros(self.W)
            xs[cols] = np.tanh(self.s_g[cols] * (obs_n[self.s_blk[cols]] - self.s_th[cols]))
            self.x[np.flatnonzero(row)] = xs[np.flatnonzero(row)]           # sensors outside the map read 0
            fl += 4 * cols.size
            if self.periph_noise:                                          # every sensor-role unit + its own noise
                ids = np.flatnonzero(row)
                z, nf = self.gauss(t + 2 * 10 ** 7, ids)
                self.x[ids] += self.periph_noise * z
                self.noise_acc += nf
        elif self.pop:                                                     # each live row-0 HN reads sensor s_blk[c] (+ own noise)
            cols = np.flatnonzero(self.role[: self.W] == SENSOR)
            self.x[cols] = np.tanh(obs_n[self.s_blk[cols]])
            fl += 2 * cols.size
            if self.pop_noise:
                z, nf = self.gauss(t + 2 * 10 ** 7, cols, self.io_rep_CONTROL)
                self.x[cols] += self.pop_noise * z
                self.noise_acc += nf
        elif self.px:                                                      # MinAtar: sensor = 2 * bit - 1 (clamped, given)
            self.x[self.sensors] = obs_n
            fl += self.sensors.size
        elif self.rf:                                                      # row-0 sensors: Gaussian receptive fields
            cols = np.flatnonzero((self.role[: self.W] == SENSOR) & (self.s_blk >= 0))
            d = obs_n[self.s_blk[cols]] - self.rf_c[cols]
            self.x[cols] = np.exp(-d * d / (2 * RF_SIGMA ** 2))
            fl += 5 * cols.size
        else:
            self.x[self.sensors] = np.tanh(obs_n)
            fl += 2 * self.sensors.size
        self.enc_acc += fl                                                 # everything before the hop = sensor encoding
        w = self.in_w if self.in_w_fwd is None else self.in_w_fwd           # gate: stored in_w never written
        fl += forward(self.x, self.xn, self.role, self.bias, self.in_src, w, self.in_cnt,
                      self.norm, self.motor_mean, self.binary)
        self.x, self.xn = self.xn, self.x
        return fl

    def add_pop_noise(self, t: int) -> int:
        """pop_noise: x += S * N(0, 1) for hidden and motor HNs (sensors get theirs in step), keyed on
        (episode seed, cell, t). CONTROL io_rep_CONTROL > 1: motors get the mean of that many draws.
        Returns its ops (logged as noise_fl, not forward)."""
        ids = np.flatnonzero(self.role >= MOTOR)
        hid = ids[self.role[ids] == HIDDEN]
        mot = ids[self.role[ids] == MOTOR]
        z, fl = self.gauss(t + 10 ** 7, hid)
        self.x[hid] += self.pop_noise * z
        z, f2 = self.gauss(t + 10 ** 7, mot, self.io_rep_CONTROL)
        self.x[mot] += self.pop_noise * z
        return fl + f2

    def add_periph_noise(self, t: int) -> int:
        """periph_noise: x += S * N(0, 1) for motor-role HNs only (sensors get theirs in step; hidden
        clean), keyed on (episode seed, cell, t + 1e7). Returns its ops (logged as noise_fl, not forward)."""
        mot = np.flatnonzero(self.role == MOTOR)
        z, fl = self.gauss(t + 10 ** 7, mot)
        self.x[mot] += self.periph_noise * z
        return fl

    def add_noise(self, t: int) -> int:
        """unit_noise: x += S * N(0, 1) for hidden and motor HNs, keyed on (episode seed, cell, t).
        Returns its ops (logged separately as noise_fl, not forward)."""
        from .policy import hash_uniform
        ids = np.flatnonzero(self.role >= MOTOR)
        u = hash_uniform(self.noise_seed, t + 10 ** 7, ids, 2)           # offset t: never the decisions' draws
        self.x[ids] += self.unit_noise * np.sqrt(-2 * np.log(u[:, 0])) * np.cos(2 * np.pi * u[:, 1])
        return ids.size * (2 * 12 + 20 + 2)

    def fail_gate(self, ep_seed: int, syn_fail: float, hn_fail: float, T: int) -> int:
        """Scoring-phase failure gate (game rule, drawn after growth; the policy never sees it).
        syn_fail q: each live axon i->j silenced with prob q, key (src i, dst j, born[i], born[j]).
        hn_fail p: each hidden-role HN silenced with prob p (all its outgoing axons), key (cell, born).
        Keys hash(ep_seed, offset, id): same in both members of a pair (shared ep seed), new every
        episode seed. Silenced axons stay in in_cnt (norm / mean divisors unchanged, undetectable).
        Sets self.in_w_fwd = in_w * keep (a copy; in_w is never written). Returns its ops."""
        from .policy import hash_uniform
        C = np.int64(self.C)
        rcv = np.flatnonzero(self.in_cnt > 0)
        cnt = self.in_cnt[rcv]
        j = np.repeat(rcv, cnt).astype(np.int64)
        k = np.concatenate([np.arange(c) for c in cnt]) if rcv.size else np.zeros(0, np.int64)
        i = self.in_src[j, k].astype(np.int64)
        keep = np.ones(j.size)
        fl = 0
        if syn_fail > 0:
            aid = ((i * C + j) * T + self.born[i]) * T + self.born[j]
            u = hash_uniform(ep_seed, SYN_FAIL_T, aid, 1)[:, 0]
            keep *= u >= syn_fail
            fl += j.size * FAIL_OPS
        if hn_fail > 0:
            hid = np.flatnonzero(self.role == HIDDEN)
            u = hash_uniform(ep_seed, HN_FAIL_T, hid.astype(np.int64) * T + self.born[hid], 1)[:, 0]
            dead = np.zeros(self.C, np.bool_)
            dead[hid[u < hn_fail]] = True
            keep *= ~dead[i]
            fl += hid.size * FAIL_OPS + j.size
        w = self.in_w.copy()
        w[j, k] *= keep
        self.in_w_fwd = w
        self.fail_n = (int(j.size), int((keep == 0).sum()))
        return fl + j.size                                                 # + one multiply per axon (gate)

    def motor_out(self):
        """Torques and their flops. pools: torque j = mean output of live motor-row HNs in block j (0 if none)."""
        if self.mt:                                                        # minatar motor tile: u_g = mean x of live group-g motors
            ids = np.flatnonzero(self.role == MOTOR)
            g = self.mt_grp[ids]
            s = np.bincount(g, weights=self.x[ids], minlength=6)
            n = np.bincount(g, minlength=6)
            return np.where(n > 0, s / np.maximum(n, 1), 0.0), ids.size + 6 * 2
        if self.motor_units:                                               # torque_j = clip(sum of unit outputs / MU_SCALE)
            base = (self.H - 1) * self.W
            cols = np.flatnonzero((self.role[base:] == MOTOR) & (self.m_blk >= 0))
            xv = self.x[base + cols] if self.mu_mask is None else self.x[base + cols] * self.mu_mask[base + cols]
            s = np.bincount(self.m_blk[cols], weights=xv, minlength=6)
            return np.clip(s / MU_SCALE, -1.0, 1.0) * JOINT_LIMIT, cols.size + 6 * 3
        if self.pop:                                                       # torque_j = clip(mean x of live motor-row HNs in block j)
            base = (self.H - 1) * self.W
            cols = np.flatnonzero(self.role[base:] == MOTOR)
            b = self.m_blk[cols]
            s = np.bincount(b, weights=self.x[base + cols], minlength=6)
            n = np.bincount(b, minlength=6)
            return np.where(n > 0, np.clip(s / np.maximum(n, 1), -1.0, 1.0), 0.0), cols.size + 6 * 3
        if not self.pools:
            return self.x[self.motors].copy(), 0
        base = (self.H - 1) * self.W
        cols = np.flatnonzero((self.role[base:] == MOTOR) & (self.m_blk >= 0))
        b = self.m_blk[cols]
        s = np.bincount(b, weights=self.x[base + cols], minlength=6)
        n = np.bincount(b, minlength=6)
        if self.periph_noise:                                              # noisy units: clipped block mean
            return np.where(n > 0, np.clip(s / np.maximum(n, 1), -1.0, 1.0), 0.0), cols.size + 6 * 3
        return np.where(n > 0, s / np.maximum(n, 1), 0.0), cols.size + 6

    def check(self):
        """Invariants (tests): caps, mirror lists consistent, no axons at free cells."""
        cap = np.where(self.role == MOTOR, self.FI_m, self.FI)
        assert (self.in_cnt <= cap).all() and (self.out_cnt <= self.FO).all()
        assert self.in_cnt.sum() == self.out_cnt.sum()
        for j in np.flatnonzero(self.in_cnt):
            assert self.role[j] in (MOTOR, HIDDEN)
            for i in self.in_src[j, : self.in_cnt[j]]:
                assert self.role[i] >= 0 and j in self.out_dst[i, : self.out_cnt[i]]
        assert (self.in_cnt[self.role < 0] == 0).all() and (self.out_cnt[self.role < 0] == 0).all()


def force_fill_CONTROL(net: Net, fanin: int, rng: np.random.Generator):
    """CONTROL ONLY (timing): fill every cell with an HN (pools: role by row) and wire random
    neighbour axons without any agent decision. Breaks the framework; timing/cost only."""
    H, W, R = net.H, net.W, net.R
    free = net.role < 0
    net.role[free] = HIDDEN
    if net.pools:
        net.role[:W][free[:W]] = SENSOR
        net.role[(H - 1) * W:][free[(H - 1) * W:]] = MOTOR
    offs = [(a, b) for a in range(-R, R + 1) for b in range(-R, R + 1) if (a, b) != (0, 0)]
    for j in range(net.C):
        if net.role[j] == SENSOR:
            continue
        y, x = divmod(j, W)
        cand = [(y + a) * W + x + b for a, b in offs if 0 <= y + a < H and 0 <= x + b < W]
        for i in rng.permutation(cand)[:fanin]:
            if net.out_cnt[i] >= net.FO or net.in_cnt[j] >= net.in_src.shape[1]:
                continue
            net.in_src[j, net.in_cnt[j]] = i
            net.in_w[j, net.in_cnt[j]] = rng.normal() * 0.3
            net.in_cnt[j] += 1
            net.out_dst[i, net.out_cnt[i]] = j
            net.out_cnt[i] += 1


@njit
def birth1e_trigger(cells, t, H, W, R, role, und, first, out):
    """birth1e (event-driven): for each cell in `cells` (newborns of step t, or the seed at t = -1):
    if its radius-R neighbourhood holds another live HN it is scheduled to decide at t + 1; otherwise it is
    marked undecided (und). Every undecided live HN within R of a newborn is scheduled at t + 1 (und cleared).
    Touches only windows around the given cells. Returns (n scheduled into out, ops)."""
    n = 0
    fl = 0
    for e in range(cells.shape[0]):
        c = cells[e]
        und[c] = False                                                     # fresh HN in this cell (stale flag dropped)
        first[c] = -1
    for e in range(cells.shape[0]):
        c = cells[e]
        if role[c] < 0:
            continue
        y0, x0 = c // W, c % W
        has = False
        for ey in range(-R, R + 1):
            for ex in range(-R, R + 1):
                yy, x2 = y0 + ey, x0 + ex
                fl += 4
                if (ey == 0 and ex == 0) or yy < 0 or yy >= H or x2 < 0 or x2 >= W:
                    continue
                j = yy * W + x2
                if role[j] < 0:
                    continue
                has = True
                if und[j]:                                                 # waiting neighbour: its first neighbour appeared
                    und[j] = False
                    first[j] = t + 1
                    out[n] = j
                    n += 1
                    fl += 4
        if has:
            if first[c] < 0:
                first[c] = t + 1
                out[n] = c
                n += 1
        else:
            und[c] = True
        fl += 3
    return n, fl


CONTACT_REF = 100                                                          # --contact-dec: refractory (steps) per HN, fixed
CONTACT_NEVER = -(10 ** 9)                                                 # --contact-dec: no triggered call in this HN's life


@njit
def contact_trigger(cells, t, H, W, R, role, quiet, first, t2, b1, ctrig, refr, out):
    """--contact-dec: for each newborn cell of step t, every live non-quiet hidden/motor HN j within radius R
    (Chebyshev window, j != cell) is scheduled for one ordinary decision at t + 1 (ctrig[j] = t + 1, out), unless
    j already decides at t + 1 (first[j] == t + 1, which covers this step's newborns, or birth2's second decision
    first[j] + t2 == t + 1) or j had a triggered call less than refr steps before t + 1. Sensors are never
    triggered. Touches only windows around the newborns. Returns (n scheduled into out, ops)."""
    n = 0
    fl = 0
    for e in range(cells.shape[0]):
        c = cells[e]
        if role[c] < 0:
            continue
        y0, x0 = c // W, c % W
        for ey in range(-R, R + 1):
            for ex in range(-R, R + 1):
                yy, x2 = y0 + ey, x0 + ex
                fl += 4
                if (ey == 0 and ex == 0) or yy < 0 or yy >= H or x2 < 0 or x2 >= W:
                    continue
                j = yy * W + x2
                if (role[j] != MOTOR and role[j] != HIDDEN) or quiet[j]:
                    continue
                fl += 4
                if first[j] == t + 1 or (b1 == 0 and first[j] + t2 == t + 1):
                    continue
                if ctrig[j] != CONTACT_NEVER and t + 1 - ctrig[j] < refr:
                    continue
                ctrig[j] = t + 1
                out[n] = j
                n += 1
                fl += 2
    return n, fl


# ---------------------------------------------------------------------------------------- rf-wire / lat-sig
@njit
def rf_wire_apply(dec, born0, op, slot, t, A1, a1, A2, a2, radii, role, born, m, sens_ch, in_src, in_w, in_cnt,
                  out_dst, out_cnt, H, W, FI, FI_m, FO, wm, rf_t, done, stat):
    """--rf-wire: for each decider n with op RF_WIRE (in id order, after apply_ops): if it is a live hidden/motor HN
    that has not rf-wired in this life (rf_t[i] < born[i]) and is the same HN that decided (born[i] == born0[n],
    born0 = born before apply_ops: a cell freed and refilled this step is skipped), query the genome's head once
    per candidate source j within the Euclidean disc of radius r = radii[slot[n]] (<= RF_RMAX): j live (sensor or HN),
    j != i, out_cnt[j] < FO, not already an input of i. Head input: (dy, dx) / RF_RMAX, class one-hot (sensor channel
    or 6 = HN), m[i] (4); h = tanh(x A1 + a1), o = h A2 + a2. Weight = wm * tanh(o0) (no default weight); keep iff
    o1 > RF_GATE_TH. Kept sources are added in descending gate order until i's fan-in cap. One rf-wire per HN life:
    rf_t[i] = t even if nothing was kept. stat[0] += rf-wires done, stat[1] += candidates queried, stat[2] += axons made.
    Returns the op count (scan, every head MAC x2, selection, writes)."""
    fl = 0
    nmax = (2 * RF_RMAX + 1) ** 2
    cand = np.empty(nmax, np.int64)
    wgt = np.empty(nmax)
    gate = np.empty(nmax)
    xin = np.empty(RF_IN)
    h = np.empty(RF_H)
    for n in range(dec.shape[0]):
        if op[n] != RF_WIRE:
            continue
        i = dec[n]
        fl += 4
        if (role[i] != MOTOR and role[i] != HIDDEN) or born[i] != born0[n] or rf_t[i] >= born[i]:
            continue
        rf_t[i] = t
        stat[0] += 1
        r = radii[slot[n]]
        cap_i = FI_m if role[i] == MOTOR else FI
        y0, x0 = i // W, i % W
        nk = 0
        for ey in range(-r, r + 1):
            for ex in range(-r, r + 1):
                fl += 4
                if ey * ey + ex * ex > r * r or (ey == 0 and ex == 0):
                    continue
                yy, x2 = y0 + ey, x0 + ex
                if yy < 0 or yy >= H or x2 < 0 or x2 >= W:
                    continue
                j = yy * W + x2
                if role[j] < 0 or out_cnt[j] >= FO:
                    continue
                fl += in_cnt[i]
                if _find_in(in_src, in_cnt, i, j) >= 0:
                    continue
                for k in range(RF_IN):
                    xin[k] = 0.0
                xin[0] = ey / RF_RMAX
                xin[1] = ex / RF_RMAX
                c = sens_ch[j] if role[j] == SENSOR else RF_NCLS - 1
                xin[2 + c] = 1.0
                for k in range(4):
                    xin[2 + RF_NCLS + k] = m[i, k]
                for q in range(RF_H):
                    s = a1[q]
                    for k in range(RF_IN):
                        s += xin[k] * A1[k, q]
                    h[q] = np.tanh(s)
                o0, o1 = a2[0], a2[1]
                for q in range(RF_H):
                    o0 += h[q] * A2[q, 0]
                    o1 += h[q] * A2[q, 1]
                fl += RF_CAND_FL
                stat[1] += 1
                if o1 > RF_GATE_TH:
                    cand[nk] = j
                    wgt[nk] = wm * np.tanh(o0)
                    gate[nk] = o1
                    nk += 1
        while nk > 0 and in_cnt[i] < cap_i:                                # highest gate first (ties: scan order)
            b = 0
            for q in range(1, nk):
                if gate[q] > gate[b]:
                    b = q
            fl += nk
            j = cand[b]
            in_src[i, in_cnt[i]] = j
            in_w[i, in_cnt[i]] = wgt[b]
            in_cnt[i] += 1
            out_dst[j, out_cnt[j]] = i
            out_cnt[j] += 1
            stat[2] += 1
            fl += 6
            for q in range(b, nk - 1):
                cand[q] = cand[q + 1]
                wgt[q] = wgt[q + 1]
                gate[q] = gate[q + 1]
            fl += nk - 1 - b
            nk -= 1
        done[RF_WIRE] += 1
        fl += 8
    return fl


@njit
def lat_obs(dec, obs, off, n_lo, t, role, last_op, last_t, H, W, R):
    """--lat-sig: obs[n, off + o] = fraction of the in-grid neighbour cells within R (Chebyshev, excluding self) holding a
    live HN whose last decision (op logit o) was at a step in [t - LAT_T, t). Built only for deciders. Returns ops."""
    fl = 0
    for n in range(dec.shape[0]):
        i = dec[n]
        y, xx = i // W, i % W
        for o in range(n_lo):
            obs[n, off + o] = 0.0
        ncell = 0
        for dy in range(-R, R + 1):
            for dx in range(-R, R + 1):
                if dy == 0 and dx == 0:
                    continue
                yy, x2 = y + dy, xx + dx
                fl += 4
                if yy < 0 or yy >= H or x2 < 0 or x2 >= W:
                    continue
                ncell += 1
                j = yy * W + x2
                if role[j] >= 0 and last_t[j] >= 0 and t - last_t[j] <= LAT_T and last_t[j] < t:
                    obs[n, off + last_op[j]] += 1.0
                    fl += 2
        for o in range(n_lo):
            obs[n, off + o] /= max(ncell, 1)
        fl += n_lo + 2
    return fl
