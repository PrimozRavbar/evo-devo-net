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
N_OPS = 8
BUNDLE = 8                                                                 # WIRE: up to 8 axons per decision
OBS_DIM = 22
W_MAX = 3.0                                                                # fixed declared weight bound
B_MAX = 1.0                                                                # fixed declared bias bound (= tanh range of amount)
EDIT_SCALE = 0.5                                                           # EDIT_W: w += 0.5 * amount
WIRE_SCALE = 1.0                                                           # WIRE: w = 1.0 * amount
N_SLOTS = 3                                                                # own outgoing axons in view


# ---------------------------------------------------------------------------------------- kernels
@njit
def forward(x, xn, role, bias, in_src, in_w, in_cnt):
    """One hop: xn[i] = tanh(bias + sum w x[src]) for motors and hidden; sensors keep their clamp.
    Returns the forward flops (2 per axon, 1 per neuron for the tanh)."""
    C = x.shape[0]
    fl = 0
    for i in range(C):
        r = role[i]
        if r == SENSOR:
            xn[i] = x[i]
        elif r < 0:
            xn[i] = 0.0
        else:
            s = bias[i]
            n = in_cnt[i]
            for k in range(n):
                s += in_w[i, k] * x[in_src[i, k]]
            xn[i] = np.tanh(s)
            fl += 2 * n + 1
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
              H, W, R, FI, FO, t, T_g, base, dopamine):
    """Local observation of each deciding HN (+ dopamine). Returns flops (reads/compares counted)."""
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
        for s in range(N_SLOTS):
            o[10 + 2 * s] = 0.0
            o[11 + 2 * s] = 0.0
            if s < oc:
                j = out_dst[i, (base + s) % oc]
                for k in range(in_cnt[j]):
                    fl += 1
                    if in_src[j, k] == i:
                        o[10 + 2 * s] = in_w[j, k] / W_MAX
                        break
                o[11 + 2 * s] = ema_m[j]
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
def apply_ops(dec, op, slot, dy, dx, amt, x, ema_m, ema_v, bias, born, role, in_src, in_w, in_cnt,
              out_dst, out_cnt, H, W, R, FI, FO, t, base, done, quiet):
    """Apply each decider's sampled op in id order. Invalid ops are no-ops. done[op] counts the
    ops that changed the net. This is the only function that writes the net after the seed.
    Returns its own op count (checks, scans, searches, writes)."""
    fl = 0
    for n in range(dec.shape[0]):
        i = dec[n]
        fl += 3
        if role[i] < 0:                                                    # died earlier in this batch
            continue
        o = op[n]
        a = amt[n]
        if o == EDIT_W or o == CUT:
            oc = out_cnt[i]
            if oc == 0 or slot[n] >= oc:
                continue
            j = out_dst[i, (base + slot[n]) % oc]
            if o == EDIT_W:
                fl += in_cnt[j] + 4
                k = _find_in(in_src, in_cnt, j, i)
                w = in_w[j, k] + EDIT_SCALE * a
                in_w[j, k] = min(max(w, -W_MAX), W_MAX)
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
        elif o == WIRE:                                                    # bundle: up to BUNDLE axons in the chosen sector
            sy, sx = dy[n], dx[n]
            if sy == 0 and sx == 0:
                continue
            y0, x0 = i // W, i % W
            w = min(max(WIRE_SCALE * a, -W_MAX), W_MAX)
            made = 0
            for ey in range(-R, R + 1):                                    # fixed row-major scan of the sector
                for ex in range(-R, R + 1):
                    fl += 4
                    if made >= BUNDLE or out_cnt[i] >= FO:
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
                    if in_cnt[j] >= FI or _find_in(in_src, in_cnt, j, i) >= 0:
                        continue
                    in_src[j, in_cnt[j]] = i
                    in_w[j, in_cnt[j]] = w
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
            role[c] = HIDDEN                                               # fixed initial values, no axons
            bias[c] = 0.0
            x[c] = 0.0
            ema_m[c] = 0.0
            ema_v[c] = 0.0
            born[c] = t
            quiet[c] = False
            in_cnt[c] = 0
            out_cnt[c] = 0
            done[o] += 1
            fl += 8
        elif o == DIE:
            if role[i] != HIDDEN:
                continue
            while in_cnt[i] > 0:
                fl += _remove_axon(in_src[i, in_cnt[i] - 1], i, in_src, in_w, in_cnt, out_dst, out_cnt)
            while out_cnt[i] > 0:
                fl += _remove_axon(i, out_dst[i, out_cnt[i] - 1], in_src, in_w, in_cnt, out_dst, out_cnt)
            role[i] = FREE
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
    return fl


# ---------------------------------------------------------------------------------------- the net
class Net:
    def __init__(self, H: int, W: int, R: int, FI: int, FO: int, n_hidden0: int = 16):
        self.H, self.W, self.R, self.FI, self.FO = H, W, R, FI, FO
        C = H * W
        self.C = C
        self.role = np.full(C, FREE, np.int8)
        self.bias = np.zeros(C)
        self.x = np.zeros(C)
        self.xn = np.zeros(C)
        self.ema_m = np.zeros(C)
        self.ema_v = np.zeros(C)
        self.born = np.zeros(C, np.int64)
        self.in_src = np.full((C, FI), -1, np.int32)
        self.in_w = np.zeros((C, FI))
        self.in_cnt = np.zeros(C, np.int32)
        self.out_dst = np.full((C, FO), -1, np.int32)
        self.out_cnt = np.zeros(C, np.int32)
        self.quiet = np.zeros(C, np.bool_)                                 # QUIESCE'd: no more decisions
        # the fixed seed: sensors on row 0, motors on row H-1 (centred), hidden block at the centre
        cx = W // 2
        self.sensors = np.array([0 * W + cx - 8 + k for k in range(17)], np.int64)
        self.motors = np.array([(H - 1) * W + cx - 3 + k for k in range(6)], np.int64)
        side = int(np.ceil(np.sqrt(n_hidden0)))
        cy = H // 2
        hid = [(cy - side // 2 + k // side) * W + cx - side // 2 + k % side for k in range(n_hidden0)]
        self.role[self.sensors] = SENSOR
        self.role[self.motors] = MOTOR
        self.role[np.array(hid, np.int64)] = HIDDEN

    def n_alive(self) -> int:
        return int((self.role >= 0).sum())

    def n_axons(self) -> int:
        return int(self.in_cnt.sum())

    def snapshot(self):
        return tuple(a.copy() for a in (self.role, self.bias, self.in_src, self.in_w, self.in_cnt,
                                        self.out_dst, self.out_cnt))

    def step(self, sensor_x: np.ndarray) -> int:
        """Clamp sensors, one hop for everyone else. Returns forward flops."""
        self.x[self.sensors] = sensor_x
        fl = forward(self.x, self.xn, self.role, self.bias, self.in_src, self.in_w, self.in_cnt)
        self.x, self.xn = self.xn, self.x
        return fl

    def motor_out(self) -> np.ndarray:
        return self.x[self.motors].copy()

    def check(self):
        """Invariants (tests): caps, mirror lists consistent, no axons at free cells."""
        assert (self.in_cnt <= self.FI).all() and (self.out_cnt <= self.FO).all()
        assert self.in_cnt.sum() == self.out_cnt.sum()
        for j in np.flatnonzero(self.in_cnt):
            assert self.role[j] in (MOTOR, HIDDEN)
            for i in self.in_src[j, : self.in_cnt[j]]:
                assert self.role[i] >= 0 and j in self.out_dst[i, : self.out_cnt[i]]
        assert (self.in_cnt[self.role < 0] == 0).all() and (self.out_cnt[self.role < 0] == 0).all()


def force_fill_CONTROL(net: Net, fanin: int, rng: np.random.Generator):
    """CONTROL ONLY (timing): fill every cell with a hidden HN and wire random neighbour axons
    without any agent decision. Breaks the framework; used only to time the forward at large N."""
    H, W, R = net.H, net.W, net.R
    free = net.role < 0
    net.role[free] = HIDDEN
    offs = [(a, b) for a in range(-R, R + 1) for b in range(-R, R + 1) if (a, b) != (0, 0)]
    for j in range(net.C):
        if net.role[j] == SENSOR:
            continue
        y, x = divmod(j, W)
        cand = [(y + a) * W + x + b for a, b in offs if 0 <= y + a < H and 0 <= x + b < W]
        for i in rng.permutation(cand)[:fanin]:
            if net.out_cnt[i] >= net.FO or net.in_cnt[j] >= net.FI:
                continue
            net.in_src[j, net.in_cnt[j]] = i
            net.in_w[j, net.in_cnt[j]] = rng.normal() * 0.3
            net.in_cnt[j] += 1
            net.out_dst[i, net.out_cnt[i]] = j
            net.out_cnt[i] += 1
