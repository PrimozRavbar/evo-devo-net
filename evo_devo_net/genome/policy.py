"""The shared policy (the genome): obs -> tanh(hidden) -> heads {op, own-axon slot, dy, dx, amount}.
Every HN runs the same parameters on its own local observation. Sampling uses counter-based random
numbers keyed by (episode seed, step, HN id, draw) so the + and - members of an antithetic pair
share all randomness (common random numbers)."""
from __future__ import annotations

import numpy as np
from numba import njit, types
from numba.extending import intrinsic

from .net import N_OPS, N_SLOTS, OBS_DIM, RF_H, RF_HEAD_P, RF_IN, SF_HEADS

TAG_K_STREAM, TAG_E_STREAM = 2, 3                                         # --io-tag: rng [seed, 999, 2] tag-key head, [seed, 999, 3] e head (sf_init)
SF_INIT_STREAM = 1                                                         # --sf-init: rng [seed, 999, 1] for Wsf (main init uses [seed, 999])
AMT_NOISE = 0.3                                                            # fixed exploration noise of the amount
_M = (1 << 64) - 1


class PolicySpec:
    def __init__(self, hidden: int = 16, R: int = 2, obs_dim: int = OBS_DIM, n_ops: int = N_OPS, n_extra: int = 0,
                 n_count: int = 0, rf_head: int = 0, n_sf: int = 0, n_tag: int = 0, tag_e: int = 0):
        self.staged = 0                                                    # --staged-heads: op head first, then only the chosen op's arg heads
        self.icdf = 0                                                      # --icdf-sample: one uniform per categorical (inverse CDF)
        self.needs = None                                                  # staged: {group: bool (n_ops,)} arg heads each op logit consumes
        self.n_count = n_count                                             # 1: extra last output = WIRE count head (tanh, no noise)
        self.op_allow = None                                               # --op-set: bool mask of choosable ops (None: all)
        self.obs_dim, self.hidden, self.R = obs_dim, hidden, R
        self.n_ops, self.n_extra = n_ops, n_extra                          # morph: 10 ops, 10 extra outputs (m 4, key 6)
        self.nd = 2 * R + 1
        self.n_out = n_ops + N_SLOTS + 2 * self.nd + 1 + n_extra + n_count
        self.shapes = [(obs_dim, hidden), (hidden,), (hidden, self.n_out), (self.n_out,)]
        self.rf_head = int(rf_head)                                        # --rf-wire: receptive-field head (RF_HEAD_P params) appended
        if self.rf_head:
            self.shapes = self.shapes + [(RF_IN, RF_H), (RF_H,), (RF_H, 2), (2,)]
        assert not (self.rf_head and n_sf), "sf_wire: not with rf_wire"
        self.n_sf = int(n_sf)                                              # --sf-wire: 3 heads (b, c, d) = tanh(h Wsf + bsf), appended last
        self.sf_init = 0                                                   # --sf-init 1: Wsf ~ N(0,1)/sqrt(hidden) (as W2), bsf 0
        self.sf_k = len(self.shapes)                                       # index of Wsf in shapes; Wsf, bsf zero-initialised
        if self.n_sf:
            assert self.n_sf == SF_HEADS
            self.shapes = self.shapes + [(hidden, self.n_sf), (self.n_sf,)]
        self.n_tag, self.tag_e = int(n_tag), int(tag_e)                    # --io-tag D: tag-key head kt (D, linear), e head (D, tanh; sf_wire)
        assert not self.tag_e or (self.n_tag and self.n_sf), "tag_e: needs io_tag and sf_wire"
        self.tag_k = len(self.shapes)                                      # index of Wkt in shapes (appended after the sf heads)
        if self.n_tag:
            self.shapes = self.shapes + [(hidden, self.n_tag), (self.n_tag,)]
            if self.tag_e:
                self.shapes = self.shapes + [(hidden, self.n_tag), (self.n_tag,)]
        self.P = sum(int(np.prod(s)) for s in self.shapes)
        assert not self.rf_head or self.P == sum(int(np.prod(s)) for s in self.shapes[:4]) + RF_HEAD_P
        self.n_u = n_ops + N_SLOTS + 2 * self.nd + 2                       # uniforms per decision
        # flops per decision: 2 per weight, 1 per hidden tanh, 3 per sampled logit (Gumbel), ~6 amount
        self.flops = 2 * (obs_dim * hidden + hidden * self.n_out) + hidden + self.n_out \
            + 3 * (n_ops + N_SLOTS + 2 * self.nd) + 6 + 2 * n_extra + 2 * n_count \
            + 12 * self.n_u + 20                                           # hash_uniform (~12 int ops each) + Box-Muller
        self.sf_flops = (2 * hidden + 2) * self.n_sf                       # sf heads per decision: MACs, bias, tanh
        self.flops += self.sf_flops
        self.tk_flops = (2 * hidden + 1) * self.n_tag                      # tag-key head per decision: MACs, bias
        self.te_flops = (2 * hidden + 2) * self.n_tag if self.tag_e else 0  # e head: MACs, bias, tanh
        self.flops += self.tk_flops + self.te_flops

    def init(self, seed: int) -> np.ndarray:
        rng = np.random.default_rng([seed, 999])
        parts = []
        for q, s in enumerate(self.shapes):
            if self.n_tag and q >= self.tag_k:                             # tag heads: separate streams (other params unchanged)
                if len(s) == 1:
                    parts.append(np.zeros(s))
                elif q == self.tag_k:                                      # tag-key head: like the other output heads
                    parts.append(np.random.default_rng([seed, 999, TAG_K_STREAM]).standard_normal(s).ravel() / np.sqrt(s[0]))
                elif self.sf_init:                                         # e head: random under sf_init, else zero
                    parts.append(np.random.default_rng([seed, 999, TAG_E_STREAM]).standard_normal(s).ravel() / np.sqrt(s[0]))
                else:
                    parts.append(np.zeros(s).ravel())
                continue
            if self.n_sf and q >= self.sf_k:                               # sf heads: zero, or (sf_init) like the other output heads
                if self.sf_init and len(s) == 2:                           # from a separate stream: other params unchanged
                    parts.append(np.random.default_rng([seed, 999, SF_INIT_STREAM]).standard_normal(s).ravel() / np.sqrt(s[0]))
                else:
                    parts.append(np.zeros(s).ravel())
                continue
            parts.append(rng.standard_normal(s).ravel() / np.sqrt(s[0]) if len(s) == 2 else np.zeros(s))
        return np.concatenate(parts)

    def sf_heads(self, theta, h):
        """--sf-wire heads (b, c, d) = tanh(h Wsf + bsf) for hidden activations h (n, hidden)."""
        Ws, bs = self.unpack(theta)[self.sf_k:self.sf_k + 2]
        return np.tanh(h @ Ws + bs)

    def tag_heads(self, theta, h):
        """--io-tag heads: kt = h Wkt + bkt (n, D); e = tanh(h We + be) (n, D) if tag_e else None."""
        ps = self.unpack(theta)
        kt = h @ ps[self.tag_k] + ps[self.tag_k + 1]
        e = np.tanh(h @ ps[self.tag_k + 2] + ps[self.tag_k + 3]) if self.tag_e else None
        return kt, e

    def unpack(self, theta):
        out, k = [], 0
        for s in self.shapes:
            n = int(np.prod(s))
            out.append(theta[k:k + n].reshape(s))
            k += n
        return out

    def head(self, theta):
        """--rf-wire head (A1, a1, A2, a2): part of the shared genome, perturbed by ES with the rest."""
        assert self.rf_head
        return [np.ascontiguousarray(a) for a in self.unpack(theta)[4:]]

    def act(self, theta, obs, u, extra: bool = False):
        """obs (n, obs_dim), u (n, n_u) uniforms -> op, slot, dy, dx, amount (+ m_out (n, 4) in [-1, 1],
        key (n, 6) if extra)."""
        W1, b1, W2, b2 = self.unpack(theta)[:4]
        h = np.tanh(obs @ W1 + b1)
        z = h @ W2 + b2
        g = -np.log(-np.log(u[:, :-2]))                                    # Gumbel noise
        a, k = 0, 0
        res = []
        for size in (self.n_ops, N_SLOTS, self.nd, self.nd):
            v = z[:, a:a + size] + g[:, a:a + size]
            if a == 0 and self.op_allow is not None:                       # masked ops are never chosen
                v = np.where(self.op_allow, v, -np.inf)
            res.append(np.argmax(v, 1))
            a += size
        op, slot, iy, ix = res
        normal = np.sqrt(-2 * np.log(u[:, -2])) * np.cos(2 * np.pi * u[:, -1])
        amt = np.tanh(z[:, a] + AMT_NOISE * normal)
        out = (op.astype(np.int64), slot.astype(np.int64), iy - self.R, ix - self.R, amt)
        if extra:
            ex = z[:, a + 1:]
            out = out + (np.ascontiguousarray(np.tanh(ex[:, :4])), np.ascontiguousarray(ex[:, 4:10]))
        if self.n_count:                                                   # WIRE count head in [-1, 1] (last output)
            out = out + (np.tanh(z[:, -1]),)
        if self.n_sf:                                                      # sf heads (n, 3), after the count head
            out = out + (self.sf_heads(theta, h),)
        if self.n_tag:                                                     # tag-key head (n, D), then e head (n, D), last
            kt, e = self.tag_heads(theta, h)
            out = out + (kt,) + ((e,) if self.tag_e else ())
        return out

    # ------------------------------------------------------------------ staged heads / inverse-CDF sampling
    GROUPS = ("slot", "dy", "dx", "amt", "m", "key", "cnt", "sf", "tkey", "te")

    def _cols(self):
        """Output columns of z and uniform columns of each group (fixed layout, same as act)."""
        o, nd = self.n_ops, self.nd
        a = o + N_SLOTS + 2 * nd                                           # amount column
        zc = dict(op=np.arange(o), slot=np.arange(o, o + N_SLOTS), dy=np.arange(o + N_SLOTS, o + N_SLOTS + nd),
                  dx=np.arange(o + N_SLOTS + nd, a), amt=np.array([a]))
        if self.n_extra:
            zc["m"] = np.arange(a + 1, a + 5)
            zc["key"] = np.arange(a + 5, a + 1 + self.n_extra)
        if self.n_count:
            zc["cnt"] = np.array([self.n_out - 1])
        return zc

    def act_staged(self, theta, obs, ufn, extra: bool = False):
        """Same outputs as act (same distributions; bit-identical with Gumbel), evaluated as executed:
        staged: hidden layer + op head (allowed op logits only), sample op, then only the argument heads the chosen
        op consumes (self.needs); heads an op does not consume are returned as placeholders (slot 0, dy=dx 0,
        amount 0, m/key 0, count -1) that apply_ops never reads for that op. Not staged: all heads (icdf only).
        icdf: one uniform per categorical (column = the group's first uniform column), inverse CDF of softmax.
        ufn(rows, cols) -> (uniforms (len(rows), len(cols)), number of hashed values). Returns (outputs, flops)."""
        W1, b1, W2, b2 = self.unpack(theta)[:4]
        n, hd = obs.shape[0], self.hidden
        h = np.tanh(obs @ W1 + b1)
        fl = n * (2 * self.obs_dim * hd + 2 * hd)                          # MACs, bias, tanh
        st = bool(self.staged)
        full = (not st) or n == 1                                          # n == 1: numpy uses gemv; keep the full product (counted)
        if full:
            zf = h @ W2 + b2
            fl += n * self.n_out * (2 * hd + 1)
        zc = self._cols()
        cnt = [fl]

        def head(rows, cols):
            if full:
                return zf[np.ix_(rows, cols)]
            cnt[0] += rows.size * cols.size * (2 * hd + 1)
            return _heads(h, W2, b2, rows.astype(np.int64), cols.astype(np.int64))

        def sample(rows, g, lc):                                           # lc: local logit indices of group g (sorted)
            cols = zc[g][lc]
            v = head(rows, cols)
            k = cols.size
            if self.icdf:
                u, nh = ufn(rows, zc[g][:1])
                e = np.exp(v - v.max(1, keepdims=True))
                c = np.cumsum(e, 1)
                idx = np.minimum((c < u * c[:, -1:]).sum(1), k - 1)
                cnt[0] += rows.size * (5 * k + 2) + 12 * nh
            else:
                u, nh = ufn(rows, cols)
                idx = np.argmax(v + -np.log(-np.log(u)), 1)
                cnt[0] += rows.size * 3 * k + 12 * nh
            return lc[idx]

        rows = np.arange(n)
        allow = np.arange(self.n_ops) if self.op_allow is None else np.flatnonzero(self.op_allow)
        op = sample(rows, "op", allow)                                     # staged: masked op logits never computed
        nd_ = self.needs if st else None
        need = (lambda g: np.flatnonzero(nd_[g][op])) if st else (lambda g: rows)
        if st:
            cnt[0] += n * len([g for g in self.GROUPS if g in nd_])         # need lookups
        slot = np.zeros(n, np.int64)
        iy = np.full(n, self.R, np.int64)
        ix = np.full(n, self.R, np.int64)
        for g, arr in (("slot", slot), ("dy", iy), ("dx", ix)):
            r = need(g)
            if r.size:
                arr[r] = sample(r, g, np.arange(zc[g].size))
        amt = np.zeros(n)
        r = need("amt")
        if r.size:
            za = head(r, zc["amt"])[:, 0]
            u, nh = ufn(r, np.array([self.n_u - 2, self.n_u - 1]))
            normal = np.sqrt(-2 * np.log(u[:, 0])) * np.cos(2 * np.pi * u[:, 1])
            amt[r] = np.tanh(za + AMT_NOISE * normal)
            cnt[0] += r.size * (6 + 20) + 12 * nh
        out = (op.astype(np.int64), slot, iy - self.R, ix - self.R, amt)
        if extra:
            mo, ky = np.zeros((n, 4)), np.zeros((n, self.n_extra - 4))
            r = need("m")
            if r.size:
                mo[r] = np.tanh(head(r, zc["m"]))
                cnt[0] += r.size * 4 * 2
            r = need("key")
            if r.size:
                ky[r] = head(r, zc["key"])
                cnt[0] += r.size * ky.shape[1] * 2
            out = out + (mo, ky)
        if self.n_count:
            c = np.full(n, -1.0)
            r = need("cnt")
            if r.size:
                c[r] = np.tanh(head(r, zc["cnt"])[:, 0])
                cnt[0] += r.size * 2
            out = out + (c,)
        if self.n_sf:                                                      # sf heads only for rows whose op consumes them (WIRE)
            sfo = np.zeros((n, self.n_sf))
            r = need("sf")
            if r.size:
                if full:                                                   # same product as act (gemv for n == 1)
                    sfo[r] = self.sf_heads(theta, h)[r]
                else:                                                      # dgemm per-element order, as the other heads
                    Ws, bs = self.unpack(theta)[self.sf_k:self.sf_k + 2]
                    sfo[r] = np.tanh(_heads(h, Ws, bs, r.astype(np.int64), np.arange(self.n_sf, dtype=np.int64)))
                cnt[0] += r.size * self.sf_flops
            out = out + (sfo,)
        if self.n_tag:                                                     # tag heads only for rows whose op consumes them (WIRE)
            ps = self.unpack(theta)
            blocks = [("tkey", self.tag_k, False, self.tk_flops)] + ([("te", self.tag_k + 2, True, self.te_flops)] if self.tag_e else [])
            for g, q, th, fq in blocks:
                o_ = np.zeros((n, self.n_tag))
                r = need(g)
                if r.size:
                    if full:                                               # same product as act (gemv for n == 1)
                        v = (h @ ps[q] + ps[q + 1])[r]
                    else:
                        v = _heads(h, ps[q], ps[q + 1], r.astype(np.int64), np.arange(self.n_tag, dtype=np.int64))
                    o_[r] = np.tanh(v) if th else v
                    cnt[0] += r.size * fq
                out = out + (o_,)
        return out, int(cnt[0])


def blas_order_ok(hidden: int, n_out: int, trials: int = 20) -> bool:
    """True if _heads reproduces numpy's h @ W2 + b2 bit for bit (>= 2 rows) on random probes of this shape
    (OpenBLAS Haswell dgemm: one FMA chain per element for hidden <= 15; not for 16+)."""
    rng = np.random.default_rng([hidden, n_out, 7])
    for _ in range(trials):
        n = int(rng.integers(2, 64))
        h = np.tanh(rng.standard_normal((n, hidden)))
        W, b = 3 * rng.standard_normal((hidden, n_out)), rng.standard_normal(n_out)
        r, c = np.arange(n), np.arange(n_out)
        if not np.array_equal(h @ W + b, _heads(h, W, b, r, c)):
            return False
    return True


@intrinsic
def _fma(typingctx, a, b, c):
    """Fused multiply-add (llvm.fma.f64, one rounding), as OpenBLAS dgemm's kernel."""
    sig = types.float64(types.float64, types.float64, types.float64)

    def codegen(context, builder, signature, args):
        from llvmlite import ir
        from numba.core import cgutils
        d = ir.DoubleType()
        fn = cgutils.get_or_insert_function(builder.module, ir.FunctionType(d, [d, d, d]), "llvm.fma.f64")
        return builder.call(fn, args)
    return sig, codegen


@njit(cache=True)
def _heads(h, W2, b2, rows, cols):
    """z[rows, cols] of h @ W2 + b2 with OpenBLAS dgemm's per-element order for >= 2 rows (FMA chain over k from 0,
    then + bias), so staged logits equal the full product bit for bit (checked in tests)."""
    out = np.empty((rows.size, cols.size))
    for i in range(rows.size):
        for c in range(cols.size):
            a = 0.0
            for k in range(h.shape[1]):
                a = _fma(h[rows[i], k], W2[k, cols[c]], a)
            out[i, c] = a + b2[cols[c]]
    return out


def hash_uniform(seed: int, t: int, ids: np.ndarray, n: int, cols=None) -> np.ndarray:
    """Uniforms in (0, 1), shape (len(ids), n), a pure function of (seed, t, id, draw).
    cols (optional): only these draw indices (shape (len(ids), len(cols))); same values as the full call's columns."""
    key = ((seed * 0x9E3779B97F4A7C15) ^ (t * 0xC2B2AE3D27D4EB4F) ^ 0x165667B19E3779F9) & _M
    d = np.arange(n, dtype=np.uint64) if cols is None else np.asarray(cols, dtype=np.uint64)
    z = np.uint64(key) + ids.astype(np.uint64)[:, None] * np.uint64(0xD6E8FEB86659FD93) \
        + d[None, :] * np.uint64(0x9E3779B97F4A7C15)
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    z = z ^ (z >> np.uint64(31))
    return ((z >> np.uint64(11)).astype(np.float64) + 0.5) * (1.0 / (1 << 53))
