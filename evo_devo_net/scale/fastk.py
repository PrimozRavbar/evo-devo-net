"""CPU kernels (numba) for the hot paths of the cheetah segment. Engineering only: each kernel computes exactly
what the torch code it replaces computed (same float32 operations, same summation order), with fewer passes over
memory and no per-call index building. Learning rules are unchanged."""
import numpy as np
import torch

try:
    import numba as nb
    HAVE_NUMBA = True
except ImportError:                                                        # no numba: the callers keep the torch paths
    HAVE_NUMBA = False

    class nb:                                                              # (decorator stub so the module imports)
        @staticmethod
        def njit(*a, **k):
            return (lambda f: f) if not (a and callable(a[0])) else a[0]

F32 = np.float32


@nb.njit(cache=True, nogil=True, boundscheck=False)
def _credit_z(E, dst, K, P, Q, S, zbuf, ss_out, cnt_out):
    """Per owner row i, its existing axons in slot order (the flat order of the live axons):
    z = sum_s P[s,i] Q[s,dst] (sequential, as sampled_addmm for S <= 7) into zbuf (compact); ss = sum z^2
    (sequential; the empty slots add exact zeros). Branch-free over the slots."""
    BN = E.shape[0] // K
    c = 0
    for i in range(BN):
        base = i * K
        c0 = c
        ss = F32(0.0)
        for k in range(K):
            j = base + k
            e = E[j] != 0
            d = dst[j]
            z = P[0, i] * Q[0, d]
            for s in range(1, S):
                z = z + P[s, i] * Q[s, d]
            z = z if e else F32(0.0)
            ss = ss + z * z
            zbuf[c] = z
            c += 1 if e else 0
        ss_out[i] = ss
        cnt_out[i] = c - c0
    return c


@nb.njit(cache=True, nogil=True, boundscheck=False)
def _credit_apply(E, K, zbuf, rp, dW, has_dw, zobs, znf, er, cr_out, st):
    """zn = z / rp[owner]; cr = sum dW zn (sequential; empty slots add exact zeros); z_obs += er (zn - z_obs) on the
    axons; znf = zn (0 off the axons); dW = 0. st (float64): n, sum a, sum zn, sum a^2, sum zn^2, sum a zn (the logged
    consistency diagnostic). Branch-free over the slots."""
    BN = E.shape[0] // K
    n = 0
    sa = 0.0
    sz = 0.0
    saa = 0.0
    szz = 0.0
    saz = 0.0
    c = 0
    zero = F32(0.0)
    for i in range(BN):
        base = i * K
        r = rp[i]
        cr = F32(0.0)
        for k in range(K):
            j = base + k
            e = E[j] != 0
            zn = zbuf[c] / r
            zn = zn if e else zero
            c += 1 if e else 0
            if has_dw:
                cr = cr + dW[j] * zn
                dW[j] = zero
            a = zobs[j]
            zobs[j] = (a + er * (zn - a)) if e else a
            znf[j] = zn
            af = np.float64(a) if e else 0.0
            zf = np.float64(zn)
            sa += af
            sz += zf
            saa += af * af
            szz += zf * zf
            saz += af * zf
            n += 1 if e else 0
        cr_out[i] = cr
    st[0] = n
    st[1] = sa
    st[2] = sz
    st[3] = saa
    st[4] = szz
    st[5] = saz


@nb.njit(cache=True, nogil=True, boundscheck=False)
def _own_rows(E, dst, K, cap, rows, nrow, ok, od):
    """Each owner's existing slots (ascending: the flat order of the live axons) and their targets, rows given.
    Returns False if a row does not fit cap."""
    for r in range(rows.shape[0]):
        i = rows[r]
        base = i * K
        o = i * cap
        m = 0
        for k in range(K):
            if E[base + k]:
                if m >= cap:
                    return False
                ok[o + m] = k
                od[o + m] = dst[base + k]
                m += 1
        nrow[i] = m
    return True


@nb.njit(cache=True, nogil=True, boundscheck=False)
def _credit_z2(nrow, od, cap, P, Q, S, zbuf, ss_out):
    """Per owner row i, its existing axons (the flat order of the live axons): z = sum_s P[s,i] Q[s,dst] (sequential,
    as sampled_addmm for S <= 7) into zbuf (compact); ss = sum z^2 (sequential)."""
    c = 0
    for i in range(nrow.shape[0]):
        o = i * cap
        ss = F32(0.0)
        for m in range(nrow[i]):
            d = od[o + m]
            z = P[0, i] * Q[0, d]
            for s in range(1, S):
                z = z + P[s, i] * Q[s, d]
            zbuf[c] = z
            ss = ss + z * z
            c += 1
        ss_out[i] = ss
    return c


@nb.njit(cache=True, nogil=True, boundscheck=False)
def _credit_apply2(nrow, ok, cap, K, zbuf, rp, dW, dirty, zobs, znf, er, cr_out, st):
    """zn = z / rp[owner]; cr = sum dW zn (sequential); z_obs += er (zn - z_obs); znf = zn; dW = 0, on the existing
    axons (the callers zero znf / dW where axons went). dirty[i]: row i's dW may be nonzero (elsewhere it is all zero
    and its sum is +0, as summing the zero products gives). st (float64): n, sum a, sum zn, sum a^2, sum zn^2,
    sum a zn (the logged consistency diagnostic)."""
    n = 0
    sa = 0.0
    sz = 0.0
    saa = 0.0
    szz = 0.0
    saz = 0.0
    c = 0
    for i in range(nrow.shape[0]):
        o = i * cap
        base = i * K
        r = rp[i]
        cr = F32(0.0)
        if dirty[i]:
            for m in range(nrow[i]):
                j = base + ok[o + m]
                cr = cr + dW[j] * (zbuf[c + m] / r)
                dW[j] = F32(0.0)
        for m in range(nrow[i]):
            j = base + ok[o + m]
            zn = zbuf[c] / r
            c += 1
            a = zobs[j]
            zobs[j] = a + er * (zn - a)
            znf[j] = zn
            af = np.float64(a)
            zf = np.float64(zn)
            sa += af
            sz += zf
            saa += af * af
            szz += zf * zf
            saz += af * zf
        n += nrow[i]
        cr_out[i] = cr
    st[0] = n
    st[1] = sa
    st[2] = sz
    st[3] = saa
    st[4] = szz
    st[5] = saz


@nb.njit(cache=True, nogil=True)
def _csr_full(E, dst, W, K, BN, cnt, crow, rel, cf, col, val):
    """Existing axons grouped by target (stable in flat index), the target's row offset of each axon."""
    for t in range(BN):
        cnt[t] = 0
    for a in range(E.shape[0]):
        if E[a]:
            cnt[dst[a]] += 1
    crow[0] = 0
    for t in range(BN):
        crow[t + 1] = crow[t] + cnt[t]
    fill = np.zeros(BN, dtype=np.int32)
    for a in range(E.shape[0]):
        if E[a]:
            t = dst[a]
            p = crow[t] + fill[t]
            rel[a] = fill[t]
            fill[t] += 1
            cf[p] = a
            col[p] = a // K
            val[p] = W[a]
        else:
            rel[a] = -1


@nb.njit(cache=True, nogil=True)
def _csr_diff(E, Ec, rows, K, added, removed, nadd_rem):
    """Compare E with the copy Ec on the given rows (ascending): the axons that came (ascending) and went; Ec := E."""
    na = 0
    nr = 0
    for r in range(rows.shape[0]):
        base = rows[r] * K
        for k in range(K):
            a = base + k
            e = E[a]
            if e != Ec[a]:
                if e:
                    added[na] = a
                    na += 1
                else:
                    removed[nr] = a
                    nr += 1
                Ec[a] = e
    nadd_rem[0] = na
    nadd_rem[1] = nr


@nb.njit(cache=True, nogil=True)
def _csr_restructure(dst, K, BN, cnt, crow, rel, cf, col, val, added, removed, scf, scol, sval, A_old):
    """Drop the removed axons from their target rows (the rest keep their order) and append the added ones at the end
    of their target's row (added: sorted by target, ascending flat index within a target). In place: the rows from the
    first changed target on are copied through scratch."""
    t0 = BN
    hit = np.zeros(BN, dtype=np.uint8)                                   # rows with removals: their offsets change
    for q in range(removed.shape[0]):
        a = removed[q]
        t = dst[a]
        cf[crow[t] + rel[a]] = -1
        rel[a] = -1
        hit[t] = 1
        if t < t0:
            t0 = t
    for q in range(added.shape[0]):
        t = dst[added[q]]
        if t < t0:
            t0 = t
    if t0 >= BN:
        return A_old
    p0 = crow[t0]
    m = A_old - p0
    for p in range(m):
        scf[p] = cf[p0 + p]
        scol[p] = col[p0 + p]
        sval[p] = val[p0 + p]
    w = p0
    q = 0
    nadd = added.shape[0]
    while q < nadd and dst[added[q]] < t0:
        q += 1
    for t in range(t0, BN):
        lo = crow[t] - p0
        hi = crow[t + 1] - p0
        crow[t] = w
        off = 0
        if hit[t]:
            for p in range(lo, hi):
                a = scf[p]
                if a >= 0:
                    cf[w] = a
                    col[w] = scol[p]
                    val[w] = sval[p]
                    rel[a] = off
                    off += 1
                    w += 1
        else:
            for p in range(lo, hi):
                cf[w] = scf[p]
                col[w] = scol[p]
                val[w] = sval[p]
                w += 1
            off = hi - lo
        while q < nadd and dst[added[q]] == t:
            a = added[q]
            cf[w] = a
            col[w] = a // K
            val[w] = F32(0.0)                                              # (set by the value patch)
            rel[a] = off
            off += 1
            w += 1
            q += 1
        cnt[t] = off
    crow[BN] = w
    return w


@nb.njit(cache=True, nogil=True)
def _csr_patch(E, dst, W, rows, K, crow, rel, val):
    """Values of the existing axons of the given rows (W changed there)."""
    for r in range(rows.shape[0]):
        base = rows[r] * K
        for k in range(K):
            a = base + k
            if E[a]:
                val[crow[dst[a]] + rel[a]] = W[a]


@nb.njit(cache=True, nogil=True)
def _out_price(pf, crow, col, out):
    """out[src] += p[t] over the incoming axons of each priced target t (t ascending, row order)."""
    for t in range(pf.shape[0]):
        p = pf[t]
        if p != 0:
            for j in range(crow[t], crow[t + 1]):
                out[col[j]] += p


@nb.njit(cache=True, nogil=True, boundscheck=False)
def _fac_rows(az, am, nbr, rows, N, K, corr, amj):
    """Per decider row (global index b*N+i): corr_k = mean_s az[own,s] az[target_k,s] (sequential sum / ks, as torch's
    mean for ks <= 4) and the target's activity mean, over its K candidate slots."""
    ks = az.shape[1]
    fk = F32(ks)
    for r in range(rows.shape[0]):
        o = rows[r]
        off = (o // N) * N
        base = o * K
        for k in range(K):
            t = off + nbr[base + k]
            s = az[o, 0] * az[t, 0]
            for q in range(1, ks):
                s = s + az[o, q] * az[t, q]
            corr[r, k] = s / fk
            amj[r, k] = am[t]


def fac_rows(az, am, nbr, bb, ii, N, K):
    """(corr, target activity mean): (n, K) each, for deciders (bb, ii)."""
    rows = (bb * N + ii).numpy()
    n = rows.shape[0]
    corr = torch.empty(n, K, dtype=torch.float32)
    amj = torch.empty(n, K, dtype=torch.float32)
    _fac_rows(az.reshape(-1, az.shape[-1]).contiguous().numpy(), am.reshape(-1).contiguous().numpy(),
              nbr.reshape(-1).numpy(), rows, N, K, corr.numpy(), amj.numpy())
    return corr, amj


@nb.njit(cache=True, nogil=True, boundscheck=False)
def _act_stats(xa, idx, mean, std, az, eps):
    """Per column of xa (T, C): mean (torch's cascade sum over rows / T), std (Welford in float64, unbiased, rounded),
    and the normalized samples az (C, ks) of rows idx: (z - mean_ks) / (std_ks + eps) (sum over ks sequential / ks;
    std in float64)."""
    T, C = xa.shape
    lp = 4
    cl = 0
    while (1 << cl) < T:
        cl += 1
    if cl // 4 > lp:
        lp = cl // 4
    step = 1 << lp
    mask = step - 1
    ks = idx.shape[0]
    fT = F32(T)
    fk = F32(ks)
    for c in range(C):
        a0 = F32(0.0)
        a1 = F32(0.0)
        a2 = F32(0.0)
        a3 = F32(0.0)
        i = 0
        while i + step <= T:
            for j in range(step):
                a0 = a0 + xa[i, c]
                i += 1
            a1 = a1 + a0
            a0 = F32(0.0)
            if (i & (mask << lp)) != 0:
                continue
            a2 = a2 + a1
            a1 = F32(0.0)
            if (i & (mask << (2 * lp))) != 0:
                continue
            a3 = a3 + a2
            a2 = F32(0.0)
        while i < T:
            a0 = a0 + xa[i, c]
            i += 1
        a0 = a0 + a1
        a0 = a0 + a2
        a0 = a0 + a3
        mean[c] = a0 / fT
        m = 0.0
        for t in range(T):
            m += np.float64(xa[t, c])
        m /= T
        m2 = 0.0
        for t in range(T):
            d = np.float64(xa[t, c]) - m
            m2 += d * d
        std[c] = F32(np.sqrt(m2 / (T - 1))) if T > 1 else F32(np.nan)      # (two-pass float64: no division chain)
        s = xa[idx[0], c]
        for q in range(1, ks):
            s = s + xa[idx[q], c]
        zm = s / fk
        m = 0.0
        m2 = 0.0
        for q in range(ks):
            x = np.float64(xa[idx[q], c])
            d = x - m
            m += d / (q + 1)
            m2 += d * (x - m)
        zs = (F32(np.sqrt(m2 / (ks - 1))) if ks > 1 else F32(np.nan)) + eps
        for q in range(ks):
            az[c, q] = (xa[idx[q], c] - zm) / zs


def act_stats(xa, idx):
    """xa (T, B, N): (mean (B,N), std (B,N), act_z (B,N,ks)) as xa.mean(0), xa.std(0) and the normalized samples."""
    T, B, N = xa.shape
    x2 = xa.reshape(T, B * N).contiguous()
    mean = torch.empty(B * N, dtype=torch.float32)
    std = torch.empty(B * N, dtype=torch.float32)
    az = torch.empty(B * N, idx.shape[0], dtype=torch.float32)
    _act_stats(x2.numpy(), idx.numpy(), mean.numpy(), std.numpy(), az.numpy(), F32(1e-4))
    return mean.view(B, N), std.view(B, N), az.view(B, N, -1)


@nb.njit(cache=True, nogil=True, boundscheck=False)
def _live(nrow, ok, od, cap, K, live, ldst):
    c = 0
    for i in range(nrow.shape[0]):
        for m in range(nrow[i]):
            live[c] = i * K + ok[i * cap + m]
            ldst[c] = od[i * cap + m]
            c += 1


def _live_both(fc):
    key = getattr(fc, "_live_key", None)
    if key != fc.version:
        live = np.empty(fc.A, np.int64)
        ldst = np.empty(fc.A, np.int32)
        _live(fc.nrow, fc.ok, fc.od, fc.cap, fc.K, live, ldst)
        fc._live_c, fc._live_key = (live, ldst), fc.version
    return fc._live_c


def live_list(fc):
    """Flat indices of the existing axons in owner order (= E.nonzero())."""
    return torch.from_numpy(_live_both(fc)[0])


def live_dst(fc):
    return _live_both(fc)[1]


def np_of(t):
    """numpy view of a contiguous CPU tensor (bool as uint8)."""
    if t.dtype == torch.bool:
        return t.view(torch.uint8).numpy()
    return t.numpy()


class FastCSR:
    """The forward matrix over the existing axons, by target (CSR, int32), kept up to date in place: only the rows
    whose wiring or weights changed are touched (rows reported by the decisions; a full compare when unknown).
    Same layout and order as the torch build: rows = targets, existing axons stable in flat index, new axons appended
    at the end of their target's row."""

    def __init__(self, E, dst, W, K):
        self.K = K
        self.dst_t = dst
        self.dst = dst.to(torch.int32).numpy()
        Ef = np_of(E.reshape(-1))
        n = Ef.shape[0]
        self.BN = n // K
        self.Ec = Ef.copy()
        self.cnt = np.zeros(self.BN, np.int32)
        self.crow = np.zeros(self.BN + 1, np.int32)
        self.rel = np.full(n, -1, np.int32)
        cap = int(Ef.sum()) + 1024
        self._alloc(cap)
        _csr_full(Ef, self.dst, W.reshape(-1).numpy(), K, self.BN, self.cnt, self.crow, self.rel, self.cf, self.col, self.val)
        self.A = int(self.crow[-1])
        self.all_rows = np.arange(self.BN, dtype=np.int64)
        self._own_build(Ef, int(np.bincount(np.arange(n) // K, weights=Ef).max()) + 8)
        self.removed = np.zeros(0, np.int64)                               # axons gone at the last update
        self.fresh = True                                                  # (built anew: the next credit zeroes all of dW)
        self.last_rows = self.all_rows                                     # rows compared at the last update
        self.known = None                                                  # (W, W version, E, E version, dirty rows)

    def _own_build(self, Ef, cap):
        """Owner lists (padded to cap per row): existing slots and targets, the order of the live axons."""
        self.cap = cap
        self.nrow = np.zeros(self.BN, np.int32)
        self.ok = np.zeros(self.BN * cap, np.int32)
        self.od = np.zeros(self.BN * cap, np.int32)
        assert _own_rows(Ef, self.dst, self.K, cap, self.all_rows, self.nrow, self.ok, self.od)

    def _alloc(self, cap):
        old = getattr(self, "cf", None)
        cf, col, val = np.empty(cap, np.int32), np.empty(cap, np.int32), np.empty(cap, np.float32)
        if old is not None:
            cf[:self.A], col[:self.A], val[:self.A] = self.cf[:self.A], self.col[:self.A], self.val[:self.A]
        self.cf, self.col, self.val = cf, col, val
        self.scf, self.scol, self.sval = np.empty(cap, np.int32), np.empty(cap, np.int32), np.empty(cap, np.float32)

    def mark(self, W, E, rows, v0):
        """The decisions changed W / E in place on these rows only; v0: the (W, E) versions before those writes."""
        k = self.known
        if k is not None and k[0] is W and k[2] is E and (k[1], k[3]) == v0:
            self.known = (W, W._version, E, E._version, np.union1d(k[4], np.asarray(rows, dtype=np.int64)))
        else:
            self.known = None

    version = 0

    def update(self, E, W):
        """Bring the matrix up to date with E, W (flat (BN*K,) views). Returns the rows compared."""
        self.version += 1
        k = self.known
        if k is not None and k[0] is W and k[2] is E and k[1] == W._version and k[3] == E._version:
            rows = k[4]
        else:
            rows = self.all_rows
        self.known = (W, W._version, E, E._version, np.zeros(0, np.int64))
        Ef, Wf = np_of(E.reshape(-1)), W.reshape(-1).numpy()
        if rows.shape[0] == 0:
            self.removed = np.zeros(0, np.int64)
            self.last_rows = rows
            return rows
        K = self.K
        nmax = rows.shape[0] * K if rows.shape[0] < self.BN else Ef.shape[0]
        nmax = min(nmax, Ef.shape[0])
        added = np.empty(nmax, np.int64)
        removed = np.empty(nmax, np.int64)
        nar = np.zeros(2, np.int64)
        self.last_rows = rows
        _csr_diff(Ef, self.Ec, rows, K, added, removed, nar)
        na, nr = int(nar[0]), int(nar[1])
        if na or nr:
            added = added[:na]
            if na:
                added = added[np.argsort(self.dst[added], kind="stable")]
            need = self.A + na
            if need > self.cf.shape[0]:
                self._alloc(int(need * 1.25) + 1024)
            self.A = int(_csr_restructure(self.dst, K, self.BN, self.cnt, self.crow, self.rel, self.cf, self.col, self.val,
                                          added, removed[:nr], self.scf, self.scol, self.sval, self.A))
        _csr_patch(Ef, self.dst, Wf, rows, K, self.crow, self.rel, self.val)
        self.removed = removed[:nr].copy()
        if na or nr:
            if not _own_rows(Ef, self.dst, K, self.cap, rows, self.nrow, self.ok, self.od):
                self._own_build(Ef, int(self.nrow.max()) + K // 4 + 8)   # (a row outgrew the padding)
        return rows

    def current(self, E):
        """True if E is unchanged since the last update (the matrix's structure is E's)."""
        k = self.known
        return k is not None and k[2] is E and k[3] == E._version and k[4].shape[0] == 0

    def matrix(self):
        BN, A = self.BN, self.A
        return torch.sparse_csr_tensor(torch.from_numpy(self.crow), torch.from_numpy(self.col[:A]),
                                       torch.from_numpy(self.val[:A]), size=(BN, BN), check_invariants=False)

    def out_price(self, pf):
        out = np.zeros(self.BN, np.float32)
        _out_price(pf.numpy(), self.crow, self.col, out)
        return torch.from_numpy(out)


_BUF = {}


def _buf(name, n, dtype):
    b = _BUF.get(name)
    if b is None or b.shape[0] < n or b.dtype != dtype:
        b = _BUF[name] = np.empty(n, dtype)
    return b[:n]


def credit_rows(fc, P, Q, dW, zobs, er, znf):
    """Fused synapse statistic + own credit + observation update over the owner lists of fc (_credit_z2,
    _credit_apply2). The rms per neuron is computed by torch on the (BN,) vector exactly as before (torch's vector
    sqrt is not the correctly rounded one). dW (or None) is zeroed and z_obs, znf ((BN*K,), zero off the axons)
    updated in place; the axons gone at fc's last update are zeroed in znf and dW. Returns cr_raw (BN,), stats (6,)."""
    BN, K = fc.BN, fc.K
    S = P.shape[0]
    zbuf = _buf("zbuf", fc.A + 1, np.float32)
    ss = torch.empty(BN, dtype=torch.float32)
    _credit_z2(fc.nrow, fc.od, fc.cap, P.numpy(), Q.numpy(), S, zbuf, ss.numpy())
    rp = ((ss / torch.from_numpy(fc.nrow).float().clamp(min=1)).sqrt() + 1e-12).contiguous()
    cr = np.empty(BN, np.float32)
    st = np.zeros(6, np.float64)
    has = dW is not None
    dWn = dW.reshape(-1).numpy() if has else np.zeros(1, np.float32)
    zn = znf.numpy()
    rm = fc.removed
    if rm.shape[0]:
        zn[rm] = 0.0
        if has:
            dWn[rm] = 0.0
    dirty = np.zeros(BN, np.uint8)                                         # rows whose dW may be nonzero: the rows the
    if has:                                                                # decisions touched since the last update
        if fc.fresh or getattr(fc, "all_dirty", False) or fc.last_rows.shape[0] == BN:
            dirty[:] = 1
        else:
            dirty[fc.last_rows] = 1
    _credit_apply2(fc.nrow, fc.ok, fc.cap, K, zbuf, rp.numpy(), dWn, dirty, zobs.reshape(-1).numpy(), zn, F32(er), cr, st)
    if fc.fresh:
        if has:
            dWn[:] = 0.0
        fc.fresh = False
    return torch.from_numpy(cr), st
