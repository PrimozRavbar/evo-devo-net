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


@nb.njit(cache=True, nogil=True, boundscheck=False, fastmath=True)
def _credit_fused(nrow, ok, od, cap, K, P, QT, S, dW, dirty, zobs, znf, er, cr_out, st):
    """One pass per owner row i over its existing axons: z = sum_s P[s,i] Q[s,dst]; zn = z / (rms_i(z) + 1e-12);
    cr = sum dW zn; z_obs += er (zn - z_obs); znf = zn; dW = 0 (the callers zero znf / dW where axons went).
    dirty[i]: row i's dW may be nonzero. st (float64): n, sum a, sum zn, sum a^2, sum zn^2, sum a zn (the logged
    diagnostic; per-row partial sums in float32, totals in float64)."""
    n = 0
    sa = 0.0
    sz = 0.0
    saa = 0.0
    szz = 0.0
    saz = 0.0
    pi = np.empty(S, np.float32)
    zr = np.empty(cap, np.float32)
    for i in range(nrow.shape[0]):
        o = i * cap
        base = i * K
        nr = nrow[i]
        for s in range(S):
            pi[s] = P[s, i]
        ss = F32(0.0)
        for m in range(nr):
            d = od[o + m]
            z = F32(0.0)
            for s in range(S):
                z += pi[s] * QT[d, s]
            zr[m] = z
            ss += z * z
        ir = F32(1.0) / (np.sqrt(ss / F32(max(nr, 1))) + F32(1e-12))
        cr = F32(0.0)
        ra = F32(0.0)
        rz = F32(0.0)
        raa = F32(0.0)
        rzz = F32(0.0)
        raz = F32(0.0)
        dt = dirty[i]
        for m in range(nr):
            j = base + ok[o + m]
            zn = zr[m] * ir
            if dt:
                cr += dW[j] * zn
                dW[j] = F32(0.0)
            a = zobs[j]
            zobs[j] = a + er * (zn - a)
            znf[j] = zn
            ra += a
            rz += zn
            raa += a * a
            rzz += zn * zn
            raz += a * zn
        sa += ra
        sz += rz
        saa += raa
        szz += rzz
        saz += raz
        n += nr
        cr_out[i] = cr
    st[0] = n
    st[1] = sa
    st[2] = sz
    st[3] = saa
    st[4] = szz
    st[5] = saz


@nb.njit(cache=True, nogil=True, boundscheck=False, fastmath=True)
def _hebb_step(lq, lp, post, xf, dop, N, ld, zb, dlq):
    """Per neuron, one step (O(N)): lq = ld lq + post; lp = ld lp + x; dlq = dopamine lq; zb += dlq (in place)."""
    for j in range(lq.shape[0]):
        q = ld * lq[j] + post[j]
        lq[j] = q
        lp[j] = ld * lp[j] + xf[j]
        d = dop[j // N] * q
        dlq[j] = d
        zb[j] += d


def hebb_step(lq, lp, post, xf, dop, N, ld, zb, dlq):
    _hebb_step(lq.numpy(), lp.numpy(), post.contiguous().numpy(), xf.contiguous().numpy(),
               dop.float().contiguous().numpy(), N, F32(ld), zb.numpy(), dlq.numpy())


@nb.njit(cache=True, nogil=True)
def _csr_full(E, dst, W, K, BN, cnt, crow, rel, cf, col, val, slack):
    """Existing axons grouped by target (flat order), each row followed by `slack` empty slots (value 0, column 0:
    they add 0 to the product); rel = the axon's offset in its target's row."""
    for t in range(BN):
        cnt[t] = 0
    for a in range(E.shape[0]):
        if E[a]:
            cnt[dst[a]] += 1
    crow[0] = 0
    for t in range(BN):
        crow[t + 1] = crow[t] + cnt[t] + slack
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
    for t in range(BN):
        for p in range(crow[t] + cnt[t], crow[t + 1]):
            cf[p] = -1
            col[p] = 0
            val[p] = F32(0.0)


@nb.njit(cache=True, nogil=True)
def _csr_edit(dst, K, cnt, crow, rel, cf, col, val, added, removed):
    """O(changes): a removed axon's slot takes its row's last entry (that slot becomes empty); an added axon takes its
    row's first empty slot. Returns False if a row has no empty slot left (the caller rebuilds)."""
    for q in range(removed.shape[0]):
        a = removed[q]
        t = dst[a]
        p = crow[t] + rel[a]
        last = crow[t] + cnt[t] - 1
        if p != last:
            b = cf[last]
            cf[p] = b
            col[p] = col[last]
            val[p] = val[last]
            rel[b] = rel[a]
        cf[last] = -1
        col[last] = 0
        val[last] = F32(0.0)
        rel[a] = -1
        cnt[t] -= 1
    for q in range(added.shape[0]):
        a = added[q]
        t = dst[a]
        p = crow[t] + cnt[t]
        if p >= crow[t + 1]:
            return False
        cf[p] = a
        col[p] = a // K
        val[p] = F32(0.0)                                                  # (set by the value patch)
        rel[a] = cnt[t]
        cnt[t] += 1
    return True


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
def _csr_patch(E, dst, W, rows, K, crow, rel, val):
    """Values of the existing axons of the given rows (W changed there)."""
    for r in range(rows.shape[0]):
        base = rows[r] * K
        for k in range(K):
            a = base + k
            if E[a]:
                val[crow[dst[a]] + rel[a]] = W[a]


@nb.njit(cache=True, nogil=True)
def _out_price(pf, crow, cnt, col, out):
    """out[src] += p[t] over the incoming axons of each priced target t (t ascending, row order)."""
    for t in range(pf.shape[0]):
        p = pf[t]
        if p != 0:
            for j in range(crow[t], crow[t] + cnt[t]):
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
    Each row keeps SLACK empty slots (value 0) so that a new axon costs O(1); a row that runs out triggers a rebuild.
    A = existing axons; the stored entries (crow[-1]) include the empty slots."""

    SLACK = 4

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
        self._build(Ef, W.reshape(-1).numpy())
        self.all_rows = np.arange(self.BN, dtype=np.int64)
        self._own_build(Ef, int(np.bincount(np.arange(n) // K, weights=Ef).max()) + 8)
        self.removed = np.zeros(0, np.int64)                               # axons gone at the last update
        self.fresh = True                                                  # (built anew: the next credit zeroes all of dW)
        self.last_rows = self.all_rows                                     # rows compared at the last update
        self.known = None                                                  # (W, W version, E, E version, dirty rows)

    def _build(self, Ef, Wf):
        cap = int(Ef.sum()) + self.SLACK * self.BN
        self.cf, self.col, self.val = np.empty(cap, np.int32), np.empty(cap, np.int32), np.empty(cap, np.float32)
        _csr_full(Ef, self.dst, Wf, self.K, self.BN, self.cnt, self.crow, self.rel, self.cf, self.col, self.val,
                  self.SLACK)
        self.A = int(self.cnt.sum())
        self.rebuilds = getattr(self, "rebuilds", -1) + 1

    def _own_build(self, Ef, cap):
        """Owner lists (padded to cap per row): existing slots and targets, the order of the live axons."""
        self.cap = cap
        self.nrow = np.zeros(self.BN, np.int32)
        self.ok = np.zeros(self.BN * cap, np.int32)
        self.od = np.zeros(self.BN * cap, np.int32)
        assert _own_rows(Ef, self.dst, self.K, cap, self.all_rows, self.nrow, self.ok, self.od)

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
            if not _csr_edit(self.dst, K, self.cnt, self.crow, self.rel, self.cf, self.col, self.val, added[:na],
                             removed[:nr]):
                self._build(Ef, Wf)                                        # (a row ran out of empty slots)
            else:
                self.A += na - nr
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
        BN, n = self.BN, int(self.crow[-1])
        return torch.sparse_csr_tensor(torch.from_numpy(self.crow), torch.from_numpy(self.col[:n]),
                                       torch.from_numpy(self.val[:n]), size=(BN, BN), check_invariants=False)

    def out_price(self, pf):
        out = np.zeros(self.BN, np.float32)
        _out_price(pf.numpy(), self.crow, self.cnt, self.col, out)
        return torch.from_numpy(out)


_BUF = {}


def _buf(name, n, dtype):
    b = _BUF.get(name)
    if b is None or b.shape[0] < n or b.dtype != dtype:
        b = _BUF[name] = np.empty(n, dtype)
    return b[:n]


def credit_rows(fc, P, Q, dW, zobs, er, znf):
    """Fused synapse statistic + own credit + observation update over the owner lists of fc (_credit_fused). dW (or None) is zeroed and z_obs, znf ((BN*K,), zero off the axons)
    updated in place; the axons gone at fc's last update are zeroed in znf and dW. Returns cr_raw (BN,), stats (6,)."""
    BN, K = fc.BN, fc.K
    S = P.shape[0]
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
    _credit_fused(fc.nrow, fc.ok, fc.od, fc.cap, K, P.numpy(), np.ascontiguousarray(Q.numpy().T), S, dWn, dirty,
                  zobs.reshape(-1).numpy(), zn, F32(er), cr, st)
    if fc.fresh:
        if has:
            dWn[:] = 0.0
        fc.fresh = False
    return torch.from_numpy(cr), st
