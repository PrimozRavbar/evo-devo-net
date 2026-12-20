"""CPU kernels (numba) for the hot paths of the cheetah segment. Engineering only: each kernel computes exactly
what the torch code it replaces computed (same float32 operations, same summation order), with fewer passes over
memory and no per-call index building. Learning rules are unchanged."""
import numpy as np
import numba as nb
import torch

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
    for q in range(removed.shape[0]):
        a = removed[q]
        t = dst[a]
        cf[crow[t] + rel[a]] = -1
        rel[a] = -1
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
        for p in range(lo, hi):
            a = scf[p]
            if a >= 0:
                cf[w] = a
                col[w] = scol[p]
                val[w] = sval[p]
                rel[a] = off
                off += 1
                w += 1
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
        self.known = None                                                  # (W, W version, E, E version, dirty rows)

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

    def update(self, E, W):
        """Bring the matrix up to date with E, W (flat (BN*K,) views). Returns the rows compared."""
        k = self.known
        if k is not None and k[0] is W and k[2] is E and k[1] == W._version and k[3] == E._version:
            rows = k[4]
        else:
            rows = self.all_rows
        self.known = (W, W._version, E, E._version, np.zeros(0, np.int64))
        Ef, Wf = np_of(E.reshape(-1)), W.reshape(-1).numpy()
        if rows.shape[0] == 0:
            return rows
        K = self.K
        nmax = rows.shape[0] * K if rows.shape[0] < self.BN else Ef.shape[0]
        nmax = min(nmax, Ef.shape[0])
        added = np.empty(nmax, np.int64)
        removed = np.empty(nmax, np.int64)
        nar = np.zeros(2, np.int64)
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


def credit_rows(E, dst32, K, P, Q, dW, zobs, er, znf=None):
    """Fused synapse statistic + own credit + observation update (_credit_z, _credit_apply). The rms per neuron is
    computed by torch on the (BN,) vector exactly as before (torch's vector sqrt is not the correctly rounded one).
    dW (or None) is zeroed and z_obs updated in place; znf (if given, (BN*K,) contiguous) is overwritten.
    Returns cr_raw (BN,), znf (BN*K,), stats (6,) float64."""
    Ef = np_of(E.reshape(-1))
    BN = Ef.shape[0] // K
    S = P.shape[0]
    zbuf = _buf("zbuf", Ef.shape[0] + 1, np.float32)
    ss = torch.empty(BN, dtype=torch.float32)
    cnt = _buf("cnt", BN, np.int32)
    _credit_z(Ef, dst32, K, P.numpy(), Q.numpy(), S, zbuf, ss.numpy(), cnt)
    rp = ((ss / torch.from_numpy(cnt).float().clamp(min=1)).sqrt() + 1e-12).contiguous()
    if znf is None:
        znf = torch.empty(Ef.shape[0], dtype=torch.float32)
    cr = np.empty(BN, np.float32)
    st = np.zeros(6, np.float64)
    has = dW is not None
    dWn = dW.reshape(-1).numpy() if has else np.zeros(1, np.float32)
    _credit_apply(Ef, K, zbuf, rp.numpy(), dWn, has, zobs.reshape(-1).numpy(), znf.numpy(), F32(er), cr, st)
    return torch.from_numpy(cr), znf, st
