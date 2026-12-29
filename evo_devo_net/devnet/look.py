"""Game LOOK AGAIN LATER (docs/games_batch_variety.md, game 1): --look 1 on top of --offer 8 --offer-tk P. Off by default.
Rules
 a) Every held synapse carries one number m in [-1, 1] and a counter. Both are 0 at birth and written only by the synapse
    head, when it looks at that synapse. m is shown to that head at its next look (one more feature); nobody else sees it.
 b) At a look the head also picks when it looks at this synapse again: after 1, 2, 4, 8 or 16 calls of the HN. Until then
    the synapse is not observed, not decided on and not changed. A new synapse is due at the HN's next call.
 c) The HN head picks in the same way, each time the HN draws candidates, after how many calls it draws again.
 One output z per choice: INTERVALS[floor(5 (tanh z + 1) / 2)], so z = 0 -> 4 and every interval, 1 included, is always
 within reach. Declared start: the interval weights and biases are 0 (interval 4 everywhere); the ES moves them. No rule on
 age, no fee and no bonus for looking or not looking.
HN observations made of held synapses use only the synapses due now, or stored values:
  source corr mean / max (obs 4, 5) and input corr (6): over the synapses due now; if none of that kind is due, the value
  of the last time one was; 0 if the HN holds none.
  sum |w| (10) and sum |w_u| (15): running sums, updated where a weight is written.
  fan-in (8) and has-input (7): counted during the due check.
COST, all in learn (obs side: cnt["lk_fl"], part of cnt["obs"]):
  per HN call 1 (call counter) + 2 (is a draw due) + 2 per kind of held synapse (stored corr stats read or written);
  per held synapse per call 3 (read counter, compare, count);
  per look: 1 to read m (+ the usual features), 3 to write m and the counter; per draw 2 to write its counter;
  running sums: 4 per edit, 2 per cut / death of a source, and 4 per new synapse (|w| added, m and counter written).
  Heads (cnt["pol"]): m into the first layer, two more outputs per look, one more output per HN call, their tanh / binning.
  Pair storage and the HN's own part are charged in full at every step / call as in TRY-AND-KEEP.
CONTROL (--look-arm): mperm = each due synapse is shown the m of a random held synapse of the same HN and kind; mzero = m is
always shown as 0. In both the policy still writes m and still picks the intervals; the draw is not charged."""
import numpy as np

from . import trykeep as TK
from .policy import INTERVALS

ARMS = ("", "mperm", "mzero")
ARM_STREAM = 60_000_000


def init(net):
    c = net.cfg
    assert net.tk and c.syn_head and c.look_arm in ARMS, "--look needs --offer-tk; --look-arm mperm | mzero"
    net.lk_c = np.zeros(net.cap, np.int64)                  # calls of the HN so far
    net.lk_o = np.zeros(net.cap, np.int64)                  # call from which it draws candidates again
    net.lk_m, net.lk_d = np.zeros((net.cap, c.FI)), np.zeros((net.cap, c.FI), np.int64)          # m, call of the next look
    net.lk_mu, net.lk_du = np.zeros((net.cap, net.din)), np.zeros((net.cap, net.din), np.int64)
    net.lk_s = np.zeros((net.cap, 2))                       # running sum |w|, |w_u|
    net.lk_st = np.zeros((net.cap, 3))                      # stored corr mean, max, input corr
    net.cnt.update(lk_fl=0.0, lk_checks=0, lk_new=0, lk_draws=0, lk_calls=0, lk_iv=np.zeros(5, np.int64),
                   lk_oiv=np.zeros(5, np.int64))


def _charge(net, fl):
    net.cnt["obs"] += fl
    net.cnt["lk_fl"] += fl


def born(net, i):
    net.lk_c[i] = net.lk_o[i] = 0
    net.lk_st[i] = 0.0
    n = int((net.wu[i] != 0).sum())
    net.lk_mu[i], net.lk_du[i] = 0.0, 0
    net.lk_s[i] = 0.0, np.abs(net.wu[i]).sum()
    net.cnt["lk_new"] += n
    _charge(net, 4 * n)


def made(net, i, k, is_u):
    """A new synapse (slot or channel k) of HN i was written."""
    if is_u:
        net.lk_mu[i, k], net.lk_du[i, k], w = 0.0, 0, net.wu[i, k]
    else:
        net.lk_m[i, k], net.lk_d[i, k], w = 0.0, 0, net.w[i, k]
    net.lk_s[i, int(is_u)] += abs(w)
    net.cnt["lk_new"] += 1
    _charge(net, 4)


def changed(net, i, is_u, old, new):
    """The weight of a held synapse went from old to new (new None: the synapse is gone)."""
    net.lk_s[i, int(is_u)] += (0.0 if new is None else abs(new)) - abs(old)
    _charge(net, 2 if new is None else 4)


def draws(net, i):
    """Does HN i draw candidates at this call?"""
    _charge(net, 2)
    net.cnt["lk_calls"] += 1
    return net.lk_c[i] >= net.lk_o[i]


def set_draw(net, i, k):
    net.lk_o[i] = net.lk_c[i] + INTERVALS[k]
    net.cnt["lk_oiv"][k] += 1
    net.cnt["lk_draws"] += 1
    _charge(net, 2)


def write(net, i, slots, m, k):
    """After a look: m and the interval index the synapse head chose (slot >= FI: input channel slot - FI)."""
    FI = net.cfg.FI
    for s, v, q in zip(slots, m, k):
        M, D, j = (net.lk_mu, net.lk_du, s - FI) if s >= FI else (net.lk_m, net.lk_d, s)
        M[i, j] = v
        D[i, j] = net.lk_c[i] + INTERVALS[q]
        net.cnt["lk_iv"][q] += 1
    _charge(net, 3 * len(slots))


def _shown(net, i, M, held, due, key):
    """m of the due synapses as the policy sees it."""
    arm = net.cfg.look_arm
    if arm == "mzero":
        return np.zeros(int(due.sum()))
    if arm == "mperm":
        return M[i, held[np.argsort(net._u(net.t, ARM_STREAM + key + i, len(held)))]][due]
    return M[i, held[due]]


def observe(net, ids):
    """TK.observe with the synapses that are due (module doc). Rows carry m as a last column."""
    c = net.cfg
    o, S = np.zeros((len(ids), 17)), []
    fl = sfl = 0
    jobs = []                                               # due synapses per HN: features for all of them in one go
    for r, i in enumerate(ids):
        net.lk_c[i] += 1
        n = int(TK._own_n(net, i))
        if n >= 2:
            m, sd = TK._msd(net.tk_sx[i], net.tk_qx[i], n)
            o[r, 0], o[r, 1] = m[1], sd[1] if np.isfinite(sd[1]) else 0.0
            ks = (net.tk_n - 1 - np.arange(n)) % c.offer_tk
            o[r, 2] = TK._corr(net.tk_x[i, 0, ks] @ net.tk_x[i, 1, ks] / n, m[0], sd[0], m[1], sd[1])
            fl += 3 * 5 + 2 * n + 5
        sl, ch = np.flatnonzero(net.src[i] < net.cap), np.flatnonzero(net.wu[i])
        net.cnt["lk_checks"] += len(sl) + len(ch)
        _charge(net, 1 + 3 * (len(sl) + len(ch)) + 2 * int(len(sl) > 0) + 2 * int(len(ch) > 0))
        for u, z in ((False, sl), (True, ch)):
            if len(z):
                due = (net.lk_du if u else net.lk_d)[i, z] <= net.lk_c[i]
                q = z[due]
                if len(q):
                    jobs.append((r, i, u, q, net.wu[i, q] if u else net.w[i, q], q if u else net.src[i, q],
                                 _shown(net, i, net.lk_mu if u else net.lk_m, z, due, net.cap if u else 0)))
        box = net._box(i)[0]
        o[r, 11] = (box >= 0).sum() / (2 * c.R + 1) ** 2
        o[r, 8], o[r, 10] = len(sl) / c.FI, net.lk_s[i, 0] / c.FI
        fl += box.size + 30
    part = {}
    for u in (False, True):
        g = [k for k, z in enumerate(jobs) if z[2] == u]
        if g:
            ln = [len(jobs[k][3]) for k in g]
            F, a = TK.features_many(net, np.repeat([jobs[k][1] for k in g], ln), np.concatenate([jobs[k][5] for k in g]).astype(np.int64),
                                    np.concatenate([jobs[k][4] for k in g]), u)
            sfl += a + len(F)
            part.update(zip(g, np.split(F, np.cumsum(ln)[:-1])))
    for k, (r, i, u, q, _, js, shown) in enumerate(jobs):
        f = part[k]
        if u:
            net.lk_st[i, 2] = f[:, 0] @ f[:, 1] / np.abs(f[:, 0]).sum()
            fl += 4 * len(q) + 1
        else:
            ab = np.abs(f[:, 1])
            net.lk_st[i, 0], net.lk_st[i, 1] = ab.mean(), ab.max()
            fl += 3 * len(q)
        S.append((np.full(len(q), r), c.FI + q if u else q, np.full(len(q), -1) if u else js, np.c_[f, shown]))
    for r, i in enumerate(ids):
        if (net.src[i] < net.cap).any():
            o[r, 4], o[r, 5] = net.lk_st[i, :2]
        if net.wu[i].any():
            o[r, 6], o[r, 7], o[r, 15] = net.lk_st[i, 2], 1.0, net.lk_s[i, 1]
    o[:, 9] = np.minimum(net.fo[ids] / c.FI, 2.0)
    o[:, 12], o[:, 13], o[:, 14] = net.a[ids], (net.t - net.birth[ids]) / c.T_d, net.b[ids]
    o[:, 16] = net.da
    fl += 11 * len(ids)
    net._syn = (tuple(np.concatenate(z) for z in zip(*S)) if S else None, sfl)
    net.cnt["tk_fl"] += fl + sfl
    net.cnt["tk_corr"] += sfl
    return o, fl


def yoked_due(net, i, slots, k, rng):
    """YOKED twin: which k of its own held synapses get this call's k recorded looks: the ones due soonest (ties random).
    A twin whose synapse of a dead source had another counter than the original's is repaired by this, counted in yk."""
    d = np.array([net.lk_du[i, s - net.cfg.FI] if s >= net.cfg.FI else net.lk_d[i, s] for s in slots], np.int64)
    p = rng.permutation(len(slots))
    q = np.sort(p[np.argsort(d[p], kind="stable")[:k]])
    net.yk["due"] = net.yk.get("due", 0) + abs(int((d <= net.lk_c[i]).sum()) - k)
    return q


def stats(net):
    k = net.cnt
    return dict(looks=int(k["n_syn"]), checks=int(k["lk_checks"]), synapses=int(k["lk_new"]), draws=int(k["lk_draws"]),
                hn_calls=int(k["lk_calls"]), iv=k["lk_iv"].tolist(), oiv=k["lk_oiv"].tolist(), lk_fl=float(k["lk_fl"]))


def merge(ds):
    return {k: np.sum([d[k] for d in ds], 0).tolist() for k in ds[0]}


def log_str(ds):
    """Interval distribution and looks per synapse, summed over nets."""
    s = merge(ds)
    f = lambda v: "/".join(f"{x / max(sum(v), 1):.2f}" for x in v)  # noqa: E731
    return (f" | look intervals {'/'.join(map(str, INTERVALS))}: synapses {f(s['iv'])} draws {f(s['oiv'])} looks/synapse "
            f"{s['looks'] / max(s['synapses'], 1):.2f} looks/check {s['looks'] / max(s['checks'], 1):.3f} draws/HN-call "
            f"{s['draws'] / max(s['hn_calls'], 1):.3f}")
