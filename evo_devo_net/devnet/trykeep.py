"""Game TRY-AND-KEEP (docs/game_try_and_keep.md, design v2): --offer 8 --offer-tk P --tk-every S. Only what the
policy SEES changes; every accept / initial weight / keep / edit / cut is still an offer-head or syn-head decision,
written by apply_op -> _apply_offer / apply_syn. Every scheduled call is a full call (no gate).
Features, same list and order for a candidate (offer head) and a held synapse (syn head), over the last n pairs:
  0 current weight (candidate: 0)      1 corr(pre(t), post(t))     2 corr(pre(t-1), post(t))
  3 corr(pre(t), own summed drive(t))  4 source fan-out / FI (input: 0)    5 is_input
pre = x of the source HN, or the input channel; drive = sum w x + w_u u (without bias). No distance, position or
reward statistic. A corr is 0 if n < 2 or a side is constant (variance < VAR0).
HISTORY: one adjacent same-episode pair (t-1, t) per block of S steps, at a hashed offset in the block (moved to the
next step with a same-episode predecessor if an env episode has just started, else the block has no pair). Each HN
stores (x(t-1), x(t), drive(t)); input HNs store (u(t-1), u(t)) of the channels of their own I/O mask, one shared copy
per channel. Ring of P pairs, with a running sum and sum of squares per ring. A synapse uses the pairs both ends were
alive for, n = min(P, own pairs, source pairs). Speech streams (shd / gsc): a clip counts as an env episode. There is no dense history (hist / uhist are neither written nor charged).
HN obs: the usual 16, with mean / sd / lag-1 from the pairs, src corr mean / max and u corr from the held-synapse corrs,
lag-10 autocorr = 0 (not observable from pairs); + obs 16 = global dopamine.
COST (all in cnt["obs"], split in cnt["tk_fl"]): per pair, 7 per stored value (write 1, running sum 2, sum of
squares 4) + 12 hash per block; per synapse / candidate shown, 2n trace reads, 3 products of 2n, 3 x 5 to normalise,
10 for the source's stats (3n per ring instead of the running sums if n is shorter than the source's own history),
3 fan-out, 3 to write the row; 1 per fan-out change; 3 per step for the dopamine EMA. Policy calls: cnt["pol"].
YOKED twin (CONTROL): yoked() replays a recorded development (Net.rec) call by call with that call's decisions and
weights permuted among the twin's own candidates / own synapses."""
import numpy as np

from evo_devo_net.genome.policy import hash_uniform

TK_FEAT = 6
VAR0 = 1e-10                          # variance below this: constant signal, corr 0
SPEECH = ("shd", "gsc", "gsc_g1", "gsc_g2", "gsc_g3", "gsc_g4", "gsc_g5", "l96_40_8", "l96_40_10", "l96_20_8", "l96_60_8", "l96_40_12")     # ridge readout tasks
# --task shd | gsc | seqcls (its members): readout = ridge, no motor HNs, dopamine 0
TK_STREAM = 733_000_003               # hash stream of the pair offsets


def init(net):
    from evo_devo_net.tasks2 import closedloop as CLP
    c = net.cfg
    assert c.offer and not c.gate and not c.gate_syn and not c.in_gate and not c.twocomp and not c.nm_k \
        and not c.birth_order and not c.syn_off and not c.obs_proj and c.signal == "none", \
        "--offer-tk: --offer, plain neuron, no gate / gate-syn / in-gate / twocomp / nm / birth-order / syn-off / obs-proj"
    assert c.protect_io == 1 and (c.task in SPEECH and c.n_seed_out == 0 or CLP.is_closed(c.task)
                                  and c.n_seed_out >= CLP.TASKS[c.task]["n_out"]), \
        "--offer-tk: --protect-io 1; closed-loop task with every motor group seeded, or shd / gsc without motor HNs"
    assert c.offer_tk >= 2 and c.tk_every >= 2
    P = c.offer_tk
    net.tk_x = np.zeros((net.cap, 3, P))                    # x(t-1), x(t), drive(t)
    net.tk_u = np.zeros((net.din, 2, P))                    # u(t-1), u(t)
    net.tk_sx, net.tk_qx = np.zeros((net.cap, 3)), np.zeros((net.cap, 3))   # running sum, sum of squares
    net.tk_su, net.tk_qu = np.zeros((net.din, 2)), np.zeros((net.din, 2))
    net.tk_n = 0                                            # pairs recorded so far
    net.tk_h0 = np.zeros(net.cap, np.int64)                 # pair counter at the HN's birth
    net.tk_c0 = np.full(net.din, -1, np.int64)              # same for a channel (-1: in no HN's mask, not stored)
    net.tk_ep = 0                                           # steps since the env episode started
    net.tk_off, net.tk_done = 0, True
    net.tk_pu = np.zeros(net.din)
    net.cnt.update(tk_fl=0.0, tk_pairs=0, tk_store=0.0, tk_corr=0.0)
    if net.lk:
        from . import look as LK
        LK.init(net)


def clip_starts(net, ds):
    """Clip starts of the module's dev_stream (whole clips of T_BINS frames, concatenated; the net's state is NOT reset at
    a clip start, as in every seqcls development). None without the flag: the old call, unchanged."""
    return np.arange(net.cfg.T_d) % ds.T_BINS == 0 if net.tk else None


def born(net, i):
    net.tk_x[i] = net.tk_sx[i] = net.tk_qx[i] = 0.0
    net.tk_h0[i] = net.tk_n
    ch = net._in_mask(i)
    net.tk_c0[ch[net.tk_c0[ch] < 0]] = net.tk_n


def _charge(net, fl, key):
    net.cnt["obs"] += fl
    net.cnt["tk_fl"] += fl
    net.cnt[key] += fl


def on_step(net, A, drive, u):
    """Called by Net.step just before x is updated to x(t): returns True if this step completes a pair."""
    c = net.cfg
    if net.t % c.tk_every == 0:
        net.tk_off = int(hash_uniform(net.seed + TK_STREAM, net.t, np.array([0]), 1)[0, 0] * c.tk_every)
        net.tk_done = False
        _charge(net, 12, "tk_store")
    due = not net.tk_done and net.t % c.tk_every >= net.tk_off
    if due and net.tk_ep >= 1:
        k = net.tk_n % c.offer_tk
        ch = np.flatnonzero(net.tk_c0 >= 0)
        net._tk_new = (k, ch, net.x[A].copy(), drive, np.atleast_1d(u)[ch])
        _charge(net, 7 * (3 * len(A) + 2 * len(ch)), "tk_store")
    else:
        net._tk_new = None
        if due:                                             # x(t-1), u(t-1) were kept for nothing
            _charge(net, len(A) + int((net.tk_c0 >= 0).sum()), "tk_store")
    net.tk_ep += 1


def after_step(net, A, u):
    if net._tk_new is not None:
        k, ch, x0, dr, u1 = net._tk_new
        for ring, S, Q, ids, new in ((net.tk_x, net.tk_sx, net.tk_qx, A, np.stack([x0, net.x[A], dr], 1)),
                                     (net.tk_u, net.tk_su, net.tk_qu, ch, np.stack([net.tk_pu[ch], u1], 1))):
            old = ring[ids, :, k]
            S[ids] += new - old
            Q[ids] += new * new - old * old
            ring[ids, :, k] = new
        net.tk_n += 1
        net.tk_done = True
        net.cnt["tk_pairs"] += 1
    net.tk_pu = np.array(np.atleast_1d(u), np.float64)


def _own_n(net, ids):
    return np.minimum(net.cfg.offer_tk, net.tk_n - net.tk_h0[ids])


def _msd(s, q, n):
    m = s / n
    v = q / n - m * m
    return m, np.where(v > VAR0, np.sqrt(np.maximum(v, VAR0)), np.inf)       # constant: sd inf -> corr 0


def _corr(xy, ma, sa, mb, sb):
    return np.clip((xy - ma * mb) / (sa * sb), -1.0, 1.0)


def pair_corr(net, i, ids, is_u):
    """The 3 corrs (m, 3) of HN i with sources ids (HN ids, or channels if is_u). Returns (corrs, flops)."""
    P, m = net.cfg.offer_tk, len(ids)
    out, fl = np.zeros((m, 3)), 0
    if not m:
        return out, fl
    ids = np.asarray(ids, np.int64)
    ring, S, Q, t0 = (net.tk_u, net.tk_su, net.tk_qu, net.tk_c0) if is_u else (net.tk_x, net.tk_sx, net.tk_qx, net.tk_h0)
    ni, own = int(_own_n(net, i)), np.minimum(P, net.tk_n - t0[ids])
    ns = np.minimum(ni, own)
    for n in np.unique(ns):
        if n < 2:
            continue
        g = np.flatnonzero(ns == n)
        ks = (net.tk_n - 1 - np.arange(n)) % P
        X, y = ring[ids[g]][:, :2][:, :, ks], net.tk_x[i][1:3, ks]           # (g, 2, n), (post, drive)
        if n == ni:
            my, sy = _msd(net.tk_sx[i, 1:3], net.tk_qx[i, 1:3], n)           # counted in observe (own stats)
        else:
            my, sy = _msd(y.sum(1), (y * y).sum(1), n)
            fl += 2 * 3 * n + 2 * 5
        run = own[g] == n                                   # the source's running sums cover exactly these pairs
        s = np.where(run[:, None], S[ids[g], :2], X.sum(2))
        q = np.where(run[:, None], Q[ids[g], :2], (X * X).sum(2))
        mx, sx = _msd(s, q, n)
        fl += int((~run).sum()) * 2 * 3 * n
        xy = X @ y.T / n                                    # (g, pre lag / now, post / drive)
        out[g, 0] = _corr(xy[:, 1, 0], mx[:, 1], sx[:, 1], my[0], sy[0])
        out[g, 1] = _corr(xy[:, 0, 0], mx[:, 0], sx[:, 0], my[0], sy[0])
        out[g, 2] = _corr(xy[:, 1, 1], mx[:, 1], sx[:, 1], my[1], sy[1])
        fl += len(g) * (2 * n + 3 * 2 * n + 3 * 5 + 10)
    return out, fl


def features(net, i, ids, w, is_u):
    """Feature rows (m, TK_FEAT) of sources ids of HN i with current weights w, and flops."""
    f = np.zeros((len(ids), TK_FEAT))
    f[:, 0] = w
    f[:, 1:4], fl = pair_corr(net, i, ids, is_u)
    if is_u:
        f[:, 5] = 1.0
    else:
        f[:, 4] = np.minimum(net.fo[np.asarray(ids, np.int64)] / net.cfg.FI, 2.0)
        fl += 3 * len(ids)
    return f, fl + 3 * len(ids)


BATCH = True                          # speed only: False = the one-HN-at-a-time reference (tests compare the two)


def corr_many(net, hn, ids, is_u):
    """pair_corr for many (HN hn[r], source ids[r]) pairs in one go: (corrs (m, 3), flops), same values and same count."""
    P, m = net.cfg.offer_tk, len(ids)
    out, fl = np.zeros((m, 3)), 0
    ring, S, Q, t0 = (net.tk_u, net.tk_su, net.tk_qu, net.tk_c0) if is_u else (net.tk_x, net.tk_sx, net.tk_qx, net.tk_h0)
    ni, own = _own_n(net, hn), np.minimum(P, net.tk_n - t0[ids])
    ns = np.minimum(ni, own)
    for n in np.unique(ns):
        if n < 2:
            continue
        n, g = int(n), np.flatnonzero(ns == n)
        i, j = hn[g], ids[g]
        ks = slice(None) if n == P else (net.tk_n - 1 - np.arange(n)) % P
        X, y = ring[j][:, :2][:, :, ks], net.tk_x[i][:, 1:3][:, :, ks]        # (g, 2, n): source lag / now, own post / drive
        mine = ni[g] == n
        sy_, qy_ = net.tk_sx[i, 1:3], net.tk_qx[i, 1:3]
        if not mine.all():
            z = y[~mine]
            sy_[~mine], qy_[~mine] = z.sum(2), (z * z).sum(2)
            fl += len(np.unique(i[~mine])) * (2 * 3 * n + 2 * 5)
        my, sy = _msd(sy_, qy_, n)
        run = own[g] == n
        s, q = S[j, :2], Q[j, :2]
        if not run.all():
            z = X[~run]
            s[~run], q[~run] = z.sum(2), (z * z).sum(2)
            fl += int((~run).sum()) * 2 * 3 * n
        mx, sx = _msd(s, q, n)
        for k, (a, b) in enumerate(((1, 0), (0, 0), (1, 1))):
            out[g, k] = _corr(np.einsum("gn,gn->g", X[:, a], y[:, b]) / n, mx[:, a], sx[:, a], my[:, b], sy[:, b])
        fl += len(g) * (2 * n + 3 * 2 * n + 3 * 5 + 10)
    return out, fl


def features_many(net, hn, ids, w, is_u):
    """features() for many (HN, source) pairs."""
    f = np.zeros((len(ids), TK_FEAT))
    f[:, 0] = w
    if not len(ids):
        return f, 0
    if not BATCH:
        fl, cut = 0, np.r_[0, np.flatnonzero(np.diff(hn)) + 1, len(hn)]
        for a, b in zip(cut[:-1], cut[1:]):
            f[a:b], x = features(net, int(hn[a]), ids[a:b], np.broadcast_to(w, len(ids))[a:b], is_u)
            fl += x
        return f, fl
    f[:, 1:4], fl = corr_many(net, hn, ids, is_u)
    if is_u:
        f[:, 5] = 1.0
    else:
        f[:, 4] = np.minimum(net.fo[ids] / net.cfg.FI, 2.0)
        fl += 3 * len(ids)
    return f, fl + 3 * len(ids)


def offer_feats_many(net, hn, kinds, js):
    """offer_feats for the candidates of many HNs."""
    f, fl = np.zeros((len(js), TK_FEAT)), 0
    if not BATCH:
        cut = np.r_[0, np.flatnonzero(np.diff(hn)) + 1, len(hn)]
        for a, b in zip(cut[:-1], cut[1:]):
            f[a:b], x = offer_feats(net, int(hn[a]), [(int(k), int(j), 0) for k, j in zip(kinds[a:b], js[a:b])])
            fl += x
        return f, fl
    for u in (0, 1):
        m = kinds == u
        if m.any():
            f[m], a = features_many(net, hn[m], js[m], 0.0, bool(u))
            fl += a
    net.cnt["tk_fl"] += fl
    net.cnt["tk_corr"] += fl
    return f, fl


def offer_feats(net, i, cands):
    """Features of the drawn candidates [(kind, j, d)] in order; the distance d is not shown."""
    f, fl = np.zeros((len(cands), TK_FEAT)), 0
    kind = np.array([k for k, _, _ in cands])
    js = np.array([j for _, j, _ in cands])
    for u in (0, 1):
        m = kind == u
        if m.any():
            f[m], fl_ = features(net, i, js[m], 0.0, bool(u))
            fl += fl_
    net.cnt["tk_fl"] += fl
    net.cnt["tk_corr"] += fl
    return f, fl


def observe(net, ids):
    """HN obs (n, 17) and, in net._syn, the held-synapse rows for the syn head. Returns (obs, flops)."""
    c = net.cfg
    if net.lk:
        from . import look as LK
        return LK.observe(net, ids)
    o, S = np.zeros((len(ids), 17)), []
    fl = sfl = 0
    for r, i in enumerate(ids):
        n = int(_own_n(net, i))
        if n >= 2:
            m, sd = _msd(net.tk_sx[i], net.tk_qx[i], n)
            o[r, 0], o[r, 1] = m[1], sd[1] if np.isfinite(sd[1]) else 0.0
            ks = (net.tk_n - 1 - np.arange(n)) % c.offer_tk
            o[r, 2] = _corr(net.tk_x[i, 0, ks] @ net.tk_x[i, 1, ks] / n, m[0], sd[0], m[1], sd[1])
            fl += 3 * 5 + 2 * n + 5
        sl = np.flatnonzero(net.src[i] < net.cap)
        if len(sl):
            f, a = features(net, i, net.src[i, sl], net.w[i, sl], False)
            sfl += a
            o[r, 4], o[r, 5] = np.abs(f[:, 1]).mean(), np.abs(f[:, 1]).max()
            fl += 3 * len(sl)
            S.append((np.full(len(sl), r), sl, net.src[i, sl], f))
        ch = np.flatnonzero(net.wu[i])
        if len(ch):
            f, a = features(net, i, ch, net.wu[i, ch], True)
            sfl += a
            aw = np.abs(f[:, 0]).sum()
            o[r, 6], o[r, 7], o[r, 15] = f[:, 0] @ f[:, 1] / aw, 1.0, aw
            fl += 4 * len(ch) + 1
            S.append((np.full(len(ch), r), c.FI + ch, np.full(len(ch), -1), f))
        box = net._box(i)[0]
        o[r, 11] = (box >= 0).sum() / (2 * c.R + 1) ** 2
        o[r, 8], o[r, 10] = len(sl) / c.FI, np.abs(net.w[i]).sum() / c.FI
        fl += box.size + 30 + 2 * len(sl)
    o[:, 9] = np.minimum(net.fo[ids] / c.FI, 2.0)
    o[:, 12], o[:, 13], o[:, 14] = net.a[ids], (net.t - net.birth[ids]) / c.T_d, net.b[ids]
    o[:, 16] = net.da
    fl += 11 * len(ids)
    net._syn = (tuple(np.concatenate(z) for z in zip(*S)) if S else None, sfl)
    net.cnt["tk_fl"] += fl + sfl
    net.cnt["tk_corr"] += sfl
    return o, fl


# ------------------------------------------------------------------------------ YOKED twin (CONTROL)
def rec_pre(net, i, t, syn, op):
    """Before HN i's decisions are applied: the recurrent / input (action, dz) that will take effect."""
    from .policy import DIE
    e = dict(t=int(t), i=int(i), rec=[], inp=[], made=([], []), lost=[])
    if syn is not None:
        for sl, sr, dz, a, *iv in zip(*syn):                # iv: --look, the interval index
            if sl >= net.cfg.FI:
                e["inp"].append((int(a), float(dz), *map(int, iv)))
            elif net.src[i, sl] == sr:                      # source not dead since the decision
                e["rec"].append((int(a), float(dz), *map(int, iv)))
    if net.rg:
        e["reach"] = net.rg_now.get(int(i))                 # None: no draw at this call (--look)
    if op == DIE:
        e["_h"] = np.flatnonzero((net.src == i).any(1)).tolist()
    net._made = e["made"]
    return e


def fan(net, i):
    return int((net.src[i] < net.cap).sum()), int((net.wu[i] != 0).sum())


def rec_post(net, e, op, slot, amt, cnt):
    h = e.pop("_h", [])
    if not net.alive[e["i"]]:
        e["lost"] = [x for x in h if x != e["i"]]
    e.update(op=int(op), slot=int(slot), amt=float(amt), cnt=float(cnt), N=net.N, fan=fan(net, e["i"]))
    net.rec.append(e)


def _eligible(net, i, t):
    m = net.alive & (net.birth < t)
    m[i] = False
    m[net.src[i][net.src[i] < net.cap]] = False
    return np.flatnonzero(m)


def yoked(cfg, ep_seed, rec, draw, check=True, shuffle=False):
    """CONTROL twin of a recorded development: same calls, times, divisions, deaths, biases, leaks; in each call the
    (keep / edit dz / cut) decisions are permuted over the HN's own recurrent (resp. input) synapses, and the accepted
    weights go to a uniform choice of the candidates the game offers the twin in that call (same draw rule and hash
    stream), recurrent and input apart. So N, positions, recurrent fan-in and input count match after every call.
    Two repairs keep that exact, counted in net.yk: 'short' = accepts that found fewer candidates than needed and
    took a uniform eligible HN / mask channel; 'die' = synapses dropped / re-sourced because the dead HN had other
    readers in the twin. --look: a call's recorded looks go to as many of the twin's own synapses, the ones due soonest,
    each with a permuted (decision, interval) pair; mismatches are counted in net.yk['due'] (look.yoked_due).
    --offer-range: each call draws with its recorded reach; shuffle=True: the reaches permuted among the HNs (reach.shuffled)."""
    from . import game as G
    from . import look as LK
    from . import reach as RG
    net = G.Net(cfg, ep_seed)
    assert net.rg or not shuffle
    assert cfg.offer_range < 2, "yoked twin not built for --offer-range 2"
    reach = [e.get("reach") for e in rec]
    if shuffle:
        reach = RG.shuffled(rec, cfg.K, np.random.default_rng([778, int(ep_seed), int(draw)]))
    rng = np.random.default_rng([777, int(ep_seed), int(draw)])
    net.yk = dict(short=0, die=0, made=0)

    def pick(c, k, pool):
        c = rng.permutation(np.asarray(c, np.int64))[:k]
        if len(c) < k:
            net.yk["short"] += k - len(c)
            c = np.concatenate([c, rng.choice(np.setdiff1d(pool, c), k - len(c), replace=False)])
        return c

    def syn(i, slots, srcs, dec):
        if not dec and not (net.lk and len(slots)):
            return
        if net.lk:
            q = LK.yoked_due(net, i, slots, len(dec), rng)
            slots, srcs = slots[q], srcs[q]
        assert len(dec) == len(slots), "yoked twin: fan-in diverged"
        p = rng.permutation(len(dec))
        if net.lk:
            LK.write(net, i, slots, np.zeros(len(dec)), [dec[q][2] for q in p])
        net.apply_syn(i, slots, srcs, np.array([dec[q][1] for q in p]), np.array([dec[q][0] for q in p]))

    for e, lam in zip(rec, reach):
        i, t = e["i"], e["t"]
        if net.lk:
            net.lk_c[i] += 1
        cands = net._offer_cands(i, t, lam)[0]                   # drawn before the cuts, as in the game
        sl, ch = np.flatnonzero(net.src[i] < net.cap), np.flatnonzero(net.wu[i])
        syn(i, sl, net.src[i, sl], e["rec"])
        syn(i, cfg.FI + ch, np.full(len(ch), -1), e["inp"])
        kr, ku = len(e["made"][0]), len(e["made"][1])
        el, msk = _eligible(net, i, t), net._in_mask(i)
        jr = pick([j for k, j, _ in cands if k == 0 and j in set(el.tolist())], kr, el)
        ju = pick([j for k, j, _ in cands if k == 1], ku, msk[net.wu[i, msk] == 0])
        net.yk["made"] += kr + ku
        off = (np.r_[np.zeros(kr, int), np.ones(ku, int)], np.r_[jr, ju], np.ones(kr + ku, bool),
               np.r_[e["made"][0], e["made"][1]])
        hold = {int(h): float(net.w[h][net.src[h] == i][0]) for h in np.flatnonzero((net.src == i).any(1))}
        net.apply_op(i, e["op"], e["slot"], e["amt"], e["cnt"], t, offer=off)
        if not net.alive[i]:
            for h in sorted(set(e["lost"]) - set(hold)):    # lost a synapse there, not here: drop a random one
                s = rng.choice(np.flatnonzero(net.src[h] < net.cap))
                net.apply_syn(h, [s], [net.src[h, s]], [0.0], [2])
                net.yk["die"] += 1
            for h in sorted(set(hold) - set(e["lost"]) - {i}):              # lost here, not there: new random source
                j = rng.choice(_eligible(net, h, t + 1))
                net._apply_offer(h, ([0], [j], [True], [hold[h]]), t + 1)
                net.yk["die"] += 1
        if check:
            assert net.N == e["N"] and fan(net, i) == e["fan"], (net.N, e["N"], fan(net, i), e["fan"])
    return net
