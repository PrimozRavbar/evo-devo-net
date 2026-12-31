"""Game ANSWER HNs (docs/game_answer_hns.md). One shared policy; the net itself answers; one global reward per clip. No trained readout.
Every weight, link, bias, leak, vote, birth and death is an output of the shared policy; nothing else changes the net."""
import numpy as np
from numba import njit

from . import envs as V

NO, NH, HS, HH, NACT = 16, 13, 4, 8, 8                      # synapse obs, HN obs, hidden units, actions
A_NOOP, A_DIV, A_DIE, A_WIRE, A_JOIN, A_LEAVE, A_BIAS, A_LEAK = range(NACT)
GENES = ("call_hn", "wire_n", "offer_in", "offer_any", "offer_near", "noise", "slow", "leak0", "vote_mean", "adapt", "scale", "gamma", "s_gate", "s_now", "s_mean", "curious",
         # how reward works, selfish synapses and the rest of the rules (version 7), all evolvable
         "cap", "trace", "base_rate", "base", "neg", "own", "local", "learn_max", "n0", "div_off", "step_off", "cut_off", "ticks", "dev", "lr")
F = 2 * 4 + 3                                               # sums a synapse call takes from its HN and from its source
SHAPES = (("SA", (HS, NO)), ("SB", (HS, NO)), ("SC", (3, HS)), ("SD", (3, NO)), ("GA", (NH,)), ("HA", (HH, NH)), ("HB", (NACT + 4, HH + 1)))
P = sum(int(np.prod(s)) for _, s in SHAPES)
DIM = P + len(GENES)
G0 = np.array([-3.0, 1.4, 0.0, 0.0, 0.0, -2.0, -4.6, -2.0, 0.0, 0.0, 0.0, 1.0, 3.0, 0.0, 0.0, -3.0,
               3.0, -2.0, -4.6, 3.0, 0.0, 3.0, -2.0, 3.0, 4.16, 3.0, 4.0, 6.0, 0.7, 6.4, -4.6])
"""Start genes. call 0.05; 4 synapses per WIRE; equal offers; noise 0.14; slow 0.01; leak 0.12; share of the clip mean (not end state) in a vote; how much of its running mean / running sd
a source takes out of the signal it sends; weight of the next vote in the reward; which sources let their synapses be called: offset, |state now|, |clip mean|; weight of novelty;
cap: most total |weight| the synapses into one HN may have together (20): over it all of them shrink, so they compete; trace: how much of the steps before stays in what learning sees
(it sees about 1 / (1 - trace) steps); base_rate, base: speed and share of the running mean of the reward taken off in the global dopamine; neg: size of negative dopamine;
own: how much of its own vote an HN takes off (local dopamine); local: share of the dopamine that only reaches HNs that took part in the answer; learn_max: learning ops per forward op
(at most 1); n0: silent HNs at the start (64); div_off, step_off, cut_off: how rare DIVIDE, how small weight steps, how rare CUT are for a policy that says 0; ticks: net steps per step of
an agent (2); dev: clips of development before training (600); lr: learning rate of the training after development (0.01)."""
OFF = np.array([-3.0, 1.4, 0.0, 0.0, 0.0, -2.0, -4.6, -2.0, -60.0, -60.0, -60.0, -60.0, 60.0, 0.0, 0.0, -60.0,
                60.0, -60.0, -4.6, 60.0, 0.0, 60.0, -60.0, 60.0, 4.16, 3.0, 4.0, 6.0, 0.7, 6.4, -4.6])     # the rules before a gene existed (for pad)


def start(seed):
    """Random policy, start genes; the only prior: rare CUT / DIE / DIVIDE, small weight changes (output offsets)."""
    th = np.random.default_rng(seed).normal(size=DIM) * 0.3
    th[P:] = G0
    return th


def unpack(th):
    out, k = [], 0
    for _, s in SHAPES:
        n = int(np.prod(s))
        out.append(np.ascontiguousarray(th[k:k + n].reshape(s)).astype(np.float64))
        k += n
    g = th[P:]
    e = np.exp(g[2:5] - g[2:5].max())
    sig = lambda v: 1 / (1 + np.exp(-v))  # noqa: E731
    genes = np.array([sig(g[0]), np.clip(np.round(np.exp(g[1])), 1, 64), *(e / e.sum()), np.exp(min(g[5], 3)), sig(g[6]), g[7], *(sig(v) if v > -50 else 0.0 for v in g[8:12]), *g[12:15], np.exp(min(g[15], 3.0)) if g[15] > -50 else 0.0,
                      np.exp(g[16]) if g[16] < 20 else 1e18, sig(g[17]) if g[17] > -50 else 0.0, sig(g[18]), sig(g[19]), np.exp(min(g[20], 3.0)), sig(g[21]), sig(g[22]) if g[22] > -50 else 0.0,
                      sig(g[23]), max(1.0, np.round(np.exp(min(g[24], 12.0)))), g[25], g[26], g[27], np.clip(np.round(np.exp(g[28])), 1, 16), max(1.0, np.round(np.exp(min(g[29], 12.0)))),
                      np.exp(np.clip(g[30], -12, 0))])
    return out, genes


@njit(cache=True, fastmath=True)
def forward(u, src, tgt, w, E, b, a, N, D, z, m, drive, off, gain, fresh=True):
    """Clip u (T, D) from x = 0. z = [input, x]: end state; m: clip mean. A source j sends (z_j - off_j) * gain_j."""
    T, sent = u.shape[0], np.zeros(D + N)
    if fresh:
        z[:D + N] = 0
    m[:D + N] = 0
    for t in range(T):
        for i in range(D):
            z[i] = u[t, i]
        for j in range(D + N):
            sent[j] = (z[j] - off[j]) * gain[j]
        for i in range(N):
            drive[i] = b[i]
        for e in range(E):
            drive[tgt[e]] += w[e] * sent[src[e]]
        for i in range(N):
            z[D + i] += a[i] * (np.tanh(drive[i]) - z[D + i])
        for i in range(D + N):
            m[i] += z[i]
    for i in range(D + N):
        m[i] /= T


@njit(cache=True)
def signal(mm, va, n, adapt, scale, off, gain):
    """Slow adaptation of the sent signal: from the source's own running mean and variance only."""
    for j in range(n):
        off[j] = adapt * mm[j]
        gain[j] = (va[j] + 1e-3) ** (-0.5 * scale)


@njit(cache=True)
def answer(z, m, q, vote, N, D, C, noise):
    s, n = np.zeros(C), np.zeros(C)
    for i in range(N):
        if vote[i] >= 0:
            s[vote[i]] += (1 - q) * z[D + i] + q * m[D + i]
            n[vote[i]] += 1
    best, k = -1e18, -1
    for c in np.random.permutation(C):                        # ties: random
        if n[c] > 0:
            v = s[c] / n[c] + (noise * np.random.normal() if noise > 0 else 0.0)
            if v > best:
                best, k = v, c
    return (k, best) if k >= 0 else (np.random.randint(C), 0.0)    # no voter at all: a random answer


@njit(cache=True)
def stash(z, m, el, zc, mc, vote, N, D, a, lam, new):
    """What learning will see of the step just made: states and part taken in the answer (+1 voted for it, -1 for another), added to the fading memory of the steps before."""
    q = 0.0 if new else lam
    for i in range(D + N):
        z[i] = q * z[i] + (1 - q) * zc[i]
        m[i] = q * m[i] + (1 - q) * mc[i]
    for i in range(N):
        el[i] = q * el[i] + (1 - q) * ((1.0 if vote[i] == a else -1.0) if vote[i] >= 0 else 0.0)


@njit(cache=True)
def part(f, SA, SB, SD, idx, val):
    for c in range(len(idx)):
        for q in range(SA.shape[0]):
            f[q] += SA[q, idx[c]] * val[c]
            f[SA.shape[0] + q] += SB[q, idx[c]] * val[c]
        for q in range(3):
            f[2 * SA.shape[0] + q] += SD[q, idx[c]] * val[c]


@njit(cache=True)
def grow(x, n):
    y = np.zeros(n, x.dtype)
    y[:len(x)] = x
    return y


@njit(cache=True)
def live(X, y, order, C, SA, SB, SC, SD, GA, HA, HB, genes, seed, n0, max_learn, max_ops, shuffle_d, won_on, plastic, st, k0, env, limit, div, ticks):
    """One life over the clips `order` from the net st. Returns the net, counters, history (reward sum, clips, N, E in 20 parts of the life).
    env >= 0: a moving agent instead of clips; order only gives the number of steps. The state is kept within an episode. What a step learns from is
    reward + gamma x the vote of the next answer (0 at the end of an episode); it is known one step later, so learning reads the states of the step before.
    CONTROL switches: shuffle_d (dopamine of the clip before), won_on 0 (no outcome bit), plastic 0 (HN actions off)."""
    np.random.seed(seed)
    D, T = X.shape[2], X.shape[1] if env < 0 else ticks
    call, wire_n, p_in, p_any, noise, slow, leak0 = genes[0], int(genes[1]), genes[2], genes[3], genes[5], genes[6], genes[7]
    src, tgt, w, age, vote, b, la, born, mu, va, mm = st
    N, E = len(b), len(w)
    capN, capE = max(2 * N, 256), max(2 * E, 4096)
    src, tgt, w, age = grow(src, capE), grow(tgt, capE), grow(w, capE), grow(age, capE)
    vote, b, la, born = grow(vote, capN), grow(b, capN), grow(la, capN), grow(born, capN)
    zc, mc, drive = np.zeros(D + capN), np.zeros(D + capN), np.zeros(capN)          # states now
    z, m = np.zeros(D + capN), np.zeros(D + capN)                                   # states learning reads
    es, eg, fixed, uo, ut = np.zeros(8), np.zeros((19, 19), np.int64), np.zeros(4), np.zeros(D), np.zeros((ticks, D))
    a0, r0, end0, new, ep, past, nbar = 0, 0.0, -1, True, 0.0, np.zeros(512), 0.0
    if env >= 0:
        fixed[:] = np.random.random(4)
        V.reset(env, es, eg, fixed)
    mu, va, mm, off, gain = grow(mu, D + capN), grow(va, D + capN), grow(mm, D + capN), np.zeros(D + capN), np.ones(D + capN)
    nin, nout = np.zeros(capN), np.zeros(D + capN)
    for e in range(E):
        nin[tgt[e]] += 1
        nout[src[e]] += 1
    a, el, tot = np.zeros(capN), np.zeros(capN), np.zeros(capN)
    for e in range(E):
        tot[tgt[e]] += abs(w[e])
    cap, lam, base_rate, base, neg, own, loc = genes[16], genes[17], genes[18], genes[19], genes[20], genes[21], genes[22]
    max_learn = min(max_learn, genes[23])
    rbar, fwd, learn, skipped, d_old, calls_s, calls_h, k = 1.0 / C if env < 0 else 0.0, 0.0, 0.0, 0, 0.0, 0.0, 0.0, 0
    o, oh, hs, hh = np.zeros(NO), np.zeros(NH), np.zeros(HS), np.zeros(HH)
    hist = np.zeros((20, 4))
    c_syn = 3 * 7.0 + 15.0 * HS + 2 * 3 * HS + 20         # per synapse call: three direct sums, HS product units, their outputs, step and CUT
    c_hn = 6.0 + 2 * HH * NH + 5 * HH + 2 * (NACT + 4) * (HH + 1) + 3 * NACT + 4
    for k in range(len(order)):
        i0 = order[k]
        for i in range(N):
            a[i] = 1 / (1 + np.exp(-la[i]))
        signal(mm, va, D + N, genes[9], genes[10], off, gain)
        h = min(19, k * 20 // len(order))
        if env < 0:
            forward(X[i0], src, tgt, w, E, b, a, N, D, zc, mc, drive, off, gain)
            ans, _ = answer(zc, mc, genes[8], vote, N, D, C, noise)
            r = 1.0 if ans == y[i0] else 0.0
            hist[h, 0] += r; hist[h, 1] += 1
            stash(z, m, el, zc, mc, vote, N, D, ans, 0.0, True)
        else:
            V.observe(env, es, eg, uo)
            for t in range(ticks):
                ut[t] = uo
            forward(ut, src, tgt, w, E, b, a, N, D, zc, mc, drive, off, gain, new)
            a1, q1 = answer(zc, mc, genes[8], vote, N, D, C, noise)
            isnew = new
            r1, end1 = V.step(env, es, eg, a1, limit)
            ep += r1
            new = end1 > 0
            if new:                                           # only finished episodes count
                hist[h, 0] += ep; hist[h, 1] += 1
                ep = 0.0
                V.reset(env, es, eg, fixed)
            nov = 0.0                                         # novelty of what the last action led to: how far the inputs are from their own running mean, in their own sd
            if genes[15] > 0:                                 # (an input that is rarely on counts most)
                for i in range(D):
                    nov += (uo[i] - mu[i]) ** 2 / (va[i] + 1e-3)
                nov = np.log1p(nov / D)
                nbar += 0.01 * (nov - nbar)
                learn += 5.0 * D + 6
            ans, r, first = a0, r0 + (genes[11] * q1 + genes[15] * (nov - nbar) if end0 == 0 else 0.0), end0 < 0
            a0, r0, end0 = a1, r1 / div, end1
        d = r - base * rbar
        rbar += base_rate * (r - rbar)
        if d < 0:
            d *= neg
        hist[h, 2] = N; hist[h, 3] = E
        if shuffle_d:                                        # CONTROL: the reward of the clip before, no relation to this answer
            if env < 0:
                d, d_old = d_old, d
            else:                                             # moving agent: the dopamine of a random earlier step (up to 512 back)
                d_old, past[k % 512] = past[np.random.randint(min(k, 512))] if k else 0.0, d
                d = d_old
        fwd += T * (2.0 * E + 7.0 * N + 2.0 * D)
        learn += 4.0 + 3 * C + N + T * N                     # votes with clip means, reward mean
        if fwd > max_ops:
            break
        if learn > max_learn * fwd or (env >= 0 and first):
            skipped += 1                                     # over the bound: no learning and no bookkeeping in this step
            if env >= 0:
                stash(z, m, el, zc, mc, vote, N, D, a0, lam, isnew)
                learn += 4.0 * (D + N)
            continue
        learn += 14.0 * (D + N) + T * D + 4 * N     # slow traces, sent-signal offsets and gains, clip means,
        s = max(slow, 1.0 / (k0 + k + 1))
        for i in range(D + N):
            q = zc[i] - mu[i]
            mu[i] += s * q
            va[i] += s * (q * q - va[i])
            mm[i] += s * (mc[i] - mm[i])
        # which HNs let their synapses change now (policy)
        gate = np.zeros(N, np.bool_)
        for i in range(N):
            won = el[i] if won_on else 0.0
            dl_ = d * (1 - loc + loc * abs(el[i]))            # global dopamine, part of it only for HNs that took part in the answer
            miss = dl_ - own * ((1 - genes[8]) * z[D + i] + genes[8] * m[D + i]) if vote[i] >= 0 else 0.0
            g = GA[0] - 2.0 + GA[1] * z[D + i] + GA[2] * m[D + i] + GA[3] * dl_ + GA[4] * abs(dl_) + GA[5] * (vote[i] >= 0) + GA[6] * won \
                + GA[7] * np.log1p(nin[i]) + GA[8] * np.log(va[D + i] + 1e-6) + GA[9] * rbar + GA[10] * np.log1p(k0 + k - born[i]) * 0.2 + GA[11] * b[i] + GA[12] * miss
            gate[i] = np.random.random() < 1 / (1 + np.exp(-g))
        learn += 36.0 * N
        # synapse calls
        ncut, c0 = 0, calls_s
        f_hn, f_src, open_s, n_open = np.zeros((N, F)), np.zeros((D + N, F)), np.zeros(D + N, np.bool_), 0
        any_hn = gate.any()
        for j in range(D + N if any_hn else 0):              # which sources let their synapses be called (policy), and the source's part of the call
            sd = np.sqrt(va[j] + 1e-6)
            o2, o3 = (z[j] - mu[j]) / sd, (m[j] - mm[j]) / sd
            g = genes[12] + genes[13] * abs(o2) + genes[14] * abs(o3)
            open_s[j] = g > 30 or np.random.random() < 1 / (1 + np.exp(-g))
            if open_s[j]:
                n_open += 1
                part(f_src[j], SA, SB, SD, np.array([2, 3, 4]), np.array([o2, o3, np.log(sd)]))
        n_gate = 0
        for i in range(N):                                   # the HN's part of the call, once per HN
            if gate[i]:
                n_gate += 1
                p = D + i
                dl_ = d * (1 - loc + loc * abs(el[i]))
                part(f_hn[i], SA, SB, SD, np.array([0, 5, 6, 7, 8, 9, 10, 11, 14, 15]), np.array([1.0, z[p], m[p], (z[p] - mu[p]) / np.sqrt(va[p] + 1e-6), dl_, 1.0 if vote[i] >= 0 else 0.0,
                     el[i] if won_on else 0.0, np.log1p(nin[i]), dl_ - own * ((1 - genes[8]) * z[p] + genes[8] * m[p]) if vote[i] >= 0 else 0.0, min(tot[i] / cap, 2.0)]))
        for e in range(E if n_gate and n_open else 0):
            i, j = tgt[e], src[e]
            if not gate[i] or not open_s[j]:
                continue
            o1, o12, o13 = w[e], 0.2 * np.log1p(k0 + k - age[e]), np.random.normal()
            y0 = f_hn[i, 2 * HS] + f_src[j, 2 * HS] + SD[0, 1] * o1 + SD[0, 12] * o12 + SD[0, 13] * o13
            y1 = f_hn[i, 2 * HS + 1] + f_src[j, 2 * HS + 1] + SD[1, 1] * o1 + SD[1, 12] * o12 + SD[1, 13] * o13
            y2 = f_hn[i, 2 * HS + 2] + f_src[j, 2 * HS + 2] + SD[2, 1] * o1 + SD[2, 12] * o12 + SD[2, 13] * o13
            for q in range(HS):
                v = (f_hn[i, q] + f_src[j, q] + SA[q, 1] * o1 + SA[q, 12] * o12 + SA[q, 13] * o13) \
                    * (f_hn[i, HS + q] + f_src[j, HS + q] + SB[q, 1] * o1 + SB[q, 12] * o12 + SB[q, 13] * o13)
                y0 += SC[0, q] * v; y1 += SC[1, q] * v; y2 += SC[2, q] * v
            calls_s += 1
            tot[i] -= abs(w[e])
            w[e] += min(max(y0, -10.0), 10.0) * np.exp(min(max(y1 - genes[26], -20.0), 0.0))
            w[e] = min(max(w[e], -20.0), 20.0)
            tot[i] += abs(w[e])
            if np.random.random() < 1 / (1 + np.exp(genes[27] - min(max(y2, -20.0), 20.0))):
                tgt[e] = -1 - i                               # CUT
                ncut += 1
        learn += c_syn * (calls_s - c0) + (2 * E if n_gate and n_open else 0) + (14.0 * (D + N) if any_hn else 0) + 2.0 * F * 3 * n_open + (2.0 * F * 10 + 24) * n_gate     # 2 E: finding the called synapses
        # HN calls
        N1, dead, n_h, offers, E0 = N, 0, 0, 0, E
        for i in range(N1):
            if np.random.random() >= call:
                continue
            n_h += 1
            p = D + i
            oh[0] = 1.0; oh[1] = mu[p]; oh[2] = np.log(va[p] + 1e-6) * 0.3; oh[3] = b[i]; oh[4] = la[i] * 0.3; oh[5] = np.log1p(nin[i])
            oh[6] = np.log1p(nout[p]); oh[7] = 1.0 if vote[i] >= 0 else 0.0
            oh[8] = (1.0 if vote[i] == ans else -1.0) if vote[i] >= 0 and won_on else 0.0
            oh[9] = d; oh[10] = rbar; oh[11] = 0.2 * np.log1p(k0 + k - born[i])
            oh[12] = np.random.normal()
            for u in range(HH):
                v = 0.0
                for q in range(NH):
                    v += HA[u, q] * oh[q]
                hh[u] = np.tanh(v)
            best, act, db, dl, w0, ws = -1e18, 0, HB[NACT, HH], HB[NACT + 1, HH], HB[NACT + 2, HH], HB[NACT + 3, HH] - 2.0
            for c in range(NACT):
                v = HB[c, HH]
                for u in range(HH):
                    v += HB[c, u] * hh[u]
                v += -np.log(-np.log(np.random.random() + 1e-300) + 1e-300) - (3.0 if c == A_DIE else genes[25] if c == A_DIV else 0.0)
                if v > best:
                    best, act = v, c
            for u in range(HH):
                db += HB[NACT, u] * hh[u]; dl += HB[NACT + 1, u] * hh[u]; w0 += HB[NACT + 2, u] * hh[u]; ws += HB[NACT + 3, u] * hh[u]
            if act == A_BIAS and plastic:
                b[i] = min(max(b[i] + db, -5.0), 5.0)
            elif act == A_LEAK and plastic:
                la[i] = min(max(la[i] + dl, -6.0), 6.0)
            elif not plastic:
                continue
            elif act == A_JOIN:
                vote[i] = np.random.randint(C)
            elif act == A_LEAVE:
                vote[i] = -1
            elif act == A_DIE and N1 - dead > 1:
                born[i] = -1
                dead += 1
            elif act == A_DIV:
                if N == capN:
                    capN *= 2
                    vote, b, la, born, a, drive, nin = grow(vote, capN), grow(b, capN), grow(la, capN), grow(born, capN), grow(a, capN), grow(drive, capN), grow(nin, capN)
                    el, tot = grow(el, capN), grow(tot, capN)
                    zc, mc, z, m, mu, va, mm, nout, off, gain = grow(zc, D + capN), grow(mc, D + capN), grow(z, D + capN), grow(m, D + capN), grow(mu, D + capN), grow(va, D + capN), grow(mm, D + capN), grow(nout, D + capN), grow(off, D + capN), grow(gain, D + capN)
                vote[N] = -1; b[N] = 0; la[N] = leak0; born[N] = k0 + k; nin[N] = 0; el[N] = 0; tot[N] = 0
                zc[D + N] = 0; mc[D + N] = 0; z[D + N] = 0; m[D + N] = 0; mu[D + N] = 0; va[D + N] = 0.1; mm[D + N] = 0; nout[D + N] = 0
                N += 1
            elif act == A_WIRE:
                ws = np.exp(min(ws, 1.0))                     # the policy also sets mean and spread of the new weights
                for _ in range(wire_n):
                    offers += 1
                    q = np.random.random()
                    if q < p_in:
                        j = np.random.randint(D)
                    elif q < p_in + p_any:
                        j = D + np.random.randint(N1)
                    else:                                     # near: an HN born around the same time (within 8 places in birth order)
                        j = D + (i + np.random.randint(1, 9) * (1 if np.random.random() < 0.5 else -1)) % N1
                    if E == capE:
                        capE *= 2
                        src, tgt, w, age = grow(src, capE), grow(tgt, capE), grow(w, capE), grow(age, capE)
                    src[E] = j; tgt[E] = i; w[E] = min(max(w0 + ws * np.random.normal(), -20.0), 20.0) if ws > 1e-9 else 0.0; age[E] = k0 + k
                    E += 1
        calls_h += n_h
        if E > E0:                                           # one synapse per pair: an offer of a source the HN already has fails
            wir = np.zeros(N, np.bool_)
            new_k = set([np.int64(-1)])
            for e in range(E0, E):
                wir[tgt[e]] = True
                new_k.add(np.int64(tgt[e]) * 100000000 + src[e])
            for e in range(E0):
                if tgt[e] >= 0 and wir[tgt[e]]:
                    learn += 4.0
                    key = np.int64(tgt[e]) * 100000000 + src[e]
                    if key in new_k:
                        new_k.remove(key)
            learn += E0 + 10.0 * (E - E0)
            q1 = E0
            for e in range(E0, E):
                key = np.int64(tgt[e]) * 100000000 + src[e]
                if key in new_k:
                    new_k.remove(key)
                    src[q1] = src[e]; tgt[q1] = tgt[e]; w[q1] = w[e]; age[q1] = age[e]
                    nin[tgt[e]] += 1; nout[src[e]] += 1; tot[tgt[e]] += abs(w[q1])
                    q1 += 1
            E = q1
        learn += c_hn * n_h + 10.0 * offers + N
        if ncut or dead:
            learn += 8.0 * (E + N)
        if ncut or dead:                                     # drop cut synapses and those of dead HNs, close the gaps
            to = np.full(D + N, -1)
            q = 0
            for j in range(D):
                to[j] = j
            for i in range(N):
                if born[i] != -1:
                    to[D + i] = D + q
                    zc[D + q] = zc[D + i]; mc[D + q] = mc[D + i]; z[D + q] = z[D + i]; m[D + q] = m[D + i]; el[q] = el[i]
                    vote[q] = vote[i]; b[q] = b[i]; la[q] = la[i]; born[q] = born[i]
                    mu[D + q] = mu[D + i]; va[D + q] = va[D + i]; mm[D + q] = mm[D + i]
                    q += 1
            N, q = q, 0
            nin[:] = 0; nout[:] = 0; tot[:] = 0
            for e in range(E):
                if tgt[e] >= 0 and to[D + tgt[e]] >= 0 and to[src[e]] >= 0:
                    src[q] = to[src[e]]; tgt[q] = to[D + tgt[e]] - D; w[q] = w[e]; age[q] = age[e]
                    nin[tgt[q]] += 1; nout[src[q]] += 1; tot[tgt[q]] += abs(w[q])
                    q += 1
            E = q
        over = False                                         # selfish synapses: an HN over its cap shrinks all its synapses together
        for i in range(N):
            over = over or tot[i] > cap
        learn += N
        if over:
            for e in range(E):
                if tot[tgt[e]] > cap:
                    w[e] *= cap / tot[tgt[e]]
                    learn += 2
            for i in range(N):
                tot[i] = min(tot[i], cap)
            learn += E + N
        if env >= 0:
            stash(z, m, el, zc, mc, vote, N, D, a0, lam, isnew)
            learn += 4.0 * (D + N)
    return (src[:E].copy(), tgt[:E].copy(), w[:E].copy(), age[:E].copy(), vote[:N].copy(), b[:N].copy(), la[:N].copy(), born[:N].copy(), mu[:D + N].copy(), va[:D + N].copy(), mm[:D + N].copy()), \
        np.array([fwd, learn, skipped, calls_s, calls_h, k + 1.0]), hist


@njit(cache=True)
def frozen(X, idx, st, C, seed, genes):
    """Answers of the frozen net, no noise, no policy."""
    np.random.seed(seed)
    src, tgt, w, _, vote, b, la, _, _, va, mm = st
    N, D = len(b), X.shape[2]
    z, m, drive, a, out = np.zeros(D + N), np.zeros(D + N), np.zeros(N), 1 / (1 + np.exp(-la)), np.zeros(len(idx), np.int64)
    off, gain = np.zeros(D + N), np.ones(D + N)
    signal(mm, va, D + N, genes[9], genes[10], off, gain)
    for q in range(len(idx)):
        forward(X[idx[q]], src, tgt, w, len(w), b, a, N, D, z, m, drive, off, gain)
        out[q] = answer(z, m, genes[8], vote, N, D, C, 0.0)[0]
    return out


def seed_net(n0, leak0, D):
    """n0 silent HNs without any synapse."""
    i = np.zeros(0, np.int64)
    return i, i.copy(), np.zeros(0), i.copy(), np.full(n0, -1), np.zeros(n0), np.full(n0, float(leak0)), np.zeros(n0, np.int64), np.zeros(D + n0), np.full(D + n0, 0.1), np.zeros(D + n0)


def develop(th, X, y, order, C, seed, n0=None, max_learn=1.0, max_ops=2e11, shuffle_d=False, won_on=True, plastic=True, st=None, k0=0):
    """k0: clips the net st has already lived (ages go on)."""
    W, g = unpack(th)
    return live(X, y, order, C, *W, g, seed, 0, max_learn, max_ops, shuffle_d, won_on, plastic, st or seed_net(n0 or int(g[24]), g[7], X.shape[2]), k0, -1, 0, 1.0, 1)


def agent(th, name, steps, seed, n0=None, max_learn=1.0, max_ops=2e11, shuffle_d=False, won_on=True, plastic=True):
    """One life of a moving agent (answer/envs.py). Score: mean return of the episodes that end in the last quarter of the life, learning on; none: the worst return."""
    W, g = unpack(th)
    e, D, A, limit, div = V.ENVS[name]
    st, c, h = live(np.zeros((1, 1, D), np.float32), np.zeros(1, np.int64), np.zeros(steps, np.int64), A, *W, g, seed, 0, max_learn, max_ops, shuffle_d, won_on, plastic,
                    seed_net(n0 or int(g[24]), g[7], D), 0, e, limit, div, int(g[28]))
    lived = min(max((c[5] / steps - 0.75) * 4, 0.0), 1.0)     # a life that ends early (op budget) gets the worst return for the steps it did not live
    n = h[15:, 1].sum()
    return st, c, h, lived * h[15:, 0].sum() / n + (1 - lived) * V.WORST[name] if n else V.WORST[name]


def hand():
    """CONTROL only, never a start genome: a hand-set policy that random-wires silent HNs and teaches voters with the reward. Shows what the game can express."""
    SA, SB, SC, SD = np.zeros((HS, NO)), np.zeros((HS, NO)), np.zeros((3, HS)), np.zeros((3, NO))
    SA[0, 14] = 1; SB[0, 2] = 1; SC[0, 0] = 1                    # noqa: E702  (d - own vote) x source
    SA[1, 0] = 1; SA[1, 9] = -1; SB[1, 12] = 1; SC[1, 1] = -14   # noqa: E702  silent HNs: weights settle with age
    SA[2, 0] = 1; SA[2, 9] = -1; SB[2, 13] = 1; SC[0, 2] = .7    # noqa: E702  silent HNs: random weights
    SA[3, 9] = 1; SB[3, 11] = 1; SC[1, 3] = -1                   # noqa: E702  voters: step / number of synapses
    SD[1, [0, 4, 9, 10]] = 4, -1, -3, 3
    SD[2, 0] = -9
    GA, HA, HB = np.zeros(NH), np.zeros((HH, NH)), np.zeros((NACT + 4, HH + 1))
    GA[[0, 5, 6, 10]] = 5, 3.5, 4, -4
    HA[0, 7] = 5
    HA[1, [0, 5]] = -9, 3
    HA[2, 12] = 1
    HB[:NACT, HH] = 0, -2.5, -30, 2, -3.5, -30, -1, -30
    HB[A_JOIN, 0] = -6
    HB[A_WIRE, 1] = -8
    HB[NACT, 2] = .3
    HB[NACT + 3, HH] = -60
    th = np.concatenate([v.ravel() for v in (SA, SB, SC, SD, GA, HA, HB)] + [OFF])
    th[P + 8] = 0; th[P + 11] = 1                                # noqa: E702
    th[P] = -2
    return th


def pad(th):
    """Genomes of earlier versions: what they did not have is off / unread / 0, so they follow the rules they were evolved under (the learning bound is 1 now)."""
    if len(th) == DIM:
        return th
    for no, rows, ng in ((15, 12, 16), (15, 12, 15), (15, 12, 11), (15, 10, 11), (14, 10, 9), (14, 10, 8)):
        sh = [(HS, no), (HS, no), (3, HS), (3, no), (NH,), (HH, NH), (rows, HH + 1)]
        if len(th) == sum(int(np.prod(x)) for x in sh) + ng:
            break
    else:
        raise ValueError(f"unknown genome size {len(th)}")
    k, out = 0, []
    for q, x in enumerate(sh):
        v = th[k:k + int(np.prod(x))].reshape(x)
        k += v.size
        if q in (0, 1, 3):
            v = np.c_[v, np.zeros((len(v), NO - no))]
        elif q == 4 and no == 14:
            v = np.r_[v[:12], 0.0]                           # was unused
        elif q == 6 and rows == 10:
            v = np.r_[v, np.zeros((2, HH + 1))]
            v[-1, -1] = -60                                  # new synapses start at weight 0
        out.append(v.ravel())
    return np.concatenate(out + [th[k:], OFF[ng:]])
