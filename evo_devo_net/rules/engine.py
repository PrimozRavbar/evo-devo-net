"""Engine of the game RULES AS PROGRAMS: runs the programs of a genome (rules/genome.py) on every HN, synapse and the whole net. It holds no rule of its own beyond the declared fixed list:
elementary ops, elementary body changes, locality, the interface (inputs, reward, votes) and limits.
Fixed places: H0 output (inputs: the input value), H1 vote strength, H2 option voted for (< 0: none), H3 read only: +1 / -1 / 0 = its option was answered / another / no vote, H4 = 1;
S0 weight, S1 = 1; G0 = 1, G1 reward, G2 end of episode, G3 value of the answer given. Inputs hold places like HNs and run STEP and HN too, but have no incoming synapses, no vote, no action."""
import numpy as np
from numba import njit

from ..answer import envs as V
from . import genome as GN

HP, SP, GP, PROD = GN.HP, GN.SP, GN.GP, GN.OP["prod"]
LIM = 50.0
MOST_N, MOST_E = 4_000_000, 8_000_000                       # memory of this machine (safety stop, counted)
COST = np.array([0, 3, 2, 4, 1, 1, 2, 5, 4, 5, 5, 5, 3, 3, 3, 0, 1, 1, 2, 1, 1, 1, 5], np.float64)    # ops per entity; in / out / near / all add their own


@njit(cache=True)
def calc(op, a, b, c1, c2, old):
    if op == 1:
        y = c1 * a + c2 * b
    elif op == 2:
        y = c1 * a * b
    elif op == 3:
        y = c1 * a / (abs(b) + abs(c2) + 1e-2)
    elif op == 4:
        y = min(a, b)
    elif op == 5:
        y = max(a, b)
    elif op == 6:
        y = c1 * abs(a)
    elif op == 7:
        y = np.tanh(c1 * a + c2)
    elif op == 8:
        y = min(max(c1 * a + c2, 0.0), 1.0)
    elif op == 9:
        y = np.sin(c1 * a + c2)
    elif op == 10:
        y = np.exp(min(c1 * a + c2, 4.0))
    elif op == 11:
        y = c1 * np.log(abs(a) + 1e-6)
    elif op == 12:
        y = 1.0 if a > c1 * b + c2 else 0.0
    elif op == 13:
        y = old + (a - old) / (1 + np.exp(-c1))
    elif op == 14:
        y = c1 * np.random.normal()
    elif op == 15:
        y = c1
    else:
        y = a                                                # copy, and what a collect / read op brought
    return y if -LIM < y < LIM else (LIM if y >= LIM else -LIM if y <= -LIM else 0.0)


@njit(cache=True)
def reach(near, x, side):
    """How many cells of the grid away is still looked at: x = 0 the short distance `near`, x = 1 the whole grid, between them evenly on a log scale."""
    x = min(max(x, 0.0), 1.0)
    return min(side, max(1.0, near ** (1 - x) * max(near, side) ** x))


@njit(cache=True)
def square(x, y, r):
    """Number of the square with side r that holds the point."""
    return int(x // r) * 2097152 + int(y // r)


@njit(cache=True)
def slot(key, mask):
    k = key * 2654435761
    return (k ^ (k >> 17)) & mask


@njit(cache=True)
def squares(H, D, N, r):
    """The HNs by square: a hash table. -> table of squares, number of the square of each HN, where each square starts in the list, the list"""
    size = 16
    while size < 2 * N:
        size *= 2
    table, no, of, n = np.full(size, -1), np.zeros(size, np.int64), np.empty(N, np.int64), 0
    for i in range(N):
        key = square(H[D + i, HP], H[D + i, HP + 1], r)
        k = slot(key, size - 1)
        while table[k] >= 0 and table[k] != key:
            k = (k + 1) & (size - 1)
        if table[k] < 0:
            table[k], no[k] = key, n
            n += 1
        of[i] = no[k]
    at = np.zeros(n + 1, np.int64)
    for i in range(N):
        at[of[i] + 1] += 1
    for q in range(n):
        at[q + 1] += at[q]
    lst, pos = np.empty(N, np.int64), at.copy()
    for i in range(N):
        lst[pos[of[i]]] = i
        pos[of[i]] += 1
    return table, no, of, at, lst


@njit(cache=True)
def who(table, no, at, lst, x, y, r):
    """A random HN of the square that holds the point, -1: empty."""
    key, k = square(x, y, r), slot(square(x, y, r), len(table) - 1)
    while table[k] >= 0:
        if table[k] == key:
            q = no[k]
            return lst[at[q] + np.random.randint(at[q + 1] - at[q])]
        k = (k + 1) & (len(table) - 1)
    return -1


@njit(cache=True)
def apart(H, i, j):
    return np.sqrt((H[i, HP] - H[j, HP]) ** 2 + (H[i, HP + 1] - H[j, HP + 1]) ** 2)


@njit(cache=True)
def grid(v, side):
    return min(max(np.floor(v), 0.0), side - 1.0)


@njit(cache=True)
def packed(I, S, src, tgt, E):
    """Speed only: the synapse places that `in` / `out` read, one after the other in memory, and short copies of the ends. Same numbers."""
    col, n = np.full(SP, -1), 0
    for q in range(len(I)):
        if 16 <= I[q, 0] <= 17 and col[I[q, 3]] < 0:
            col[I[q, 3]] = n
            n += 1
    W, a, b = np.empty((n, E)), np.empty(E if n else 0, np.int32), np.empty(E if n else 0, np.int32)
    for c in range(SP):
        if col[c] >= 0:
            w = W[col[c]]
            for e in range(E):
                w[e] = S[e, c]
    if n:
        for e in range(E):
            a[e], b[e] = src[e], tgt[e]
    return W, col, a, b


@njit(cache=True)
def nodes(I, K, H, S, G, src, tgt, E, N, D, near):
    return nodes_(I, K, H, packed(I, S, src, tgt, E), G, E, N, D, near)


@njit(cache=True)
def nodes_(I, K, H, pack, G, E, N, D, near):
    """One run of STEP or HN: instruction by instruction, all HNs at once. Returns its ops."""
    M, ops, got = D + N, 0.0, np.zeros(D + N)
    W, col, src, tgt = pack
    h_ = np.empty(M)
    for q in range(len(I)):
        op, to, a, b = I[q]
        c1, c2 = K[q]
        if to == 3 or to == 4:                               # read-only places
            continue
        ops += COST[op] * M
        if 16 <= op <= 20:
            got[:] = 0
            if op <= 17:
                for i in range(M):
                    h_[i] = H[i, a]
                w = W[col[b]]
            if op == 16:
                for e in range(E):
                    got[D + tgt[e]] += w[e] * h_[src[e]]
                ops += 2 * E
            elif op == 17:
                for e in range(E):
                    got[src[e]] += w[e] * h_[D + tgt[e]]
                ops += 2 * E
            elif op == 18:                                   # mean of the other HNs in its square of the grid; side of the square: a number of the line
                of = squares(H, D, N, reach(near[0], c1, near[1]))[2]
                v, n = np.zeros(N), np.zeros(N)
                for i in range(N):
                    v[of[i]] += H[D + i, a]
                    n[of[i]] += 1
                for i in range(N):
                    got[D + i] = (v[of[i]] - H[D + i, a]) / max(n[of[i]] - 1, 1)
                ops += 20 * N
            elif op == 19:
                v = 0.0
                for i in range(N):
                    v += H[D + i, a]
                got[:] = v / N
                ops += N
            else:
                got[:] = G[a]
            for i in range(M):
                if to or i >= D:
                    H[i, to] = calc(op, got[i], 0.0, c1, c2, 0.0)
        else:
            for i in range(M):
                if to or i >= D:                             # the output place of an input is the input
                    H[i, to] = calc(op, H[i, a], H[i, b], c1, c2, H[i, to])
    return ops


@njit(cache=True)
def hn_line(L, c1, c2, H, S, G, src, tgt, E, N, D, near):
    """One line of LEARN run by every HN (inputs too). In and out of synapses, near, all: as in STEP. Places read: own or global. Returns its ops."""
    op, to, M = L[1], L[2], D + N
    if to == 3 or to == 4:
        return 0.0
    if 16 <= op <= 19:
        I, K = np.zeros((1, 4), np.int64), np.zeros((1, 2))
        I[0, 0], I[0, 1], I[0, 2], I[0, 3], K[0, 0], K[0, 1] = op, to, L[3] % HP, L[4] % SP, c1, c2
        return nodes(I, K, H, S, G, src, tgt, E, N, D, near)
    a, b, c = L[3], L[4], L[5]
    for i in range(M):
        if to or i >= D:
            x = H[i, a % HP] if a < 3 * HP else G[a - 3 * HP]
            y = H[i, b % HP] if b < 3 * HP else G[b - 3 * HP]
            if op == PROD:
                x, y = H[i, to] + c1 * x * y * (H[i, c % HP] if c < 3 * HP else G[c - 3 * HP]), 0.0
            H[i, to] = calc(op, x, y, c1, c2, H[i, to])
    return COST[op] * M


@njit(cache=True)
def net_line(L, c1, c2, G, H, D, N):
    """One line of LEARN run once for the whole net. Places read: global (all: the mean of an HN place)."""
    op, to, ops = L[1], L[2], COST[L[1]]
    if to < 4:
        return 0.0
    a, b, c = L[3], L[4], L[5]
    a, b, c = (a % GP if a < 3 * HP else a - 3 * HP), (b % GP if b < 3 * HP else b - 3 * HP), (c % GP if c < 3 * HP else c - 3 * HP)
    x, y = G[a], G[b]
    if op == 19:
        x = 0.0
        for i in range(N):
            x += H[D + i, L[3] % HP]
        x /= N
        ops += N
    elif op == PROD:
        x = G[to] + c1 * x * y * G[c]
    G[to] = calc(op, x, y, c1, c2, G[to])
    return ops


@njit(cache=True)
def place(k, s, H, G, i, j):
    return s[k % SP] if k < HP else H[i, k - HP] if k < 2 * HP else H[j, k - 2 * HP] if k < 3 * HP else G[k - 3 * HP]


@njit(cache=True)
def curve(k, v):
    return np.tanh(v) if k == 0 else max(v, 0.0) if k == 1 else np.sin(v) if k == 2 else min(max(v, 0.0), 1.0)


@njit(cache=True)
def pnet(x, A, B, k, y):
    for c in range(len(B)):
        y[c] = B[c, -1]
    for u in range(len(A)):
        v = A[u, -1]
        for q in range(len(x)):
            v += A[u, q] * x[q]
        v = curve(k, v)
        for c in range(len(B)):
            y[c] += B[c, u] * v


@njit(cache=True)
def sigm(v):
    return 1 / (1 + np.exp(-min(max(v, -50.0), 50.0)))


@njit(cache=True)
def lengths(sp, g, H, S, src, tgt, E, D, move):
    """After moves: every axon follows the distance of its ends as far as the rules say; growth has its price, paid by the receiving HN. Returns the ops."""
    p = int(g[-1])
    for e in range(E):
        i = D + tgt[e]
        x = sp[5] * (apart(H, src[e], i) - S[e, SP])
        S[e, SP] += x
        if g[19] != 0:
            H[i, p] = pay(H[i, p], g[19] * x / sp[0])
        if sp[8] > 0:
            S[e, int(sp[13])] = np.log1p(S[e, SP])
    return (14.0 + (4 if g[19] != 0 else 0) + (5 if sp[8] > 0 else 0)) * E


@njit(cache=True)
def sense(sp, H, S, src, tgt, E, N, D):
    """What the HNs feel of space, each only if its switch is on, into places they can read. Returns the ops."""
    ops = 0.0
    for q in range(4):
        p = int(sp[14 + q])
        if sp[9 + q] <= 0 or p == 3 or p == 4:
            continue
        if q == 0:
            of, at = squares(H, D, N, sp[4])[2:4]
            for i in range(N):
                H[D + i, p] = np.log(at[of[i] + 1] - at[of[i]])
            ops += 20.0 * N
        elif q == 3:
            for i in range(D, D + N):
                H[i, p] = np.log1p(np.sqrt(H[i, HP + 2] ** 2 + H[i, HP + 3] ** 2))
            ops += 10.0 * N
        else:
            v, n = np.zeros(D + N), np.zeros(D + N)
            for e in range(E):
                i = D + tgt[e] if q == 1 else src[e]
                v[i] += np.log1p(S[e, SP])
                n[i] += 1
            for i in range(D, D + N):
                H[i, p] = v[i] / max(n[i], 1)
            ops += 7.0 * E + 2.0 * N
    return ops


@njit(cache=True)
def upkeep(g, H, S, src, tgt, E, N, D, r, side):
    """g-costs of one learning step that do not depend on an action: paid into debt if need be (an HN in debt can no longer buy what has a price; it is never killed by it). Returns the ops."""
    p, ops, q = int(g[-1]), 0.0, 1 / side
    if g[6] != 0 or g[10] != 0 or g[14] != 0 or g[15] != 0 or g[16] != 0:
        for i in range(D, D + N):
            H[i, p] = pay(H[i, p], g[6] + g[10] * abs(H[i, 0]) - g[14] - g[15] * r - g[16] * H[i, 3])
        ops += 10.0 * N
    if g[4] != 0 or g[5] != 0:
        for e in range(E):
            x = g[4]
            if g[5] != 0:
                x += g[5] * (S[e, SP] * q) ** g[3]
            H[D + tgt[e], p] = pay(H[D + tgt[e], p], x)
        ops += (3.0 if g[5] == 0 else 20.0) * E
    return ops


@njit(cache=True)
def pay(cash, price):
    return min(max(cash - price, -LIM), LIM)


@njit(cache=True)
def path(src, tgt, S, E, H, N, D, C, steps):
    """R of one net step: 2 per synapse + 7 per HN on a path from an input to a voter; weight 0 does not count, nor paths longer than the net steps available."""
    far = 1 << 30
    f, g = np.full(D + N, far), np.full(D + N, far)
    for j in range(D):
        f[j] = 0
    for i in range(N):
        if H[D + i, 2] >= 0:
            g[D + i] = 0
    for dirn in range(2):
        for _ in range(steps):
            ch = False
            for e in range(E):
                if S[e, 0] != 0:
                    j, i = src[e], D + tgt[e]
                    if dirn == 0 and f[j] + 1 < f[i]:
                        f[i] = f[j] + 1
                        ch = True
                    if dirn == 1 and g[i] + 1 < g[j]:
                        g[j] = g[i] + 1
                        ch = True
            if not ch:
                break
    n = s = 0
    for i in range(D, D + N):
        n += f[i] + g[i] <= steps
    for e in range(E):
        s += S[e, 0] != 0 and f[src[e]] + 1 + g[D + tgt[e]] <= steps
    return 2.0 * s + 7.0 * n, n


@njit(cache=True)
def answer(H, N, D, C, power, noise):
    s, n = np.zeros(C), np.zeros(C)
    for i in range(D, D + N):
        if H[i, 2] >= 0:
            c = int(H[i, 2]) % C
            s[c] += H[i, 1]
            n[c] += 1
    best, k = -1e18, -1
    for c in np.random.permutation(C):
        if n[c] > 0:
            v = s[c] / n[c] ** power + noise * np.random.normal()
            if v > best:
                best, k = v, c
    return (k, best) if k >= 0 else (np.random.randint(C), 0.0)


@njit(cache=True)
def think(u, H, S, G, src, tgt, E, N, D, I, K, near, ticks, reset, birth, fresh):
    """The net on one clip / one step of an agent: STEP `ticks` times per input. Returns the ops really spent."""
    ops = 0.0
    if fresh:
        for q in range(HP):
            if reset[q] and q != 2 and q != 4:
                H[:D + N, q] = birth[q]
    pack = packed(I, S, src, tgt, E)                         # STEP never writes a synapse
    for t in range(len(u)):
        H[:D, 0] = u[t]
        for _ in range(ticks):
            ops += nodes_(I, K, H, pack, G, E, N, D, near)
    return ops


@njit(cache=True)
def bigger(x, n):
    y = np.zeros((n, x.shape[1]))
    y[:len(x)] = x
    return y


@njit(cache=True)
def bigger1(x, n):
    y = np.zeros(n, x.dtype)
    y[:len(x)] = x
    return y


@njit(cache=True)
def live(X, y, order, C, stI, stK, L, LK, kinds, misc, g, sp, reset, birth, sbirth, hin, hA, hB, hto, sin_, sA, sB, sto, seed, credit, max_ops, max_learn, shuffle_d, env, limit, div):
    """One development. env >= 0: a moving agent, `order` only gives the number of steps.
    Counters: 0 ops of the net on paths (R), 1 all other ops (learning), 2 steps without learning, 3 synapse calls, 4 HN calls, 5 steps lived, 6 N on paths, 7 stopped by the op limit."""
    np.random.seed(seed)
    fixed = np.random.random(4)
    D, N, E = X.shape[2], int(misc[0]), 0
    ticks, near, power, noise, pc, pt, ps, crv = int(misc[3]), np.array([misc[12], sp[0]]), misc[11], misc[13], int(misc[15]), int(misc[16]), int(misc[17]), int(misc[18])
    H, S, src, tgt, G = np.zeros((D + max(2 * N, 256), HP + 4)), np.zeros((4096, SP + 1)), np.zeros(4096, np.int64), np.zeros(4096, np.int64), np.zeros(GP)
    H[:D + N, :HP] = birth
    for j in range(D + N):                                   # places on the grid (columns after the places; then the last move): inputs on a ring, the first HNs at random inside a disc, same centre
        a, b = (2 * np.pi * j / D, sp[2]) if j < D else (2 * np.pi * np.random.random(), sp[1] * np.sqrt(np.random.random()))
        H[j, HP], H[j, HP + 1] = grid(sp[0] / 2 + b * np.cos(a), sp[0]), grid(sp[0] / 2 + b * np.sin(a), sp[0])
    moved, mover, by_s, by_t, by_n, seen = False, False, False, False, False, False      # moved: axons may not have their length yet
    use_len = sp[8] > 0 or sp[10] > 0 or sp[11] > 0 or g[5] != 0 or g[19] != 0
    ms, mt = np.zeros((1, 3)), np.zeros((1, 3))
    for q in range(len(kinds)):
        by_s, by_t = by_s or kinds[q, 40] != 0, by_t or kinds[q, 41] != 0
        by_n = by_n or kinds[q, 42] != 0
        mover = mover or by_s or by_t or by_n or kinds[q, 43] != 0
    H[:D, 2] = -1
    H[:D + N, 3], H[:D + N, 4] = 0, 1
    G[0] = 1
    es, eg, uo, new = np.zeros(8), np.zeros((19, 19), np.int64), np.zeros((1, D)), True
    if env >= 0:
        V.reset(env, es, eg, fixed)
    R, learn, skipped, calls_s, calls_h, stopped, ep = 0.0, 0.0, 0, 0, 0, 0.0, 0.0
    hist, past, n_past = np.zeros((20, 4)), np.zeros(512), 0
    r1, np_, stale, k = 0.0, 0, 0, -1
    steps = (X.shape[1] if env < 0 else 64) * ticks
    xh, yh, xs, ys = np.zeros(len(hin)), np.zeros(len(hB)), np.zeros(len(sin_)), np.zeros(len(sB))
    c_h = 2.0 * hA.size + 5 * len(hA) + 2.0 * hB.size + 3 * len(kinds)
    c_p = 2.0 * sA.size + 5 * len(sA) + 2.0 * sB.size + 3    # synapse P-net, per call
    s = np.zeros(SP)
    purse = int(g[-1])
    if purse == 3 or purse == 4:                             # read-only places cannot be paid from: everything is free
        g = np.zeros(len(g))
    for k in range(len(order)):
        h = min(19, k * 20 // len(order))
        if env < 0:
            ops, T = think(X[order[k]], H, S, G, src, tgt, E, N, D, stI, stK, near, ticks, reset, birth, True), X.shape[1]
        else:
            V.observe(env, es, eg, uo[0])
            ops, T = think(uo, H, S, G, src, tgt, E, N, D, stI, stK, near, ticks, reset, birth, new), 1
        ans, val = answer(H, N, D, C, power, noise)
        if env < 0:
            r, end = 1.0 if ans == y[order[k]] else 0.0, 1.0
            hist[h, 0] += r; hist[h, 1] += 1
        else:
            r, e1 = V.step(env, es, eg, ans, limit)
            ep += r
            end = 1.0 if e1 > 0 else 0.0
            r /= div
            new = e1 > 0
            if new:
                hist[h, 0] += ep; hist[h, 1] += 1
                ep = 0.0
                V.reset(env, es, eg, fixed)
        if stale == 0:
            r1, np_ = path(src, tgt, S, E, H, N, D, C, steps)
        stale = (stale + 1) % 8
        R += min(r1 * T * ticks, ops)
        learn += max(ops - r1 * T * ticks, 0.0) + 2.0 * N + 3 * C
        hist[h, 2] = N; hist[h, 3] = E
        if R + learn > max_ops or N > MOST_N or E > MOST_E:
            stopped = 1.0
            break
        allow = max_learn * R + credit * max(0.0, 1 - 2.0 * k / len(order))          # the start credit fades to 0 at half of the development
        if learn > allow:
            skipped += 1
            continue
        G[1], G[2], G[3] = r, end, val
        if shuffle_d:                                        # CONTROL: the reward of a random earlier step
            now = r
            if n_past:
                G[1] = past[np.random.randint(min(n_past, 512))]
            past[n_past % 512] = now
            n_past += 1
        for i in range(D, D + N):
            H[i, 3] = 0.0 if H[i, 2] < 0 else 1.0 if int(H[i, 2]) % C == ans else -1.0
        seen = False
        if moved and use_len:                                # a length nobody reads or pays for is only worked out at the end
            learn += lengths(sp, g, H, S, src, tgt, E, D, moved)
            moved = 0 < sp[5] < 1
        learn += 2.0 * N + sense(sp, H, S, src, tgt, E, N, D) + upkeep(g, H, S, src, tgt, E, N, D, G[1], sp[0])
        at, done = 0, 0
        while at < len(L):                                   # the list, top to bottom
            p = L[at, 0]
            if p == 0:
                learn += net_line(L[at], LK[at, 0], LK[at, 1], G, H, D, N)
            elif p == 1:
                learn += hn_line(L[at], LK[at, 0], LK[at, 1], H, S, G, src, tgt, E, N, D, near)
                if 16 <= L[at, 1] <= 19 and (g[11] != 0 or g[12] != 0):
                    x = g[11] + (g[12] * min(1.0, reach(near[0], LK[at, 0], sp[0]) / sp[0]) if L[at, 1] == 18 else g[12] if L[at, 1] == 19 else 0.0)
                    for i in range(D, D + N):
                        H[i, purse] = pay(H[i, purse], x)
                    learn += 3.0 * N + 5
            elif p <= 3:                                     # synapse lines in a row: one pass over the synapses (they write only their own places). Called if the receiving HN and the sender both are
                done, c_s = at, 12.0
                while done < len(L) and 2 <= L[done, 0] <= 3:
                    c_s += COST[L[done, 1]] if L[done, 0] == 2 else c_p
                    done += 1
                og, op_ = np.zeros(N, np.bool_), np.zeros(D + N, np.bool_)
                for i in range(N):
                    og[i] = np.random.random() < sigm(misc[6] * H[D + i, pt] + misc[7])
                for j in range(D + N):
                    op_[j] = np.random.random() < sigm(misc[8] * H[j, ps] + misc[9])
                n, q1 = 0, 0
                for e in range(E):
                    i, j, keep = D + tgt[e], src[e], True
                    if og[tgt[e]] and op_[j]:
                        n += 1
                        s[:] = S[e, :SP]
                        for z in range(at, done):
                            if L[z, 0] == 2:
                                op, to = L[z, 1], L[z, 2]
                                v, w = place(L[z, 3], s, H, G, i, j), place(L[z, 4], s, H, G, i, j)
                                if op == PROD:
                                    v = s[to] + LK[z, 0] * v * w * place(L[z, 5], s, H, G, i, j)
                                v = calc(op, v, w, LK[z, 0], LK[z, 1], s[to])
                                if to != 1:
                                    s[to] = v
                            else:
                                for q in range(len(sin_)):
                                    a = sin_[q]
                                    xs[q] = s[a] if a < SP else H[i, a - SP] if a < SP + HP else H[j, a - SP - HP] if a < SP + 2 * HP else G[a - SP - 2 * HP]
                                pnet(xs, sA, sB, crv, ys)
                                for q in range(len(sto)):
                                    if sto[q] != 1:
                                        s[sto[q]] = min(max(s[sto[q]] + ys[q], -LIM), LIM)
                                keep = keep and np.random.random() >= sigm(ys[len(sto)] - misc[14])
                        S[e, :SP] = s
                    if keep:
                        if q1 != e:
                            S[q1] = S[e]; src[q1] = src[e]; tgt[q1] = tgt[e]
                        q1 += 1
                learn += 9.0 * (D + 2 * N) + 2.0 * E + c_s * n + (SP + 2.0) * (E if q1 < E else 0)
                E = q1
                calls_s += n
                at = done - 1
            else:                                            # actions of the HNs
                N1, E0, dead, cut = N, E, np.zeros(N, np.bool_), 0
                n, i0 = 0, np.random.randint(N1)
                built = by_n                                 # the squares of the grid: only worked out (and paid for) once an HN needs them
                table, no, of, at4, lst4 = squares(H, D, N1 if built else 0, sp[4])
                learn += 20.0 * N1 if built else 0.0
                if mover:                                    # where the senders, the receivers and the neighbours of each HN are (mean)
                    mn, go = np.zeros((N1, 3)), np.zeros((D + N1, 2))
                    if not seen and (by_s or by_t):          # looked up once per learning step (again if HNs died since)
                        ms, mt, seen = np.zeros((N1, 3)), np.zeros((D + N1, 3)), True
                        for e in range(E):
                            j, i = src[e], tgt[e]
                            if by_s:
                                ms[i, 0] += H[j, HP]; ms[i, 1] += H[j, HP + 1]; ms[i, 2] += 1
                            if by_t:
                                mt[j, 0] += H[D + i, HP]; mt[j, 1] += H[D + i, HP + 1]; mt[j, 2] += 1
                        learn += 3.0 * E * (int(by_s) + int(by_t))
                    for i in range(N1 if by_n else 0):
                        mn[of[i], 0] += H[D + i, HP]; mn[of[i], 1] += H[D + i, HP + 1]; mn[of[i], 2] += 1
                    learn += 3.0 * N1 if by_n else 0.0
                for i_ in range(N1):                         # from a random HN on; what the allowance cannot pay for does not happen
                    i = (i0 + i_) % N1
                    if learn + c_h * n > allow:
                        break
                    if np.random.random() >= sigm(misc[4] * H[D + i, pc] + misc[5]):
                        continue
                    if g[9] != 0:                            # g-costs: what has a price is only done by an HN that can pay it
                        learn += 2
                        if g[9] > 0 and H[D + i, purse] + g[17] < g[9]:
                            continue
                        H[D + i, purse] = pay(H[D + i, purse], g[9])
                    n += 1
                    for q in range(len(hin)):
                        a = hin[q]
                        xh[q] = H[D + i, a] if a < HP else G[a - HP]
                    pnet(xh, hA, hB, crv, yh)
                    for q in range(len(hto)):
                        if hto[q] != 3 and hto[q] != 4:
                            H[D + i, hto[q]] = min(max(H[D + i, hto[q]] + yh[q], -LIM), LIM)
                    best, c = -1e18, 0
                    for q in range(len(kinds)):
                        v = yh[len(hto) + q] + kinds[q, 0] + (-np.log(-np.log(np.random.random() + 1e-300) + 1e-300) if misc[10] > 0 else 0.0)
                        if v > best:
                            best, c = v, q
                    K = kinds[c]
                    q = int(K[29])                           # writes a place: value + spread x noise, set or added; can be off
                    if K[32] > 0 and q != 3 and q != 4:
                        H[D + i, q] = min(max((H[D + i, q] if K[31] > 0 else 0.0) + K[30] + K[33] * np.random.normal(), -LIM), LIM)
                    learn += 4
                    if K[40] != 0 or K[41] != 0 or K[42] != 0 or K[43] != 0 or (K[44] != 0 and (H[D + i, HP + 2] != 0 or H[D + i, HP + 3] != 0)):
                        px, py = H[D + i, HP], H[D + i, HP + 1]      # the HN moves: the directions are relative to what it is connected to or close to
                        dx, dy = K[43] * np.random.normal() + K[44] * H[D + i, HP + 2], K[43] * np.random.normal() + K[44] * H[D + i, HP + 3]
                        if K[40] != 0 and i < len(ms) and ms[i, 2] > 0:
                            dx += K[40] * (ms[i, 0] / ms[i, 2] - px); dy += K[40] * (ms[i, 1] / ms[i, 2] - py)
                        if K[41] != 0 and D + i < len(mt) and mt[D + i, 2] > 0:
                            dx += K[41] * (mt[D + i, 0] / mt[D + i, 2] - px); dy += K[41] * (mt[D + i, 1] / mt[D + i, 2] - py)
                        if K[42] != 0:
                            z = of[i]
                            dx += K[42] * (mn[z, 0] / mn[z, 2] - px); dy += K[42] * (mn[z, 1] / mn[z, 2] - py)
                        x = 1 + K[45] + K[46] * H[D + i, int(K[47])]         # how far: the HN's own place, which its P-net writes
                        dx, dy = grid(px + x * dx + 0.5, sp[0]) - px, grid(py + x * dy + 0.5, sp[0]) - py
                        x = g[18] * np.sqrt(dx * dx + dy * dy) / sp[0]
                        learn += 50
                        if not (x > 0 and H[D + i, purse] + g[17] < x) and (dx != 0 or dy != 0):
                            if x != 0:
                                H[D + i, purse] = pay(H[D + i, purse], x)
                            go[D + i, 0] += dx
                            go[D + i, 1] += dy
                            H[D + i, HP + 2], H[D + i, HP + 3] = dx, dy
                            moved = True
                    for _ in range(int(K[1])):               # children: silent, without synapses; places copied only if the kind says so
                        if learn + c_h * n > allow or N > MOST_N:
                            break
                        if g[7] != 0 or g[8] != 0:
                            learn += 4
                            if g[7] + g[8] > 0 and H[D + i, purse] + g[17] < g[7] + g[8]:
                                break
                            H[D + i, purse] = pay(H[D + i, purse], g[7] + g[8])
                        if D + N == len(H):
                            H = bigger(H, 2 * len(H))
                        H[D + N, :HP] = birth
                        a = 2 * np.pi * np.random.random()
                        H[D + N, HP], H[D + N, HP + 1] = grid(H[D + i, HP] + 0.5 + sp[3] * np.cos(a), sp[0]), grid(H[D + i, HP + 1] + 0.5 + sp[3] * np.sin(a), sp[0])
                        H[D + N, HP + 2], H[D + N, HP + 3] = 0, 0
                        learn += 20
                        for q in range(HP):
                            if K[2 + q] > 0:
                                H[D + N, q] = H[D + i, q]
                        H[D + N, 3], H[D + N, 4] = 0, 1
                        if g[8] != 0:
                            H[D + N, purse] = pay(H[D + N, purse], -g[8])
                        N += 1
                        learn += 2.0 * HP
                    for _ in range(int(K[19])):              # new synapses into itself
                        if learn + c_h * n > allow or E > MOST_E:
                            break
                        q = np.random.random()
                        if q < K[20]:
                            j = np.random.randint(D)
                        elif q < K[21]:
                            far = reach(K[34], K[35] + K[36] * H[D + i, int(K[37])], sp[0])      # the kind's own distance; the HN may stretch it through a place
                            j = -1
                            if not built:
                                table, no, of, at4, lst4 = squares(H, D, N1, sp[4])
                                built = True
                                learn += 20.0 * N1
                            for _t in range(8):              # a point at a random distance and direction, then an HN of the square there; nobody there: another point
                                a, d = 2 * np.pi * np.random.random(), far * np.random.random() ** (0.5 * K[38])      # shape 1: even over the disc, > 1: mostly close, a few far
                                x, y_ = H[D + i, HP] + d * np.cos(a), H[D + i, HP + 1] + d * np.sin(a)
                                learn += 40.0
                                if 0 <= x < sp[0] and 0 <= y_ < sp[0]:
                                    j = who(table, no, at4, lst4, x, y_, sp[4])
                                    if j == i:
                                        j = -1
                                if j >= 0:
                                    break
                            if j < 0:
                                continue
                            j += D
                        elif q < K[22] or E0 == 0:
                            j = D + np.random.randint(N1)
                        else:                                # a source of its sources, as many hops away as the kind says (found by trying a few synapses)
                            j, x = -1, D + i
                            for hop in range(int(K[39])):
                                f = -1
                                for _t in range(32):
                                    e = np.random.randint(E0)
                                    if D + tgt[e] == x:
                                        f = src[e]
                                        break
                                learn += 32
                                if f < 0:
                                    break
                                x = f
                                j = f if hop == int(K[39]) - 1 else -1
                            if j < 0:
                                continue
                        x, a = g[0] if j < D else g[1], apart(H, j, D + i)
                        learn += 7
                        if g[2] != 0:
                            x += g[2] * (a / sp[0]) ** g[3]
                            learn += 15
                        if x != 0:
                            learn += 3
                            if x > 0 and H[D + i, purse] + g[17] < x:
                                continue
                            H[D + i, purse] = pay(H[D + i, purse], x)
                        if E == len(src):
                            S, src, tgt = bigger(S, 2 * E), bigger1(src, 2 * E), bigger1(tgt, 2 * E)
                        S[E, :SP] = sbirth
                        S[E, 0], S[E, 1] = K[24] + K[25] * np.random.normal(), 1
                        S[E, SP] = a
                        if sp[8] > 0:
                            S[E, int(sp[13])] = np.log1p(a)
                        src[E], tgt[E] = j, i
                        E += 1
                        learn += 10.0 + SP
                    if K[28] > 0:                            # cuts its synapses whose place is under the kind's bound
                        for e in range(E0):
                            if tgt[e] == i and S[e, int(K[26])] < K[27]:
                                if g[13] > 0 and H[D + i, purse] + g[17] < g[13]:
                                    break
                                tgt[e] = -1
                                cut += 1
                                if g[13] != 0:
                                    H[D + i, purse] = pay(H[D + i, purse], g[13])
                                    learn += 3
                        learn += 2.0 * E0
                    if K[18] > 0:
                        dead[i] = True
                if mover and moved:                          # all moves happen together, after the actions
                    if sp[6] != 0 or sp[7] != 0:             # partners are dragged along: each by the mean of the moves of those who pull
                        dr = np.zeros((D + N1, 3, 2))
                        for e in range(E0):
                            j, i = src[e], D + tgt[e]
                            if tgt[e] < 0:
                                continue
                            if go[i, 0] != 0 or go[i, 1] != 0:
                                dr[j, 0, 0] += go[i, 0]; dr[j, 1, 0] += go[i, 1]; dr[j, 2, 0] += 1
                            if go[j, 0] != 0 or go[j, 1] != 0:
                                dr[i, 0, 1] += go[j, 0]; dr[i, 1, 1] += go[j, 1]; dr[i, 2, 1] += 1
                        for i in range(D, D + N1):
                            for q in range(2):
                                if dr[i, 2, q] > 0:
                                    go[i, 0] += sp[6 + q] * dr[i, 0, q] / dr[i, 2, q]
                                    go[i, 1] += sp[6 + q] * dr[i, 1, q] / dr[i, 2, q]
                        learn += 10.0 * E0 + 12.0 * N1
                    for i in range(D, D + N1):
                        if go[i, 0] != 0 or go[i, 1] != 0:
                            H[i, HP], H[i, HP + 1] = grid(H[i, HP] + go[i, 0] + 0.5, sp[0]), grid(H[i, HP + 1] + go[i, 1] + 0.5, sp[0])
                    learn += 6.0 * N1
                calls_h += n
                learn += 6.0 * N1 + c_h * n
                nd = 0
                for i in range(N1):
                    nd += dead[i]
                if nd == N:                                  # the last HN stays
                    dead[0] = False
                    nd -= 1
                if E > E0:                                   # one synapse per pair: a second one fails
                    wir, at_ = np.zeros(N, np.bool_), np.zeros(N + 1, np.int64)
                    for e in range(E0, E):
                        wir[tgt[e]] = True
                    for e in range(E):                       # sorted by receiving HN, in their old order; the first one of a pair stays
                        if tgt[e] >= 0 and wir[tgt[e]]:
                            at_[tgt[e] + 1] += 1
                    for i in range(N):
                        at_[i + 1] += at_[i]
                    lst, last, pos = np.empty(at_[N], np.int64), np.full(D + N, -1), at_.copy()
                    for e in range(E):
                        if tgt[e] >= 0 and wir[tgt[e]]:
                            lst[pos[tgt[e]]] = e
                            pos[tgt[e]] += 1
                    for i in range(N):
                        for q in range(at_[i], at_[i + 1]):
                            e = lst[q]
                            if last[src[e]] == i:
                                tgt[e] = -1
                                cut += 1
                            else:
                                last[src[e]] = i
                    learn += 6.0 * E
                if nd:
                    seen = False
                if nd or cut:
                    to_, q = np.full(D + N, -1), D
                    for j in range(D):
                        to_[j] = j
                    for i in range(N):
                        if i >= N1 or not dead[i]:
                            if q != D + i:
                                H[q] = H[D + i]
                            to_[D + i] = q
                            q += 1
                    N, q = q - D, 0
                    for e in range(E):
                        if tgt[e] >= 0 and to_[D + tgt[e]] >= 0 and to_[src[e]] >= 0:
                            S[q] = S[e]
                            src[q], tgt[q] = to_[src[e]], to_[D + tgt[e]] - D
                            q += 1
                    learn += (SP + 3.0) * E + (HP + 4 if nd else 0) * N
                    E = q
            at += 1
    if moved and not use_len:
        for e in range(E):
            S[e, SP] += sp[5] * (apart(H, src[e], D + tgt[e]) - S[e, SP])
    return H[:D + N].copy(), S[:E].copy(), src[:E].copy(), tgt[:E].copy(), G, np.array([R, learn, skipped, calls_s, calls_h, k + 1.0, np_, stopped]), hist


@njit(cache=True)
def frozen(X, H0, S, src, tgt, G0, C, I, K, near, ticks, reset, birth, power):
    """Answers of the frozen net: every clip starts from the state saved at the end of development, no reward, no noise in the votes."""
    N, D, out = len(H0) - X.shape[2], X.shape[2], np.zeros(len(X), np.int64)
    G = G0.copy()
    G[1:4] = 0
    np.random.seed(1)
    for q in range(len(X)):
        H = H0.copy()
        think(X[q], H, S, G, src, tgt, len(src), N, D, I, K, near, ticks, reset, birth, True)
        out[q] = answer(H, N, D, C, power, 0.0)[0]
    return out


def args(r):
    return (*r["STEP"], *r["LEARN"], r["kinds"], r["misc"], r["gcost"], r["space"], r["reset"], r["birth"], r["sbirth"], *r["Hnet"], *r["Snet"])


def develop(r, X, y, order, C, seed, credit, max_ops=2e11, shuffle_d=False):
    return live(X, y, order, C, *args(r), seed, credit, max_ops, 1.0, shuffle_d, -1, 0, 1.0)


def agent(r, name, steps, seed, credit, max_ops=2e11, shuffle_d=False):
    e, D, A, limit, div = V.ENVS[name]
    return live(np.zeros((1, 1, D), np.float32), np.zeros(1, np.int64), np.zeros(steps, np.int64), A, *args(r), seed, credit, max_ops, 1.0, shuffle_d, e, limit, div)


def test(r, net, X, C):
    H, S, src, tgt, G = net[:5]
    m = r["misc"]
    return frozen(X, H, S, src, tgt, G, C, *r["STEP"], np.array([m[12], r["space"][0]]), int(m[3]), r["reset"], r["birth"], m[11])
