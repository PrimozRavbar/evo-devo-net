"""Game CHOOSE RANGE (docs/game_choose_range.md): --offer-range 1 on top of --offer 8 --offer-tk P, with or without --look 1.
Off by default. The HN head has one more output z, read whenever the HN draws candidates: s = 4^tanh(z); local box radius =
round(4 s), long-range length = 4 s, so 1 to 16 cells at every grid size (cells outside the grid are never drawn: the box is
cut at the border, a long-range try that lands outside fails, as before). z = 0 is the fixed draw of the default radius R = 4
(--game-gene can evolve R, which then only moves DIVIDE and the density observation). Everything else of the
draw (4 / 2 / 2 split, 4 tries per candidate, input channels, random numbers), DIVIDE and all observations are unchanged.
Declared start: the weights and the bias of the new output are 0.
COST (all in cnt["pol"], split in cnt["rg_fl"]), per draw: output 2 hidden + 1; tanh and power 16; scaling and rounding 4;
distance table for this length 3 per distance (power, times 8 d, running sum) + 12 (its base exp(-1 / length), total). Every
try, failed ones too, is charged by the draw itself (cnt["offer_fl"]).
--offer-range 2, CANDIDATES EVOLVE (docs/game_candidates_evolve.md): the HN head also sets the shares of five candidate kinds, and the reach
goes from 1 cell to the whole grid. Each attempt draws its kind from those shares: near (uniform in the box), far (as long range),
global (any living HN), friend (a partner of a partner), input (own mask). Start: all new numbers 0, so equal shares. CONTROL yoked: not built for it.
CONTROL: trykeep.yoked replays each call's reach; with shuffle=True the recorded reaches are permuted among the HNs."""
import numpy as np

R0 = 4.0                              # today's box radius and long-range length
R_MAX = 16


def init(net):
    c = net.cfg
    assert net.tk, "--offer-range needs --offer-tk"
    net.rg_now = {}                                         # reach of the HNs that draw at the current call (for the recording)
    k = R_MAX + 1                                           # by box radius 0..16
    net.cnt.update(rg_fl=0.0, rg_draws=np.zeros(k, np.int64), rg_cands=np.zeros(k, np.int64), rg_tries=np.zeros(k, np.int64),
                   rg_len=0.0, rg_dsum=0, rg_dn=0, rg_kind=np.zeros(5, np.int64), rg_share=np.zeros(5))


def length(z, net=None):
    """Long-range length in cells; the box radius is its rounded value. --offer-range 2: 1 cell to the whole grid."""
    if net is not None and net.cfg.offer_range == 2:
        return np.maximum(R0 * (max(net.cfg.H, net.cfg.W) / R0) ** np.tanh(z), 1.0)
    return R0 * 4.0 ** np.tanh(z)


def table(net, lam):
    """Cumulative P(d) ~ 8 d exp(-d / lam) of a long-range try, d = 1 .. grid - 1 (as the fixed table of --offer)."""
    dd = np.arange(1, max(net.cfg.H, net.cfg.W))
    pd = 8 * dd * np.exp(-dd / lam)
    return np.cumsum(pd) / pd.sum()


def draw_cost(net):
    return 2 * net.cfg.hidden + 1 + 16 + 4 + 3 * (max(net.cfg.H, net.cfg.W) - 1) + 12


KINDS = ("near", "far", "global", "friend", "input")


def kinds_draw(net, i, t, lam, p):
    """--offer-range 2: up to --offer candidates, each with at most --offer-tries attempts; ([(kind, j, d)], tries, flops) as _offer_cands."""
    c, H, W, Mc = net.cfg, net.cfg.H, net.cfg.W, net.cfg.offer
    y, xx = int(net.pos[i, 0]), int(net.pos[i, 1])
    msk, A = net._in_mask(i), net.rg_alive(t)
    p = np.where(np.arange(5) == 4, p * (len(msk) > 0), p)
    cp = np.cumsum(p) / p.sum()
    R, tab = min(int(np.rint(lam)), max(H, W)), table(net, lam)
    y0, y1, x0, x1 = max(0, y - R), min(H, y + R + 1), max(0, xx - R), min(W, xx + R + 1)
    bw, nb = x1 - x0, (y1 - y0) * (x1 - x0)
    u = net._u(t, 50_000_000 + i, 3 * Mc * c.offer_tries).reshape(-1, 3).tolist()
    own = net.src[i][net.src[i] < net.cap].tolist()
    have, hv, out, tries, a = set(own) | {i}, set(), [], 0, 0
    fl = 2 * 5 * (net.cfg.hidden + 1) + 3 * 5                # 5 kind outputs, softmax, running sum
    pick = lambda v, n: min(int(v * n), n - 1)  # noqa: E731
    for _ in range(Mc):
        for _ in range(c.offer_tries):
            u0, u1, u2 = u[a]
            a += 1
            tries += 1
            fl += 3 * 12 + 3 + 4 + 1 + c.FI + Mc               # 3 uniforms, kind, cell, empty test, duplicate tests
            kd = min(int(np.searchsorted(cp, u0, side="right")), 4)
            if kd == 4:
                ch = int(msk[pick(u1, len(msk))])
                if net.wu[i, ch] != 0.0 or ch in hv:
                    continue
                hv.add(ch)
                out.append((1, ch, 0))
                break
            if kd == 0:
                q = pick(u1, nb)
                j = int(net.occ[y0 + q // bw, x0 + q % bw])
            elif kd == 1:
                fl += net.olog + 12
                yy, xc, _ = net._ring(y, xx, u1, u2, tab)
                j = int(net.occ[yy, xc]) if 0 <= yy < H and 0 <= xc < W else -1
            elif kd == 2:
                j = int(A[pick(u1, len(A))])
            else:
                j = -1
                if own:
                    s2 = net.src[own[pick(u1, len(own))]]
                    s2 = s2[s2 < net.cap]
                    j = int(s2[pick(u2, len(s2))]) if len(s2) else -1
                    fl += c.FI
            if j < 0 or j in have or not net.alive[j]:
                continue
            have.add(j)
            net.cnt["rg_kind"][kd] += 1
            out.append((0, j, int(max(abs(net.pos[j, 0] - y), abs(net.pos[j, 1] - xx)))))
            break
    net.cnt["rg_kind"][4] += len(hv)
    net.cnt["rg_share"] += p / p.sum()
    return out, tries, fl


def drew(net, i, lam, cands, tries):
    """Counts of one draw; returns its flops."""
    k, r = net.cnt, min(int(np.rint(lam)), R_MAX)           # last bin: 16 or more
    net.rg_now[int(i)] = float(lam)
    k["rg_draws"][r] += 1
    k["rg_cands"][r] += len(cands)
    k["rg_tries"][r] += tries
    k["rg_len"] += float(lam)
    d = [d for kind, _, d in cands if kind == 0]
    k["rg_dsum"] += int(sum(d))
    k["rg_dn"] += len(d)
    k["rg_fl"] += draw_cost(net)
    return draw_cost(net)


def shuffled(rec, K, rng):
    """CONTROL: the recorded reaches permuted among the HNs that drew within the same K steps (each HN draws at most once
    there). Same calls, same reaches, same timing; only who has which reach changes. Returns one reach (or None) per event."""
    out, blocks = [e["reach"] for e in rec], {}
    for q, e in enumerate(rec):
        if e["reach"] is not None:
            blocks.setdefault(e["t"] // K, []).append(q)
    for v in blocks.values():
        for a, b in zip(v, rng.permutation(v)):
            out[a] = rec[b]["reach"]
    return out


def spread(rec, K):
    """Log only: (mean sd of the reach, in cells, between the HNs that drew within the same K steps; number of such rounds with
    2 or more HNs). Sd near 0: all HNs look equally far, so shuffling the reaches among them changes nothing."""
    b = {}
    for e in rec:
        if e.get("reach") is not None:
            b.setdefault(e["t"] // K, []).append(e["reach"])
    v = [float(np.std(x)) for x in b.values() if len(x) > 1]
    return dict(reach_sd=float(np.mean(v)) if v else 0.0, reach_rounds=len(v))


def stats(net):
    """Log only: draws, candidates found and tries by box radius; summed length; distance of the offered HN candidates and
    of the sources in the final net."""
    k = net.cnt
    i, s = np.nonzero(net.alive[:, None] & (net.src < net.cap))
    d = np.abs(net.pos[i] - net.pos[net.src[i, s]]).max(1) if len(i) else np.zeros(0, int)
    return dict(draws=k["rg_draws"].tolist(), cands=k["rg_cands"].tolist(), tries=k["rg_tries"].tolist(), length=float(k["rg_len"]),
                off_d=int(k["rg_dsum"]), off_n=int(k["rg_dn"]), net_d=int(d.sum()), net_n=len(d), rg_fl=float(k["rg_fl"]),
                kind=k["rg_kind"].tolist(), share=k["rg_share"].tolist())


def merge(ds):
    return {k: np.sum([d[k] for d in ds], 0).tolist() for k in ds[0]}


def log_str(ds):
    s = merge(ds)
    n = max(sum(s["draws"]), 1)
    row = " ".join(f"{r}:{x / n:.2f}/{c / x:.1f}" for r, (x, c) in enumerate(zip(s["draws"], s["cands"])) if x)
    ks = " kinds share/found " + " ".join(f"{z}:{a / n:.2f}/{b}" for z, a, b in zip(KINDS, s["share"], s["kind"])) if sum(s["share"]) else ""
    return (f"{ks and ' |' + ks} | reach mean {s['length'] / n:.2f} cells, by box radius share of draws/candidates found per draw {row} | mean distance "
            f"offered {s['off_d'] / max(s['off_n'], 1):.2f} held at the end {s['net_d'] / max(s['net_n'], 1):.2f}")
