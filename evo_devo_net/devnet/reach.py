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
                   rg_len=0.0, rg_dsum=0, rg_dn=0)


def length(z):
    """Long-range length in cells; the box radius is its rounded value."""
    return R0 * 4.0 ** np.tanh(z)


def table(net, lam):
    """Cumulative P(d) ~ 8 d exp(-d / lam) of a long-range try, d = 1 .. grid - 1 (as the fixed table of --offer)."""
    dd = np.arange(1, max(net.cfg.H, net.cfg.W))
    pd = 8 * dd * np.exp(-dd / lam)
    return np.cumsum(pd) / pd.sum()


def draw_cost(net):
    return 2 * net.cfg.hidden + 1 + 16 + 4 + 3 * (max(net.cfg.H, net.cfg.W) - 1) + 12


def drew(net, i, lam, cands, tries):
    """Counts of one draw; returns its flops."""
    k, r = net.cnt, int(np.rint(lam))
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
                off_d=int(k["rg_dsum"]), off_n=int(k["rg_dn"]), net_d=int(d.sum()), net_n=len(d), rg_fl=float(k["rg_fl"]))


def merge(ds):
    return {k: np.sum([d[k] for d in ds], 0).tolist() for k in ds[0]}


def log_str(ds):
    s = merge(ds)
    n = max(sum(s["draws"]), 1)
    row = " ".join(f"{r}:{x / n:.2f}/{c / x:.1f}" for r, (x, c) in enumerate(zip(s["draws"], s["cands"])) if x)
    return (f" | reach mean {s['length'] / n:.2f} cells, by box radius share of draws/candidates found per draw {row} | mean distance "
            f"offered {s['off_d'] / max(s['off_n'], 1):.2f} held at the end {s['net_d'] / max(s['net_n'], 1):.2f}")
