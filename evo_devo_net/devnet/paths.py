"""Paths from the input to the motor HNs of a grown net: logging statistics and the LAYERSWAP arm (CONTROL). Never seen by
the policy, never used by a score.
Depth from the input d_in(i): 0 for an HN holding an input synapse, else 1 + min over its sources (inf: no path).
Depth to the output d_out(i): 0 for a motor HN, else 1 + min over the HNs that read it (inf: no path)."""
import numpy as np


def edges(net):
    """(target, slot, source) of every recurrent synapse of an alive HN."""
    i, s = np.nonzero(net.alive[:, None] & (net.src < net.cap))
    return i, s, net.src[i, s]


def _bfs(start, frm, to):
    d = np.where(start, 0.0, np.inf)
    while True:
        new = d.copy()
        np.minimum.at(new, to, d[frm] + 1)
        if np.array_equal(new, d):
            return d
        d = new


def depths(net, motors):
    """(d_in, d_out) per HN slot; motors = ids of the motor HNs."""
    t, _, s = edges(net)
    m = np.zeros(len(net.alive), bool)
    m[motors] = True
    return _bfs(net.alive & (net.wu != 0).any(1), s, t), _bfs(m, t, s)


def path_stats(net, motors):
    """motors, motors reached from the input, mean number of recurrent synapses on the shortest input -> motor path (over
    reached motors), mean number of distinct input channels with any path to a motor (over all motors), and how many
    channels reach at least one motor."""
    d = depths(net, motors)[0][motors]
    t, _, s = edges(net)
    C = (net.wu != 0) & net.alive[:, None]
    while True:
        new = C.copy()
        np.logical_or.at(new, t, C[s])
        if np.array_equal(new, C):
            break
        C = new
    ok = np.isfinite(d)
    return dict(motors=len(motors), reached=int(ok.sum()), io_depth=float(d[ok].mean()) if ok.any() else float("nan"),
                ch_per_motor=float(C[motors].sum(1).mean()) if len(motors) else 0.0, ch_used=int(C[motors].any(0).sum()))


def layerswap(net, motors, draw, tries=30):
    """CONTROL: edit the grown net in place. Recurrent synapses trade sources only if the two sources have the same depth
    from the input AND the two readers the same depth to the output (random pair swaps, tries per synapse; no self or double
    synapse), so every HN keeps its fan-in, fan-out, weights and BOTH depths, hence every motor its depth. Then whole input
    vectors (weights and their channels) are permuted among the input-holding HNs with the same depth to the output.
    Returns counts of what could not move."""
    rng = np.random.default_rng([889, int(draw)])
    di, do = depths(net, motors)
    t, sl, s = edges(net)
    s0, key = s.copy(), {}
    for e in range(len(t)):
        key.setdefault((di[s[e]], do[t[e]]), []).append(e)
    have = set(zip(t.tolist(), s.tolist()))
    for c in sorted(key):
        g = np.array(key[c])
        if len(g) < 2:
            continue
        for a, b in g[rng.integers(len(g), size=(tries * len(g), 2))]:
            ta, tb, sa, sb = int(t[a]), int(t[b]), int(s[a]), int(s[b])
            if sa == sb or ta == tb or ta == sb or tb == sa or (ta, sb) in have or (tb, sa) in have:
                continue
            have -= {(ta, sa), (tb, sb)}
            have |= {(ta, sb), (tb, sa)}
            s[a], s[b] = sb, sa
    net.src[t, sl] = s
    I = np.flatnonzero(net.alive & (net.wu != 0).any(1))
    src = I.copy()
    for d in np.unique(do[I]):
        g = np.flatnonzero(do[I] == d)
        src[g] = I[rng.permutation(g)]
    net.wu[I] = net.wu[src]
    return dict(ls_edges_same=int((s == s0).sum()), ls_vec_same=int((src == I).sum()), ls_vec=len(I))
