"""Picture of grown nets on their grid. argv: <out.png> <ck.npz> <task> [<name>:<block>.<index>=<value>,...]...   one panel per setting; a setting is a hand-made change of the genome (say so in the caption)."""
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402

sys.path.insert(0, ".")
from evo_devo_net.rules import engine as E, es as S, genome as G, train as T  # noqa: E402

out, ck, task, panels = *sys.argv[1:4], sys.argv[4:] or ["as evolved:"]
S.need(task)
d = S.DATA[task]
D = d["X"].shape[2]
BLUE, ORANGE, AQUA, INK, MUTED, BG = "#257de0", "#f47230", "#00b894", "#191919", "#666666", "#ffffff"
n = len(panels)
cols = min(n, 2)
fig, ax = plt.subplots((n + cols - 1) // cols, cols, figsize=(5.2 * cols, 5.6 * ((n + cols - 1) // cols) + 0.5), dpi=160, facecolor=BG, squeeze=False)
for a in ax.flat[n:]:
    a.axis("off")
for a, p in zip(ax.flat, panels):
    name, ch = p.split(":", 1)
    th = G.longer(np.load(ck)["th"])
    for c in filter(None, ch.split(",")):
        k, v = c.split("=")
        b, i = k.split(".")
        G.part(th, b)[(slice(None), int(i)) if b in ("MOVE", "REACH") else int(i)] = float(v)
    r, g = G.decode(th), np.random.default_rng([5, 1])
    H, Sy, src, tgt = E.develop(r, d["X"], d["y"], g.integers(0, len(d["y"]), int(r["misc"][1])), d["C"], 5, 32 * T.gru_ops(D, 16, d["C"], d["X"].shape[1]), 2e10, False)[:4]
    P, N = H[:, G.HP:G.HP + 2] + np.random.default_rng(0).uniform(-0.3, 0.3, (len(H), 2)), len(H) - D       # a little jitter: several HNs can share a cell
    q = np.random.default_rng(0).permutation(len(src))[:1500]
    a.add_collection(LineCollection(np.stack([P[src[q]], P[D + tgt[q]]], 1), colors=MUTED, linewidths=0.3, alpha=0.16, zorder=1))
    vote = H[:, 2] >= 0
    vote[:D] = False
    rest = ~vote
    rest[:D] = False
    for m, c, s, k, z in ((rest, BLUE, 9, "o", 2), (vote, ORANGE, 12, "o", 3), (np.arange(len(H)) < D, AQUA, 60, "s", 4)):
        a.scatter(*P[m].T, s=s, c=c, marker=k, linewidths=0.4, edgecolors=BG, zorder=z)
    L = np.hypot(*(H[src, G.HP:G.HP + 2] - H[D + tgt, G.HP:G.HP + 2]).T)
    mid, w = (P.min(0) + P.max(0)) / 2, (P.max(0) - P.min(0)).max() / 2 * 1.06
    a.set_xlim(mid[0] - w, mid[0] + w), a.set_ylim(mid[1] - w, mid[1] + w)
    a.set_aspect("equal"), a.set_xticks([]), a.set_yticks([]), a.set_facecolor(BG)
    [x.set_color("#d9d8d4") for x in a.spines.values()]
    a.set_title(name, loc="left", fontsize=12, color=INK, pad=20, weight="bold")
    a.text(0, 1.015, f"{N:,} HNs, {len(src):,} synapses, mean axon {L.mean():.0f} cells; view {2 * w:.0f} cells wide", transform=a.transAxes, fontsize=8.5, color=MUTED)
h = [plt.Line2D([], [], ls="", marker=k, c=c, ms=m, label=t) for k, c, m, t in (("o", BLUE, 5, "HN"), ("o", ORANGE, 5, "HN that votes on the answer"), ("s", AQUA, 7, "input"))]
fig.legend(handles=h + [plt.Line2D([], [], c=MUTED, lw=1, label="synapses (at most 1,500 drawn)")], loc="lower center", ncol=4, frameon=False, fontsize=9, labelcolor=INK)
fig.tight_layout(rect=(0, 0.045, 1, 1))
fig.savefig(out, facecolor=BG)
