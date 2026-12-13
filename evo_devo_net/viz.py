"""Plotting: training curves, grown network, truth table."""
from __future__ import annotations

import matplotlib.pyplot as plt
import torch

from .env import HyperNeuronEnv


def plot_history(history: list[dict], keys=("G", "score", "acc", "solved", "cost", "conns")):
    fig, axes = plt.subplots(1, len(keys), figsize=(3.2 * len(keys), 2.8))
    it = [h["iter"] for h in history]
    for ax, k in zip(axes, keys):
        ax.plot(it, [h[k] for h in history])
        ax.set_title(k)
        ax.set_xlabel("iteration")
        ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def plot_network(env: HyperNeuronEnv, b: int = 0, ax=None, title: str | None = None):
    """Draw environment b: agent positions, axons (green +, red -, width ~ |w|)."""
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 6))
    pos = env.pos[b].cpu()
    # weights after lifetime learning when it is on (equal to the grown weights otherwise)
    W = (getattr(env, "W_learned", env.W)[b] * env.E[b]).cpu()
    D = env.D[b].cpu()
    w_max = env.cfg.w_max
    for i, j in torch.nonzero(env.E[b].cpu()).tolist():
        w = W[i, j].item()
        color = "tab:green" if w > 0 else "tab:red"
        lw = 0.5 + 2.5 * abs(w) / w_max
        if i == j:
            ax.add_patch(plt.Circle((pos[i, 0] + 0.02, pos[i, 1] + 0.02), 0.025, fill=False, color=color, lw=lw))
            continue
        ax.annotate("", xy=pos[j].tolist(), xytext=pos[i].tolist(),
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, alpha=0.8,
                                    shrinkA=6, shrinkB=6, connectionstyle="arc3,rad=0.12"))
    colors = {0: "tab:blue", 1: "lightgray", 2: "tab:orange"}
    role = env.role.cpu()
    for i in range(env.N):
        ax.scatter(pos[i, 0], pos[i, 1], s=140, c=colors[role[i].item()], edgecolors="k", zorder=3)
        ax.text(pos[i, 0], pos[i, 1] - 0.045, f"{D[i]:+.2f}", fontsize=6, ha="center")
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.08, 1.05)
    ax.set_aspect("equal")
    ax.set_title(title or f"G={env.G[b]:.3f}  acc={env.accuracy[b]:.2f}  conns={int(env.E[b].sum())}")
    ax.set_xticks([])
    ax.set_yticks([])
    return ax


def truth_table(env: HyperNeuronEnv, b: int = 0) -> str:
    out = env.acts[b, env.out_idx].cpu()
    X, Y = env.X.cpu(), env.Y.cpu()
    lines = ["inputs   target   output"]
    for p in range(env.P):
        bits = " ".join(str(int(v > 0)) for v in X[p])
        ok = "ok" if (out[p] > 0) == (Y[p] > 0) else "WRONG"
        lines.append(f"{bits}     {int(Y[p] > 0)}     {out[p]:+.3f}  {ok}")
    return "\n".join(lines)
