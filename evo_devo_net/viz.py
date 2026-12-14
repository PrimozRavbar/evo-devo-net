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
    X, Y = env.task.X.cpu(), env.task.Y.cpu()
    lines = ["inputs   target   output"]
    for p in range(env.P):
        bits = " ".join(str(int(v > 0)) for v in X[p])
        ok = "ok" if (out[p] > 0) == (Y[p] > 0) else "WRONG"
        lines.append(f"{bits}     {int(Y[p] > 0)}     {out[p]:+.3f}  {ok}")
    return "\n".join(lines)


def plot_forage(env: HyperNeuronEnv, b: int = 0, ax=None, trials: int | None = None):
    """Foraging trials of environment b with its learned weights: food field, start and path per trial."""
    import numpy as np

    task = env.task
    with torch.no_grad():
        W = getattr(env, "W_learned", env.W * env.E)[b : b + 1]
        bias = getattr(env, "bias_learned", env.bias)[b : b + 1]
        keep = {k: getattr(task, k) for k in ("start", "food", "heading") if hasattr(task, k)}
        for k, v in keep.items():
            setattr(task, k, v[b : b + 1])
        try:
            r = task.simulate(env, W, bias, record=True)
        finally:
            for k, v in keep.items():
                setattr(task, k, v)
    paths, foods = r["path"][0].cpu().numpy(), r["food"][0].cpu().numpy()
    n = len(paths) if trials is None else min(trials, len(paths))
    cols = int(np.ceil(np.sqrt(n))) if ax is None else 1
    if ax is None:
        fig, axes = plt.subplots(int(np.ceil(n / cols)), cols, figsize=(3 * cols, 3 * int(np.ceil(n / cols))))
        axes = np.atleast_1d(axes).ravel()
    else:
        axes = [ax] * n
    g = np.linspace(0, 1, 60)
    gx, gy = np.meshgrid(g, g)
    for k in range(n):
        a = axes[k]
        f = foods[k]
        c = np.exp(-((gx - f[0]) ** 2 + (gy - f[1]) ** 2) / (2 * task.sigma ** 2))
        a.imshow(c, origin="lower", extent=(0, 1, 0, 1), cmap="Greens", alpha=0.6)
        p = paths[k]
        a.plot(p[:, 0], p[:, 1], "-", color="tab:purple", lw=1.5)
        a.scatter(p[0, 0], p[0, 1], c="tab:blue", s=25, zorder=3)
        a.scatter(p[-1, 0], p[-1, 1], c="tab:red", s=25, zorder=3)
        a.scatter(f[0], f[1], marker="*", c="gold", edgecolors="k", s=120, zorder=4)
        a.set_xlim(0, 1); a.set_ylim(0, 1); a.set_xticks([]); a.set_yticks([])
    for a in list(axes)[n:]:
        a.axis("off")
    return axes
