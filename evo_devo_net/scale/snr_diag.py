"""SNRDIAG (CONTROL, diagnostic only, no learning): credit signal-to-noise of the per-target dopamine statistics on a frozen
net (train_scale.py --snr-diag R).

The net is built as for training, then R segments run with every agent's op = NOOP (no edits, no decisions applied,
no PPO). Per target j and segment the env records (a) the current sampled statistic sum_{s in samples} dop_s lq_j(s)
(the local_stride samples the synapse statistic uses) and (b) the all-step block sum y_j = sum_s dop_s lq_j(s).
Split-half SNR: per target, the mean over odd and over even segments; rho = correlation across targets (within a hop
class) of the two half means; per-segment SNR^2 s^2 = 2 rho / ((1 - rho) R). Hop class: BFS distance from j to a motor
over existing axons (j -> ... -> motor), sensors excluded.
"""
from __future__ import annotations

import json
import math
import os

import torch

from .mappo import make_env
from .cheetah import OP_NOOP


def hop_to_motor(env):
    """(B*N,) BFS hops from each place to the nearest motor over existing axons (-1: no path)."""
    B, N, S, M = env.B, env.N, env.S, env.M
    _, _, src, dst, _, _, _ = env._slow_structs(need_mw=False)
    hop = torch.full((B * N,), -1, dtype=torch.long)
    mot = torch.zeros(B, N, dtype=torch.bool)
    mot[:, S:S + M] = True
    hop[mot.reshape(-1)] = 0
    frontier = mot.reshape(-1).clone()
    d = 0
    while frontier.any():
        d += 1
        e = frontier[dst] & (hop[src] < 0)
        nxt = torch.zeros(B * N, dtype=torch.bool)
        nxt[src[e]] = True
        hop[nxt] = d
        frontier = nxt
    return hop


def split_half(stat, R):
    """stat (R, n): per-segment statistics of n targets -> (rho, s) with s = sign(s^2) sqrt(|s^2|)."""
    if stat.shape[1] < 3:
        return float("nan"), float("nan")
    a, b = stat[0::2].mean(0), stat[1::2].mean(0)
    a, b = a - a.mean(), b - b.mean()
    rho = float((a * b).sum() / ((a.pow(2).sum() * b.pow(2).sum()).sqrt() + 1e-30))
    s2 = 2 * rho / ((1 - rho) * R) if rho < 1 else float("inf")
    return rho, math.copysign(math.sqrt(abs(s2)), s2)


def run_snr(cfg, R: int):
    os.makedirs(cfg.out_dir, exist_ok=True)
    dev = torch.device("cpu")
    torch.manual_seed(cfg.seed)
    env = make_env(cfg.env, cfg.ppo.n_envs, dev, seed=cfg.seed)
    env.alpha = torch.full((env.B,), cfg.env.alpha, device=dev)
    env.reset()
    B, N = env.B, env.N
    W0 = env.W.clone()
    hop = hop_to_motor(env)
    env.snr_rec = []
    if os.environ.get("REC_STATES"):                                       # RESERVOIR pre-check CONTROL (diagnostic only)
        env.rec = []
    op = torch.full((B, N), OP_NOOP, dtype=torch.long)
    tgt = torch.zeros(B, N, dtype=torch.long)
    val = torch.zeros(B, N)
    for i in range(R):
        env.step(op, tgt, val)
    if getattr(env, "rec", None) is not None:
        _, _, src_, dst_, _, _, _ = env._slow_structs(need_mw=False)
        torch.save({"x": torch.stack([a for a, _, _ in env.rec]), "r": torch.stack([b for _, b, _ in env.rec]),
                    "s": torch.stack([c for _, _, c in env.rec]), "src": src_, "dst": dst_, "N": N, "B": B,
                    "H0": env.S + env.M, "S": env.S}, os.path.join(cfg.out_dir, "states.pt"))
        env.rec = None
    frozen = bool(torch.equal(env.W, W0))
    frozen = frozen and bool(env.alive.all()) if hasattr(env, "alive") else frozen
    two = torch.stack([q for q, _ in env.snr_rec])                         # (R, B*N)
    allst = torch.stack([y for _, y in env.snr_rec])
    alive = env.alive.reshape(-1) if hasattr(env, "alive") else torch.ones(B * N, dtype=torch.bool)
    role_h = torch.zeros(B, N, dtype=torch.bool)
    role_h[:, env.S + env.M:] = True
    cls = {"motor (0)": hop == 0, "hop 1": hop == 1, "hop 2": hop == 2, "hop 3": hop == 3, "hop >=4": hop >= 4,
           "no path": (hop < 0) & role_h.reshape(-1), "all non-sensor": hop != -2}
    sens = torch.zeros(B, N, dtype=torch.bool)
    sens[:, :env.S] = True
    rows = []
    print(f"SNRDIAG CONTROL (frozen net, no learning): N {N} x {B} envs, R {R} segments, weights unchanged: {frozen}", flush=True)
    for name, m in cls.items():
        m = m & alive & ~sens.reshape(-1)
        n = int(m.sum())
        r2, s2 = split_half(two[:, m], R)
        ra, sa = split_half(allst[:, m], R)
        st_ = float("nan")
        if n > 0:                                                          # per-target unbiased SNR^2 (all-step statistic)
            g = allst[:, m]
            s2t = float(((g.mean(0).pow(2) - (g.var(0) + 1e-30) / R) / (g.var(0) + 1e-30)).mean())
            st_ = math.copysign(math.sqrt(abs(s2t)), s2t)
        rows.append({"class": name, "n": n, "rho_two": r2, "s_two": s2, "rho_all": ra, "s_all": sa, "s_t_all": st_})
        print(f"  {name:15s} n {n:6d}  two-sample rho {r2:+.4f} s {s2:+.4f}   all-step rho {ra:+.4f} s {sa:+.4f}  t-based s {st_:+.4f}", flush=True)
    if getattr(cfg.env, "snr_holders", 0) > 0:                            # ENDPLATE pre-check: per-holder s vs non-holder null
        def ts(g):
            v = g.var(0) + 1e-30
            return ((g.mean(0).pow(2) - v / R) / v)
        hi = (torch.arange(B)[:, None] * N + env._hold_idx[None, :]).reshape(-1)
        sh = ts(allst[:, hi]).sign() * ts(allst[:, hi]).abs().sqrt()
        hm = torch.zeros(B * N, dtype=torch.bool); hm[role_h.reshape(-1)] = True; hm[hi] = False
        nl = ts(allst[:, hm]); nl = nl.sign() * nl.abs().sqrt()
        msg = (f"  ENDPLATE holders P={cfg.env.snr_holders} g={cfg.env.snr_holder_g}: n {hi.numel()} median s {float(sh.median()):+.4f} "
               f"mean s2 {float(ts(allst[:, hi]).mean()):+.5f} | null (non-holder hidden) median s {float(nl.median()):+.4f} "
               f"mean s2 {float(ts(allst[:, hm]).mean()):+.5f} sd s {float(nl.std()):.4f}")
        print(msg, flush=True)
        torch.save({"hold": allst[:, hi].clone(), "null": allst[:, hm][:, :2000].clone()}, os.path.join(cfg.out_dir, "holders.pt"))
        rows.append({"class": "endplate holders", "median_s": float(sh.median()), "null_median_s": float(nl.median()), "null_sd": float(nl.std())})
    G = getattr(cfg.env, "snr_groups", 0)
    if G > 0:                                                              # SNRDIAG-G: per-group statistic (members share noise)
        H0 = env.S + env.M
        gid = (torch.arange(N - H0) * G) // (N - H0)
        for nm, st in (("two", two), ("all", allst)):
            h = st.view(R, B, N)[:, :, H0:]
            g = torch.zeros(R, B, G).index_add_(2, gid, h).reshape(R, B * G)
            rg, sg = split_half(g, R)
            mu, var = g.mean(0), g.var(0) + 1e-30                          # per-group unbiased SNR^2: (mu^2 - var/R) / var
            s2t = float(((mu.pow(2) - var / R) / var).mean())
            st_ = math.copysign(math.sqrt(abs(s2t)), s2t)
            rows.append({"class": f"group G={G} {nm}", "n": B * G, "rho": rg, "s": sg, "s_t": st_})
            print(f"  group G={G} ({nm}) n {B * G:6d}  rho {rg:+.4f} s {sg:+.4f}  t-based s {st_:+.4f}", flush=True)
    with open(os.path.join(cfg.out_dir, "snr.json"), "w") as f:
        json.dump({"N": N, "B": B, "R": R, "frozen": frozen, "rows": rows}, f, indent=2)
    return rows


def e1_shuffle_null(ck_path: str, n_seg: int = 40, warm: int = 5):
    """E1 shuffle null (CONTROL): from a saved E1 run, run n_seg frozen segments (no decisions, no fees, no deaths:
    body, ring samples and settlement only) and count |z| / sigma_null > 2 with the real dopamine and with the two
    envs' dopamine swapped (a null of the same marginal statistics). Returns (real, shuffled)."""
    from .ckpt import load_ckpt
    tr, _ = load_ckpt(ck_path)
    e = tr.env
    e.Qs = torch.zeros_like(e.Q)
    for i in range(n_seg):
        if i == warm:
            e.z_big = e.z_n = 0
            e.zs_big = 0
        e.run_segment()
        e.dop_acc = torch.zeros_like(e.dop_acc)
        e.settle()
        e.step_i += 1
    real, shuf = e.z_big / max(e.z_n, 1), e.zs_big / max(e.z_n, 1)
    print(f"E1 shuffle null CONTROL: {ck_path}  live {int(e.alive.sum())}  slots {e.z_n}  z>2 real {real:.4f}  "
          f"shuffled {shuf:.4f}  real - shuffled {real - shuf:+.4f}", flush=True)
    return real, shuf
