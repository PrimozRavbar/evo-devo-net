"""CONTROL (no learning, no evolution): does the policy's DEVELOPMENT matter, or only the evolved neuron model?
Grows the genome's SHD net exactly as the reported TEST, then scores it and shuffled / undeveloped twins with the
SAME evolved neuron function, N and fan-in per HN, through the same ridge protocol (tasks2/shd.evaluate_ds).
Arms: intact; no_rec (w = 0); rewire (random sources, own weights); shuffle_all (random sources; weights + tags
permuted over all synapses; bias, leak, rate permuted over HNs; input weights permuted, each HN on a random
group); newborn (N undeveloped cells: newborn input vector / leak / rate, bias 0, random sources, weights
U(-1,1) W_WIRE; much weaker input than the grown net, so NOT a fair 'random net'); stats (random newborn cells given
only ~5 population numbers of the grown net, see arm()). shuffle_all and newborn: recurrent scale picked by val on draw 0 from SCALES.
Usage: python scripts/shuffle_control.py [--check] [--n-fit 0] [--draws 3]   (n-fit 0 = full TEST protocol)"""
import argparse
import dataclasses
import os
import sys
import time

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from deploy_genome import load_config, load_theta  # noqa: E402
from evo_devo_net.devnet import game as G  # noqa: E402
from evo_devo_net.devnet import gamegene as GG  # noqa: E402
from evo_devo_net.devnet.policy import TC_R0  # noqa: E402
from evo_devo_net.tasks2 import shd as SH  # noqa: E402

SCALES = (0.25, 0.5, 1.0, 2.0)


def grow(log, **over):
    conf, keys = load_config(log), G.Cfg().dict()
    conf.update(over)
    base = G.Cfg(**{k: type(keys[k])(conf[k]) for k in keys if k in conf})
    th, cfg, spec = GG.GeneSpace(base).resolve(load_theta(log)[0], base)
    c = dataclasses.replace(cfg, task="shd")
    assert c.nm_k and not c.gate_syn and not c.in_gate and c.in_vec, "batched forward covers the ungated nm game only"
    net = G.Net(c, 0)
    net.develop(th, spec, SH.dev_stream(c.T_d, G.SHD_DEV_TEST_SEED))
    net.frozen_flag = True
    return net


def params(net):
    A = np.flatnonzero(net.alive)
    idx = np.full(net.cap + 1, -1)
    idx[A] = np.arange(len(A))
    return dict(S=idx[net.src[A]], w=net.w[A].copy(), tag=net.tct[A] == 1, wu=net.wu[A].copy(),
                a=net.a[A].copy(), b=net.b[A].copy(), rr=net.rr[A].copy())


def query(p, net):
    """Batched twin of Net._frozen_nm (no gates): (B, T, din) -> [final, mean] (B, 2 n k)."""
    P, k, n, act = net.nmp, net.cfg.nm_k, len(p["a"]), G.NM_ACTS[net.cfg.nm_act]
    r, c = np.nonzero(p["S"] >= 0)
    t1 = p["tag"][r, c] if k > 1 else np.zeros(len(r), bool)

    def mat(m):
        return sp.csr_matrix((p["w"][r, c][m], (r[m], p["S"][r, c][m])), shape=(n, n))
    M0, M1 = mat(~t1), mat(t1)
    ac = np.empty((n, k))
    ac[:, 0] = p["a"]
    ac[:, 1:] = np.clip(P["lam"][1:] * p["rr"][:, None], 0, 1)
    ac = ac[:, None]

    def q(U):
        B, T = U.shape[:2]
        X, mean = np.zeros((n, B, k)), np.zeros((n, B, k))
        Wu = sp.csr_matrix(p["wu"])
        for t in range(T):
            msg = X @ P["gv"]
            In = np.zeros((n, B, k))
            In[:, :, 0] = M0 @ msg + Wu @ U[:, t].T + p["b"][:, None]
            In[:, :, k - 1] += M1 @ msg
            Z = In @ P["Ain"] + X @ P["Arec"] + (X @ P["U1"]) * (In @ P["U2"]) + P["cb"]
            X = (1 - ac) * X + ac * act(Z)
            mean += X
        f = lambda Y: Y.transpose(1, 0, 2).reshape(B, n * k)  # noqa: E731
        return np.hstack([f(X), f(mean / T)])
    return q


def rand_sources(p, rng):
    S, n = np.full_like(p["S"], -1), len(p["a"])
    for i in range(n):
        m = p["S"][i] >= 0
        S[i, m] = rng.choice(n, int(m.sum()), replace=False)
    return S


def arm(p, net, name, seed, scale=1.0):
    p = {k: v.copy() for k, v in p.items()}
    rng, n, m = np.random.default_rng(seed + 555), len(p["a"]), p["S"] >= 0
    if name == "no_rec":
        p["w"][:] = 0
    elif name in ("rewire", "shuffle_all", "newborn", "stats"):
        p["S"] = rand_sources(p, rng)
    C, nu, p0 = net.cfg.in_C, net.din // net.cfg.in_C, p["wu"].copy()

    def inputs(vals):
        if net.cfg.in_layout != "group":            # keep the grown net's channel masks, on random HNs
            mk = p["wu"][rng.permutation(n)] != 0
            p["wu"][:] = 0
            p["wu"][mk] = np.asarray(vals(mk.shape))[mk]
            return
        p["wu"][:] = 0
        vals = vals((n, C))
        for i, g in enumerate(rng.permutation(np.arange(n) % nu)):      # every group covered, as evenly as possible
            p["wu"][i, g * C:(g + 1) * C] = vals[i]
    if name == "shuffle_all":
        j = rng.permutation(int(m.sum()))
        p["w"][m], p["tag"][m] = p["w"][m][j], p["tag"][m][j]
        for k in ("a", "b", "rr"):
            p[k] = p[k][rng.permutation(n)]
        nz = p["wu"][p["wu"] != 0]
        inputs(lambda sh: rng.choice(nz, sh))
    if name == "stats":
        # nothing but population statistics of the grown net: mean |w|, mean |w_u|, sign fractions (one sign per input
        # vector), tag fraction, on newborn cells (audit 2026-12-28)
        nz = p["wu"] != 0
        w0, ne = p["w"][m], int(m.sum())
        p["w"][m] = np.where(rng.random(ne) < (w0 > 0).mean(), 1, -1) * rng.uniform(0, 2, ne) * np.abs(w0).mean()
        p["tag"][m] = rng.random(ne) < p["tag"][m].mean()
        mu, pos = np.abs(p["wu"][nz]).mean(), (p["wu"][nz] > 0).mean()
        p["a"], p["b"], p["rr"] = rng.uniform(0.1, 1.0, n), np.zeros(n), np.full(n, TC_R0)
        sg = np.where(rng.random((n, 1)) < pos, 1, -1) if net.cfg.in_layout == "group" else None
        inputs(lambda sh: (sg if sg is not None else np.where(rng.random(sh) < pos, 1, -1)) * rng.uniform(0, 2, sh) * mu)
    if name == "wu_perm":            # each HN keeps its own input weights and cell, assigned to random channels of its own
        for i in range(n):
            nz = np.flatnonzero(p["wu"][i])
            p["wu"][i, nz] = p["wu"][i, rng.permutation(nz)]
    if name == "wu_profile":         # channel profile shared by all HNs kept (own gain); each HN's deviation from it permuted
        mk, W = p["wu"] != 0, p["wu"]
        mean = W.sum(0) / np.maximum(mk.sum(0), 1)
        for i in range(n):
            nz = np.flatnonzero(mk[i])
            g = float(W[i, nz] @ mean[nz] / max(mean[nz] @ mean[nz], 1e-12))
            W[i, nz] = g * mean[nz] + (W[i, nz] - g * mean[nz])[rng.permutation(len(nz))]
    if name == "wu_shift":           # each HN's vector rolled over its own channels: smoothness kept, channel identity lost
        for i in range(n):
            nz = np.flatnonzero(p["wu"][i])
            p["wu"][i, nz] = np.roll(p["wu"][i, nz], rng.integers(len(nz) // 8, max(len(nz) - len(nz) // 8, len(nz) // 8 + 1)))
    if name == "wu_random":          # grown cells and wiring; input weights redrawn: own mean |w_u|, random signs
        nz = p["wu"] != 0
        mu = np.abs(p["wu"]).sum(1, keepdims=True) / np.maximum(nz.sum(1, keepdims=True), 1)
        p["wu"] = nz * rng.uniform(-2, 2, nz.shape) * mu
    if name == "cell_newborn":       # grown wiring and inputs; leak, bias, rate as newborn
        p["a"], p["b"], p["rr"] = rng.uniform(0.1, 1.0, n), np.zeros(n), np.full(n, TC_R0)
    if name == "newborn":
        p["w"][m] = rng.uniform(-1, 1, int(m.sum())) * net.cfg.W_WIRE
        p["tag"][:] = False
        p["a"], p["b"], p["rr"] = rng.uniform(0.1, 1.0, n), np.zeros(n), np.full(n, TC_R0)
        inputs(lambda sh: rng.uniform(-1, 1, sh) * net.cfg.IN0 / np.sqrt((p0 != 0).sum(1).mean()))
    p["w"] = p["w"] * scale
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default="runs/seqcls/SQGG_screen_s0.log")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--n-fit", type=int, default=0)
    ap.add_argument("--draws", type=int, default=3)
    ap.add_argument("--arms", default="newborn,shuffle_all,rewire,stats")
    ap.add_argument("--size", type=int, default=0, help="deploy the genome unchanged on a size x size grid (T_d scaled by area)")
    ap.add_argument("--intact-only", action="store_true", help="score the grown net only (not a control)")
    a = ap.parse_args()
    t0 = time.time()
    over = {}
    if a.size:
        c0 = load_config(a.log)
        f = a.size / c0["H"]
        over = dict(H=a.size, W=a.size, in_cols=int(c0["in_cols"] * f), T_d=int(c0["T_d"] * f * f))
    net = grow(a.log, **over)
    p = params(net)
    nzu = (p["wu"] != 0).sum(1)
    print(f"CONTROL shuffle: {a.log} | N {net.N} E {net.edges()} tagged {int(p['tag'][p['S'] >= 0].sum())} | input "
          f"channels/HN mean {nzu.mean():.2f} min {nzu.min()} max {nzu.max()} | |w| mean "
          f"{np.abs(p['w'][p['S'] >= 0]).mean():.3f} | grown in {time.time() - t0:.0f}s", flush=True)
    if a.check:
        U = SH.seqs(SH.data()[0][:4])
        t1 = time.time()
        F0 = G.shd_query(net, batched=False)[0](U)
        t2 = time.time()
        F1 = query(p, net)(U)
        print(f"check max|batched - original| {np.abs(F0 - F1).max():.2e} (orig {(t2 - t1) / 4 * 1e3:.0f} ms/sample)")
        U = SH.seqs(SH.data()[0][:250])
        t1 = time.time()
        query(p, net)(U)
        print(f"batched {(time.time() - t1) / 250 * 1e3:.1f} ms/sample")
        return

    def ev(q, tag):
        t1 = time.time()
        r = SH.evaluate_ds(SH, query(q, net), SH.SHD_SEED, True, n_fit=a.n_fit or None, chunk=250)
        print(f"  {tag} acc_test {r['acc_test']:.4f} acc_val {r['acc_val']:.4f} | {time.time() - t1:.0f}s", flush=True)
        return r
    if a.intact_only:
        ev(p, f"grown size {a.size or net.cfg.H} N {net.N} learn/fwd_dev "
              f"{(net.cnt['obs'] + net.cnt['pol']) / net.cnt['fwd']:.3f}")
        return
    res = {}
    if a.arms == ap.get_default("arms"):
        res = {"intact": [ev(p, "intact")["acc_test"]], "no_rec": [ev(arm(p, net, "no_rec", 0), "no_rec")["acc_test"]]}
    for name in a.arms.split(","):
        sc = 1.0
        if name in ("newborn", "shuffle_all"):
            sc = max(SCALES, key=lambda s: ev(arm(p, net, name, 0, s), f"{name} draw 0 scale {s}")["acc_val"])
        res[name] = [ev(arm(p, net, name, d, sc), f"{name} draw {d} scale {sc}")["acc_test"] for d in range(1, a.draws + 1)]
    for k, v in res.items():
        print(f"RESULT CONTROL {k} acc_test mean {np.mean(v):.4f} each {' '.join(f'{x:.4f}' for x in v)}", flush=True)


if __name__ == "__main__":
    main()
