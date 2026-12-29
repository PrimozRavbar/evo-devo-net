"""CONTROL (no learning): is a closed-loop result due to the structure the policy grew, or only to global statistics?
Grows the genome's net exactly as the reported TEST, freezes it, and scores it against twins on the same fresh episodes
(env seed EVAL_SEED, not the TEST seed). Twins keep positions (so the same HNs are motors), N, the evolved neuron:
  rewire: every synapse gets a random alive source (own weights, types, tags kept)
  shuffle: rewire + (weight, type, tag) permuted over all recurrent synapses, (bias, leak, rate) permuted over HNs,
           whole input vectors permuted over HNs
  stats: random cells given only population numbers of the grown net (mean |w|, mean |w_u|, sign / tag / type
         fractions, fan-in per HN, mean bias, mean rate); leaks as newborn
  seednet: the undeveloped seed net. With the evolved lifelong gene on, every arm also runs as <arm>+life: the policy
  keeps editing during scoring (as the reported TEST does), from that starting net.
Usage: python scripts/closed_twins.py --log runs/closed/ww_gg_screen_s1.log --episodes 50 --draws 5"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from deploy_genome import load_config, load_theta  # noqa: E402
from evo_devo_net.devnet import closed as C  # noqa: E402
from evo_devo_net.devnet import game as G  # noqa: E402
from evo_devo_net.devnet import gamegene as GG  # noqa: E402
from evo_devo_net.tasks2 import closedloop as CLP  # noqa: E402

EVAL_SEED = 51337


def grow(log):
    conf, keys = load_config(log), G.Cfg().dict()
    if isinstance(conf.get("offer"), dict):                 # --offer is logged as its constants
        conf["offer"] = conf["offer"]["M"]
    base = G.Cfg(**{k: type(keys[k])(conf[k]) for k in keys if k in conf})
    th, cfg, spec = GG.GeneSpace(base).resolve(load_theta(log)[0], base)
    net = G.Net(cfg, 0)
    n_out = CLP.TASKS[cfg.task]["n_out"]
    t = C.live(net, CLP.make(cfg.task, C.CLOSED_DEV_TEST_SEED), cfg.T_d, None, n_out, th, spec)[3]
    net.frozen_flag = True
    net.go = (th, spec, t)                              # for the lifelong arms
    return net, n_out


def twin(log, arm, seed):
    net, n_out = grow(log)
    if arm == "grown" or arm == "seednet":
        if arm == "seednet":
            net = G.Net(net.cfg, 0)
            net.frozen_flag = True
        return net, n_out
    rng, A = np.random.default_rng(seed + 777), np.flatnonzero(net.alive)
    m = np.zeros(net.src.shape, bool)
    m[A] = net.src[A] < net.cap
    for i in A:
        f = int(m[i].sum())
        net.src[i, m[i]] = rng.choice(A, f, replace=f > len(A))
    syn = [x for x in (net.w, getattr(net, "gt", None), getattr(net, "tct", None)) if x is not None]
    cell = [net.b, net.a] + ([net.rr] if net.tc else [])
    inp = [net.wu] + ([net.gtu] if net.ig else [])
    ne = int(m.sum())
    if arm == "shuffle":
        j, q, r = rng.permutation(ne), rng.permutation(A), rng.permutation(A)
        for x in syn:
            x[m] = x[m][j]
        for x in cell:
            x[A] = x[q]
        for x in inp:
            x[A] = x[r]
    if arm == "stats":
        if ne:
            w = net.w[m].copy()
            net.w[m] = np.where(rng.random(ne) < (w > 0).mean(), 1, -1) * np.abs(w).mean()
            for x in syn[1:]:
                x[m] = rng.random(ne) < (x[m] == 1).mean()
        net.b[A] = net.b[A].mean()
        net.a[A] = rng.uniform(0.1, 1.0, len(A))
        if net.tc:
            net.rr[A] = net.rr[A].mean()
        nz = net.wu != 0
        k = int(nz.sum())
        wu = net.wu[nz].copy()
        r = rng.permutation(A)                              # input position masks go to random HNs
        net.wu[A] = np.where(nz[r], 1.0, 0.0)
        nz = net.wu != 0
        net.wu[nz] = np.where(rng.random(k) < (wu > 0).mean(), 1, -1) * np.abs(wu).mean()
        if net.ig:
            fr = (net.gtu[A][nz[A]] == 1).mean()
            net.gtu[:] = 0
            net.gtu[nz] = rng.random(k) < fr
    return net, n_out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", required=True)
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--draws", type=int, default=5)
    a = ap.parse_args()
    res = {}
    life = twin(a.log, "seednet", 0)[0].cfg.lifelong
    print(f"CONTROL twins {a.log} evolved lifelong gene {life}", flush=True)
    arms = ["grown", "seednet", "rewire", "shuffle", "stats"]
    for arm in (["grown+life", "rewire+life", "shuffle+life", "stats+life"] if life else []) + arms:
        for d in range(1 if arm.split("+")[0] in ("grown", "seednet") else a.draws):
            net, n_out = twin(a.log, arm.split("+")[0], d)
            th, spec, t = net.go if arm.endswith("+life") else (None, None, 0)
            net.frozen_flag = th is None
            r = C.live(net, CLP.make(net.cfg.task, EVAL_SEED), 0, a.episodes, n_out, th, spec, t)[0]
            res.setdefault(arm, []).append(np.mean(r))
            print(f"CONTROL twins {net.cfg.task} {arm} draw {d} N {net.N} E {net.edges()} ret {np.mean(r):.3f} se "
                  f"{np.std(r) / np.sqrt(len(r)):.3f}", flush=True)
    for k, v in res.items():
        print(f"RESULT CONTROL twins {a.log} {k}: mean {np.mean(v):.3f} each {' '.join(f'{x:.2f}' for x in v)}", flush=True)


if __name__ == "__main__":
    main()
