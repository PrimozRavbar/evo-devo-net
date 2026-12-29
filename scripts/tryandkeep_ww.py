"""TRY-AND-KEEP on Waterworld: start policy, episode noise, and sightedness of a running ES (docs/game_try_and_keep.md; no
learning here, no TEST). Motor HNs are the only output; no trained head. Every net is developed from a fresh net seed and
its own development env seed, then frozen and scored on whole env episodes (G.data_seeds, as the ES does).
  select  24 random policies (12 at init scale 1, 12 at scale 3; generator of scripts/tryandkeep_check.py), each developed
          on the same SEL[0] seeds and scored on the same SEL[1] episodes per net. Start policy = best mean return, NOTHING
          else. Logged beside it, never used: motors reached from the input, return with the input zeroed.
          --export PATH writes its theta for train_devnet.py --init-theta. --export-top K writes the K policies with the
          best mean return (same criterion, best first; ties: lower policy number) to <log>_top<K>.npz for --init-parents.
  noise   sd of the return between episodes and between developments, and of the parent - child difference on common seeds
          (children = theta +/- sigma noise), for 2 random policies that are not among the 24, or for --theta PATH.
  sight   --run ES_LOG (made with --save-parents 1): for every saved iteration's top parent, on seeds no selection uses:
          return, return with zeroed input, motors reached. Log only.
Resumable: one "DATA {json}" line per unit.
Usage: OMP_NUM_THREADS=1 python scripts/tryandkeep_ww.py --steps select --log runs/trykeep/ww_select.log
       --export runs/trykeep/ww_start_theta.npy"""
import argparse
import dataclasses
import glob
import json
import os
import re
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tryandkeep_speech as S  # noqa: E402
import tryandkeep_ww_info as W  # noqa: E402
from evo_devo_net.devnet import closed as C  # noqa: E402
from evo_devo_net.devnet import game as G  # noqa: E402
from evo_devo_net.devnet.paths import path_stats  # noqa: E402
from evo_devo_net.devnet.policy import OFFER_ACC_B0  # noqa: E402
from evo_devo_net.genome.es import ep_seed, noise  # noqa: E402
from evo_devo_net.tasks2 import closedloop as CLP  # noqa: E402

CFG = W.CFG
GENE = None                                                # GeneSpace of --game-gene runs (their genome holds the game), or None
N_POL, SIGMA = 24, 0.05
SEL, NOISE, SIGHT = (6, 3), (6, 10), (6, 3)                # (developments, episodes per net)
SEL_STREAM, NOISE_STREAM, SIGHT_STREAM = 990_011, 990_012, 990_013     # first argument of ep_seed; ES runs use --seed


def seeds(stream, n):
    return [ep_seed(stream, 0, k) for k in range(n)]


def theta(p, seed=4848, n1=N_POL // 2):
    """Weights N(0,1)/sqrt(fan_in) x scale (1 for p < n1, else 3), biases 0, accept bias at its declared init."""
    sc, rng = 1.0 if p < n1 else 3.0, np.random.default_rng([seed, p])
    th = np.concatenate([sc * rng.standard_normal(s).ravel() / np.sqrt(s[0]) if len(s) == 2 else np.zeros(s)
                         for s in G.spec_for(CFG).shapes])
    th[-2] = OFFER_ACC_B0
    return th


def grow(th, seed):
    """One development; decisions recorded for the yoked twin."""
    th, c, sp = GENE.resolve(th, CFG) if GENE is not None else (th, CFG, G.spec_for(CFG))
    assert not c.lifelong, "the decoded game keeps the policy running while it is scored: these scorers play frozen nets"
    net = G.Net(c, seed)
    net.rec = [] if c.offer_tk else None
    C.live(net, CLP.make("waterworld", G.data_seeds(seed)[0]), c.T_d, None, 2, th, sp)
    return net


def play(net, seed, n, blind=False):
    """Returns of n whole episodes of the frozen net (any write asserts)."""
    net.frozen_flag = True
    return [float(x) for x in C.live(net, W.Env(G.data_seeds(seed)[1], blind), 0, n, 2)[0]]


def paths(net):
    return path_stats(net, C.motor_groups(net, 2)[0])


def unit(th, sds, n, blind=True):
    """Per development: episode returns, the same with zeroed input, size, cost, paths."""
    out = dict(ret=[], zeroed=[], N=[], E=[], E_in=[], learn_fwd_dev=[], reached=[], motors=[], ch_per_motor=[])
    for s in sds:
        net = grow(th, s)
        q = {**S.cost(net), **paths(net)}
        for k in ("N", "E", "E_in", "learn_fwd_dev", "reached", "motors", "ch_per_motor"):
            out[k].append(q[k])
        out["ret"].append(play(net, s, n))
        if blind:
            out["zeroed"].append(play(net, s, n, True))
    return out


def line(u):
    return (f"ret {np.mean(u['ret']):+.2f} zeroed {np.mean(u['zeroed']):+.2f} | nets whose returns change with zeroed input "
            f"{sum(a != b for a, b in zip(u['ret'], u['zeroed']))}/{len(u['ret'])} | motors reached "
            f"{' '.join(f'{a}/{b}' for a, b in zip(u['reached'], u['motors']))} | N {' '.join(map(str, u['N']))} | learn/fwd_dev "
            f"max {max(u['learn_fwd_dev']):.2f}")


def select(log, export, top=0):
    us = [log.unit(f"sel_p{p}", lambda: unit(theta(p), seeds(SEL_STREAM, SEL[0]), SEL[1])) for p in range(N_POL)]
    m = [float(np.mean(u["ret"])) for u in us]
    for p, u in enumerate(us):
        log.say(f"select policy {p} scale {1 if p < N_POL // 2 else 3}: {line(u)}")
    b = int(np.argmax(m))
    log.say(f"RESULT start policy = {b} (best mean validation return {m[b]:+.2f} of {N_POL}; median {np.median(m):+.2f}); "
            "zeroed input and motors reached were not used")
    if export:
        np.save(export, theta(b))
        log.say(f"exported theta of policy {b} -> {export}")
    if top:
        assert 1 <= top <= N_POL
        o = np.argsort(-np.array(m), kind="stable")[:top]
        f = os.path.splitext(log.path)[0] + f"_top{top}.npz"
        np.savez(f, parents=np.array([theta(int(p)) for p in o]), policies=o, ret=np.array(m)[o])
        for p in o:
            log.say(f"top {top} policy {p}: {line(us[p])}")
        log.say(f"exported the {top} policies with the best mean validation return {' '.join(map(str, o))} -> {f}; zeroed input and "
                "motors reached were not used")


def noise_step(log, path):
    sds, n = seeds(NOISE_STREAM, NOISE[0]), NOISE[1]
    for p, base in [("start", np.load(path))] if path else [(p, theta(p, 4242, 3)) for p in (4, 1)]:
        R = {}
        for name, th in [("parent", base)] + [(f"{'+-'[j]}eps{k}", base + (1 - 2 * j) * SIGMA * noise(4242, 0 if path else p, k, len(base)))
                                              for k in range(2) for j in range(2)]:
            R[name] = np.array([log.unit(f"noise_p{p}_{name}_k{k}", lambda: unit(th, [s], n, False))["ret"][0]
                                for k, s in enumerate(sds)])
        A = np.array(list(R.values()))                      # (theta, development, episode)
        ve = A.var(2, ddof=1).mean()
        vd = max(A.mean(2).var(1, ddof=1).mean() - ve / n, 0)
        D = A[1:] - A[:1]
        de = D.var(2, ddof=1).mean()
        dd = max(D.mean(2).var(1, ddof=1).mean() - de / n, 0)
        log.say(f"noise policy {p}: mean return {' '.join(f'{k} {v.mean():+.1f}' for k, v in R.items())} | sd between episodes "
                f"{ve ** .5:.1f}, between developments {vd ** .5:.1f} | child - parent on common seeds: sd per episode "
                f"{de ** .5:.1f}, per development {dd ** .5:.1f}")
        for K, m in ((2, 2), (2, 5), (3, 5), (4, 4), (4, 8), (6, 5), (8, 4), (8, 8), (12, 4)):
            log.say(f"noise policy {p}: {K} developments x {m} episodes -> se of child - parent {((dd + de / m) / K) ** .5:.1f}")


def sight(log, run, every):
    fs = sorted(glob.glob(run.replace(".log", "_parents") + "/it*.npy"), key=lambda f: int(re.search(r"it(\d+)\.npy", f)[1]))
    assert fs, f"no saved parents of {run} (train_devnet.py --save-parents 1)"
    name = os.path.basename(run)[:-4]
    for f in fs:
        it = int(re.search(r"it(\d+)\.npy", f)[1])
        if it % every == 0 or f == fs[-1]:
            u = log.unit(f"sight_{name}_it{it}", lambda: unit(np.load(f)[0], seeds(SIGHT_STREAM, SIGHT[0]), SIGHT[1]))
            log.say(f"sight {name} it {it} top parent: {line(u)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", required=True, choices=("select", "noise", "sight"))
    ap.add_argument("--log", required=True)
    ap.add_argument("--export", default="")
    ap.add_argument("--export-top", dest="top", type=int, default=0, help="select: also write the best K policies (npz)")
    ap.add_argument("--theta", default="", help="noise: measure around this theta")
    ap.add_argument("--run", default="", help="sight: ES log (read only)")
    ap.add_argument("--every", type=int, default=5)
    a = ap.parse_args()
    if a.run:                                               # sight: the game the run played
        from tryandkeep_score import logged_gene, logged_range
        global CFG, GENE
        GENE, CFG = logged_gene([a.run], dataclasses.replace(CFG, offer_range=logged_range([a.run])))
    log = S.K.Log(a.log)
    cfg = json.dumps({k: v for k, v in CFG.dict().items() if v != getattr(G.Cfg(), k)})
    old = [x for x in open(a.log) if x.startswith("tryandkeep_ww ")]
    assert not old or old[0].split(" cfg ")[1].strip() == cfg, "log of another config"
    log.say(f"tryandkeep_ww {a.steps} SEL {SEL} NOISE {NOISE} SIGHT {SIGHT} cfg {cfg}")
    if a.steps == "select":
        select(log, a.export, a.top)
    elif a.steps == "noise":
        noise_step(log, a.theta)
    else:
        sight(log, a.run, a.every)


if __name__ == "__main__":
    main()
