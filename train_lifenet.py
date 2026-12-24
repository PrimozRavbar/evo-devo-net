"""ES (EliteGA, the only learner) on game G2 / B-REV (evo_devo_net/lifenet), or on the RL2 GRU
CONTROL (--model rl2). Fitness = -mean regret over --lives lives (common random numbers: every
candidate of a generation sees the same lives and the same hash noise). Held-out test lives come
from a disjoint RNG stream (split='test').
Example: python train_lifenet.py --model g2 --task rev --iters 20 --pairs 8 --ga-mu 2 --seed 0 \
  --workers 1 --log runs/lifenet/g2_rev_s0.log"""
import argparse
import json
import os
import time
from multiprocessing import Pool

import numpy as np

from evo_devo_net.genome.es import EliteGA, ep_seed, rs_pick
from evo_devo_net.lifenet import env as E
from evo_devo_net.lifenet import game as G
from evo_devo_net.lifenet import rl2
from evo_devo_net.tasks2.bandit import UCB1, Random, Thompson

TEST_SEED, N_TEST = 777, 1000
_C = {}


def _init(a, cfg):
    _C["a"], _C["cfg"] = a, cfg
    _C["spec"] = (rl2.GRUSpec(cfg.k, a.gru_hidden, G.n_cues(cfg)) if a.model == "rl2"
                  else G.Spec(cfg))


def _work(job):
    th, s, L, split = job
    a, cfg, spec = _C["a"], _C["cfg"], _C["spec"]
    if a.model == "rl2":
        return rl2.run_lives(th, spec, cfg.task, L, s, split)
    hand = G.three_factor_control() if a.model == "hand3f" else None
    r = G.run_lives(th, cfg, s, L, spec, split, hand=hand)
    r.pop("state"), r.pop("log")
    return r


def run(pool, jobs):
    return pool.map(_work, jobs) if pool else [_work(j) for j in jobs]


def main():
    p = argparse.ArgumentParser()
    for k, v in G.Cfg().dict().items():
        p.add_argument("--" + k.replace("_", "-"), dest=k, type=type(v), default=v)
    p.add_argument("--model", default="g2", choices=["g2", "rl2", "hand3f"])
    p.add_argument("--gru-hidden", type=int, default=16)
    p.add_argument("--iters", type=int, default=20)
    p.add_argument("--rs-init", type=int, default=16)
    p.add_argument("--pairs", type=int, default=8)
    p.add_argument("--ga-mu", type=int, default=2)
    p.add_argument("--sigma", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--log", default="")
    a = p.parse_args()
    cfg = G.Cfg(**{k: getattr(a, k) for k in G.Cfg().dict()})
    _init(a, cfg)
    spec = _C["spec"]
    if a.log:
        os.makedirs(os.path.dirname(a.log) or ".", exist_ok=True)
    fh = open(a.log, "a") if a.log else None

    def log(s):
        print(s, flush=True)
        if fh:
            fh.write(s + "\n")
            fh.flush()

    log("config " + json.dumps({**vars(a), "P": spec.P, "es": "elite_ga",
                                "control": a.model != "g2" or bool(cfg.mask_syn)}))
    if cfg.task == "ctxrev":
        C = cfg.cues
        agents = [("random", E.PerCue(E.RandomM, C)), ("percue_ucb1", E.PerCue(E.UCB1M, C)),
                  ("percue_sw_thompson30", E.PerCue(lambda: E.SWThompsonM(30), C))]
    else:
        agents = [("random", Random()), ("ucb1", UCB1()), ("thompson", Thompson()),
                  ("sw_thompson30", E.SWThompson(30))]
    base = {nm: E.run_agent(ag, N_TEST, cfg.task, cfg.k, TEST_SEED, C=cfg.cues) for nm, ag in agents}
    log("baselines (test lives, CONTROL/reference) " + " ".join(
        f"{nm} {v.mean():.2f}+-{v.std() / np.sqrt(N_TEST):.2f}" for nm, v in base.items()))
    pool = Pool(a.workers, _init, (a, cfg)) if a.workers > 1 else None
    cum = dict(fwd=0.0, learn=0.0, lives=0)
    cost_keys = ("obs", "head", "syn_feat", "syn_mod", "hist", "struct")

    def account(res, es_fl):
        for r in res:
            cum["fwd"] += r["fwd"] * a.lives
            cum["learn"] += r["learn"] * a.lives
        cum["learn"] += es_fl
        cum["lives"] += len(res) * a.lives

    def test(th):
        r = run(pool, [(th, TEST_SEED, N_TEST, "test")])[0]
        return r

    t0 = time.time()
    if a.model == "hand3f":
        r = test(None)
        log(f"TEST hand3f CONTROL regret {r['regret_mean']:.2f}+-{r['regret'].std() / np.sqrt(N_TEST):.2f} "
            f"N {r['N']:.1f} E {r['E']:.1f} calls {r['calls']:.0f} sleep {r['sleep_mean']:.2f} "
            f"learn/fwd {r['learn'] / r['fwd']:.3f} | {time.time() - t0:.0f}s")
        return
    if a.rs_init:
        ths = [spec.init(a.seed * 1000 + j) for j in range(a.rs_init)]
        sh = [ep_seed(a.seed, 10 ** 6, 1000 + k) for k in range(2)]
        res = run(pool, [(th, s, a.lives, "train") for th in ths for s in sh])
        sc = np.array([r["score"] for r in res]).reshape(a.rs_init, 2)
        b = rs_pick(sc)
        theta = ths[b]
        account(res, 0)
        log(f"rs_init best min {sc[b].min():.2f} mean {sc[b].mean():.2f} (genome {b} of {a.rs_init}) "
            f"median {np.median(sc):.2f} | {time.time() - t0:.0f}s")
    else:
        theta = spec.init(a.seed * 1000)
    es = EliteGA(theta, a.sigma, a.ga_mu, 2 * a.pairs, a.seed)
    for it in range(a.iters):
        t1 = time.time()
        s = ep_seed(a.seed, it, 1000)
        cands = es.ask(it)
        res = run(pool, [(th, s, a.lives, "train") for th in cands])
        sc = np.array([r["score"] for r in res])
        top = res[int(np.argmax(sc[:len(es.parents)]))]
        es.tell(sc)
        account(res, es.flops())
        fwd_ep = np.mean([r["fwd"] for r in res])
        learn_ep = np.mean([r["learn"] for r in res]) + es.flops() / (len(res) * a.lives)
        line = (f"it {it} score top_parent {sc[:len(cands) - 2 * a.pairs].max():.2f} best {sc.max():.2f} "
                f"median {np.median(sc):.2f} | regret top {top['regret_mean']:.2f}")
        if a.model == "g2":
            cs = {k: np.mean([r["cost"][k] for r in res]) / fwd_ep for k in cost_keys}
            line += (f" N {top['N']:.1f} E {top['E']:.1f} calls {top['calls']:.0f} sleep "
                     f"{top['sleep_mean']:.2f} edit_frac {top['ops'][G.EDIT_SYN] / max(top['ops'].sum(), 1):.2f} "
                     f"ops {top['ops'].tolist()}")
            line += " | pop " + " ".join(f"{k} {v:.3f}" for k, v in cs.items())
        line += (f" | learn/fwd ep {learn_ep / fwd_ep:.3f} cum {cum['learn'] / cum['fwd']:.3f} "
                 f"| lives {cum['lives']} | {time.time() - t1:.0f}s")
        log(line)
    th = es.parents[0]
    r = test(th)
    line = (f"TEST top parent ({N_TEST} held-out lives) regret {r['regret_mean']:.2f}+-"
            f"{r['regret'].std() / np.sqrt(N_TEST):.2f} | P {spec.P}")
    if a.model == "g2":
        line += (f" N {r['N']:.1f} N/P {r['N'] / spec.P:.3f} E {r['E']:.1f} calls {r['calls']:.0f} "
                 f"sleep {r['sleep_mean']:.2f} edit_frac {r['ops'][G.EDIT_SYN] / max(r['ops'].sum(), 1):.2f} "
                 f"wsum_max {r['wsum_max']:.2f} | life learn/fwd {r['learn'] / r['fwd']:.3f} ("
                 + " ".join(f"{k} {r['cost'][k] / r['fwd']:.3f}" for k in cost_keys) + ")")
    line += f" | ES cum learn/fwd {cum['learn'] / max(cum['fwd'], 1):.3f} | total {time.time() - t0:.0f}s"
    log(line)
    if a.log:
        np.save(a.log.replace(".log", "_theta.npy"), th)
    if pool:
        pool.close()


if __name__ == "__main__":
    main()
