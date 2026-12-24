"""ES (elite_ga, as train_devnet.py) on the shared policy of game FW-CAP (evo_devo_net/fwcap).
Example: python train_fwcap.py --L 4 --iters 15 --seed 0 --workers 2 --log runs/fwcap/smoke_s0.log"""
import argparse
import json
import os
import time
from multiprocessing import Pool

import numpy as np

from evo_devo_net.fwcap import game as F
from evo_devo_net.genome.es import EliteGA, ep_seed, rs_pick

_C = {}


def _init(cfg):
    _C["cfg"], _C["spec"] = cfg, F.Spec()


def _work(job):
    th, s, test, plastic = job
    return F.episode(th, _C["spec"], _C["cfg"], s, test=test, plastic=plastic)


def run(pool, jobs):
    return pool.map(_work, jobs) if pool else [_work(j) for j in jobs]


def main():
    p = argparse.ArgumentParser()
    for k, v in F.Cfg().dict().items():
        p.add_argument("--" + k.replace("_", "-"), dest=k, type=type(v), default=v)
    p.add_argument("--iters", type=int, default=15)
    p.add_argument("--rs-init", type=int, default=32)
    p.add_argument("--pairs", type=int, default=16)
    p.add_argument("--ga-mu", type=int, default=4)
    p.add_argument("--sigma", type=float, default=0.1)
    p.add_argument("--eval-seeds", type=int, default=2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--log", default="")
    a = p.parse_args()
    cfg = F.Cfg(**{k: getattr(a, k) for k in F.Cfg().dict()})
    spec = F.Spec()
    if a.log:
        os.makedirs(os.path.dirname(a.log) or ".", exist_ok=True)
    fh = open(a.log, "a") if a.log else None

    def log(s):
        print(s, flush=True)
        if fh:
            fh.write(s + "\n")
            fh.flush()

    log("config " + json.dumps({**vars(a), "P": spec.P, "game": "FW-CAP", "es": "elite_ga"}))
    pool = Pool(a.workers, _init, (cfg,)) if a.workers > 1 else None
    if pool is None:
        _init(cfg)
    cum = dict(fwd=0.0, learn=0.0, eps=0)

    def account(res, es_fl):
        cum["fwd"] += sum(r["fwd"] for r in res)
        cum["learn"] += sum(r["learn"] for r in res) + es_fl
        cum["eps"] += len(res)

    t0 = time.time()
    ths = [spec.init(a.seed * 1000 + j) for j in range(a.rs_init)]
    sh = [ep_seed(a.seed, 10 ** 6, 1000 + k) for k in range(2)]
    res = run(pool, [(th, s, False, True) for th in ths for s in sh])
    sc = np.array([r["score"] for r in res]).reshape(a.rs_init, 2)
    b = rs_pick(sc)
    account(res, 0)
    log(f"rs_init best min {sc[b].min():.4f} mean {sc[b].mean():.4f} (genome {b}) all-best "
        f"{sc.max():.4f} median {np.median(sc):.4f} | {time.time() - t0:.0f}s")
    es = EliteGA(ths[b], a.sigma, a.ga_mu, 2 * a.pairs, a.seed)
    K = a.eval_seeds
    for it in range(a.iters):
        t1 = time.time()
        sh = [ep_seed(a.seed, it, 1000 + k) for k in range(K)]
        cands = es.ask(it)
        res = run(pool, [(th, s, False, True) for th in cands for s in sh])
        sc = np.array([r["score"] for r in res]).reshape(len(cands), K).mean(1)
        top = res[:K]
        es.tell(sc)
        account(res, es.flops())
        lf = (sum(r["learn"] for r in res) + es.flops()) / sum(r["fwd"] for r in res)
        log(f"it {it} top_parent reward {sc[0]:+.4f} best {sc.max():+.4f} median {np.median(sc):+.4f} "
            f"| top acc {np.mean([r['acc'] for r in top]):.3f} first/last half "
            f"{np.mean([r['rew_first'] for r in top]):+.3f}/{np.mean([r['rew_last'] for r in top]):+.3f} "
            f"fire {np.mean([r['fire'] for r in top]):.4f} writes {top[0]['writes']} fail "
            f"{top[0]['fail']} | learn/fwd ep {lf:.3f} cum {cum['learn'] / cum['fwd']:.3f} | eps "
            f"{cum['eps']} | {time.time() - t1:.0f}s")
    th = es.parents[0]
    r, r0 = run(pool, [(th, 0, True, True), (th, 0, True, False)])
    log(f"TEST top parent (fixed net + stream seed {F.TEST_SEED}, {cfg.n_eps} eps, L {cfg.L}): "
        f"reward_test {r['score']:+.4f} acc_test {r['acc']:.4f} first/last half {r['rew_first']:+.4f}"
        f"/{r['rew_last']:+.4f} | frozen (plasticity off) reward_test {r0['score']:+.4f} acc_test "
        f"{r0['acc']:.4f} | N {r['N']} E {r['E']} P {spec.P} N/P {r['N'] / spec.P:.1f} | learn/fwd "
        f"{r['learn'] / r['fwd']:.3f} (gate {r['gate'] / r['fwd']:.3f} syn {r['syn'] / r['fwd']:.3f} "
        f"trace {r['trace'] / r['fwd']:.3f}) fire {r['fire']:.4f} writes {r['writes']} fail "
        f"{r['fail']} cum learn/fwd incl ES {cum['learn'] / cum['fwd']:.3f} | total "
        f"{time.time() - t0:.0f}s")
    if a.log:
        np.save(a.log.replace(".log", "_theta.npy"), th)
    if pool:
        pool.close()


if __name__ == "__main__":
    main()
