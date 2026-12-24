"""ES noise diagnostic (info only): a theta + n sigma-perturbations, each evaluated on the same
m episode seeds (each = dev stream seed + data seed + game seed, as in training). Reports
R = mean within-genome sd / sd of genome means.
  PYTHONPATH=. python scripts/es_noise_popauto.py --theta runs/devnet/G1synG_popauto_smoke15_s0_theta.npy \
      --log runs/devnet/es_noise_popauto.log"""
import argparse
import json
from multiprocessing import Pool

import numpy as np

from evo_devo_net.devnet import game as G
from evo_devo_net.genome.es import ep_seed

CFG = None


def _work(j):
    th, s = j
    return G.episode_pop(th, G.spec_for(CFG), CFG, s)["score"]


def main():
    global CFG
    p = argparse.ArgumentParser()
    p.add_argument("--theta", required=True)
    p.add_argument("--n", type=int, default=8)
    p.add_argument("--m", type=int, default=8)
    p.add_argument("--sigma", type=float, default=0.05)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--log", default="")
    a = p.parse_args()
    cfgd = json.loads(open(a.theta.replace("_theta.npy", ".log")).readline().split("config ", 1)[1])
    CFG = G.Cfg(**{k: v for k, v in cfgd.items() if k in G.Cfg().dict()})
    th0 = np.load(a.theta)
    rng = np.random.default_rng(12345)
    ths = [th0] + [th0 + a.sigma * rng.standard_normal(th0.size) for _ in range(a.n)]
    seeds = [ep_seed(777, 0, k) for k in range(a.m)]
    with Pool(a.workers) as pool:
        sc = np.array(pool.map(_work, [(t, s) for t in ths for s in seeds])).reshape(len(ths), a.m)
    within = sc.std(1, ddof=1).mean()
    between = sc.mean(1).std(ddof=1)
    lines = [f"es_noise theta {a.theta} sigma {a.sigma} genomes {len(ths)} (0 = theta) seeds {a.m}"]
    lines += [f"genome {g}: acc_val " + " ".join(f"{v:.4f}" for v in sc[g]) +
              f" | mean {sc[g].mean():.4f} sd {sc[g].std(ddof=1):.4f}" for g in range(len(ths))]
    res = sc - sc.mean(0, keepdims=True) - sc.mean(1, keepdims=True) + sc.mean()
    inter = np.sqrt((res ** 2).sum() / ((sc.shape[0] - 1) * (sc.shape[1] - 1)))
    lines.append(f"genome x seed interaction sd {inter:.4f} (residual after genome + seed means) "
                 f"between-genome sd {between:.4f} ratio {inter / between:.2f} | sd of a genome mean "
                 f"over {a.m} shared seeds {inter / np.sqrt(a.m):.4f}")
    lines.append(f"within-genome sd (mean) {within:.4f} between-genome sd (of means) {between:.4f} "
                 f"R {within / between:.2f} | per-seed mean over genomes "
                 + " ".join(f"{v:.4f}" for v in sc.mean(0)))
    out = "\n".join(lines)
    print(out)
    if a.log:
        open(a.log, "a").write(out + "\n")


if __name__ == "__main__":
    main()
