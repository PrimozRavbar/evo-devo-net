"""Re-score saved devnet thetas on the TEST protocol over several development seeds.
Only the development input stream changes (dev seed); episode seed (game randomness) = 0 as in
the logged TEST, NARMA readout/test data = R.NARMA_SEED. Config read from the run's log.
  OMP_NUM_THREADS=1 python scripts/rescore_devnet.py --runs runs/devnet/G1_screen_s0.log \
      runs/devnet/G1_screen_s1.log --dev-seeds 2024-2033 --log runs/devnet/G1_screen_rescore.log"""
import argparse
import json

import numpy as np

from evo_devo_net.devnet import game as G
from evo_devo_net.tasks2 import reservoir as R


def score(theta, cfg, dseed, ep_seed=0):
    spec = G.spec_for(cfg)
    net = G.Net(cfg, ep_seed)
    u_dev, _ = R.narma10(cfg.T_d, seed=dseed)
    net.develop(theta, spec, u_dev)
    net.frozen_flag = True
    f, fwd_step = net.frozen()
    ev = R.evaluate_narma(f, seed=R.NARMA_SEED)
    learn = net.cnt["obs"] + net.cnt["pol"]
    return dict(nrmse_test=ev["nrmse_test"], nrmse_val=ev["nrmse_val"], N=net.N, E=net.edges(),
                learn_fwd_dev=learn / net.cnt["fwd"], P=spec.P)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--dev-seeds", default="2024-2033")
    p.add_argument("--log", default="")
    a = p.parse_args()
    lo, hi = map(int, a.dev_seeds.split("-"))
    fh = open(a.log, "a") if a.log else None

    def log(s):
        print(s, flush=True)
        if fh:
            fh.write(s + "\n")
            fh.flush()

    for run in a.runs:
        conf = json.loads(open(run).readline()[len("config "):])
        cfg = G.Cfg(**{k: conf[k] for k in G.Cfg().dict() if k in conf})
        th = np.load(run.replace(".log", "_theta.npy"))
        rs = []
        for ds in range(lo, hi + 1):
            r = score(th, cfg, ds)
            rs.append(r)
            log(f"RESCORE {run} dev_seed {ds} nrmse_test {r['nrmse_test']:.4f} nrmse_val "
                f"{r['nrmse_val']:.4f} N {r['N']} E {r['E']} learn/fwd_dev {r['learn_fwd_dev']:.3f}")
        t = np.array([r["nrmse_test"] for r in rs])
        log(f"RESCORE SUMMARY {run} dev seeds {lo}-{hi}: nrmse_test mean {t.mean():.4f} sd "
            f"{t.std():.4f} min {t.min():.4f} max {t.max():.4f} | N mean "
            f"{np.mean([r['N'] for r in rs]):.0f} | learn/fwd_dev mean "
            f"{np.mean([r['learn_fwd_dev'] for r in rs]):.3f} | P {rs[0]['P']}")


if __name__ == "__main__":
    main()
