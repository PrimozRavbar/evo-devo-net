"""CONTROL: stronger ESN on NARMA-10 (bias + leak spread added to the rho/in_scale/leak grid),
tuned on val per seed (as tasks2_baselines.py), reported on the fixed NARMA test.
  OMP_NUM_THREADS=1 python scripts/esn_bias_control.py --N 1000 900 --epn 10 2.5 --seeds 5 \
      --log runs/tasks2/CONTROL_esn_bias.log"""
import argparse
import itertools
import time

import numpy as np

from evo_devo_net.tasks2 import esn as E
from evo_devo_net.tasks2 import reservoir as R

RHO = [0.7, 0.8, 0.9, 1.0, 1.1, 1.3]
INS = [0.03, 0.1, 0.3, 1.0]
LEAK = [1.0, 0.5, 0.3, "U"]
BIAS = [0.0, 0.1, 0.3, 1.0]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--N", type=int, nargs="+", default=[1000, 900])
    p.add_argument("--epn", type=float, nargs="+", default=[10.0, 2.5])
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--log", default="runs/tasks2/CONTROL_esn_bias.log")
    a = p.parse_args()
    fh = open(a.log, "a")

    def log(s):
        print(s, flush=True)
        fh.write(s + "\n")
        fh.flush()

    log(f"CONTROL esn_bias grid rho {RHO} in {INS} leak {LEAK} bias {BIAS} "
        f"({len(RHO) * len(INS) * len(LEAK) * len(BIAS)} per seed), tuned on val")
    for N, epn in itertools.product(a.N, a.epn):
        tests = []
        for s in range(a.seeds):
            t0 = time.time()
            best = None
            for rho, ins, lk, bs in itertools.product(RHO, INS, LEAK, BIAS):
                f, fl = E.make_esn_bias(N, epn, rho, ins, lk, bs, s)
                ev = R.evaluate_narma(f)
                if best is None or ev["nrmse_val"] < best[0]:
                    best = (ev["nrmse_val"], ev["nrmse_test"], rho, ins, lk, bs, fl)
            tests.append(best[1])
            log(f"ESNB N={N} epn={epn} seed={s} NARMA test {best[1]:.4f} (val {best[0]:.4f} rho "
                f"{best[2]} in {best[3]} leak {best[4]} bias {best[5]}) fwd/step {best[6]} | "
                f"{time.time() - t0:.0f}s")
        t = np.array(tests)
        log(f"ESNB N={N} epn={epn} SUMMARY NARMA test mean {t.mean():.4f} sd {t.std():.4f} "
            f"{np.round(t, 4).tolist()}")


if __name__ == "__main__":
    main()
