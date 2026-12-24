"""CONTROL (not the system): feedback ESN and random-delay ESN on Mackey-Glass tau=17 free-run.

Tuning uses val windows only: random search over (rho, leak, in_scale, bias) on reservoir seed
0, top-K re-scored as mean val VPT over seeds 0..2, best config then run on seeds 0..4 with the
test windows (alpha re-picked on val per seed). Usage:
  OMP_NUM_THREADS=1 python baselines/mg_control.py --N 300 --dmax 1 --n-search 40
"""
import argparse
import json
import time

import numpy as np

from evo_devo_net.tasks2 import esn_fb as EF
from evo_devo_net.tasks2 import freerun as F


def sample(rng):
    return dict(rho=float(np.exp(rng.uniform(np.log(0.5), np.log(1.5)))),
                leak=float(np.exp(rng.uniform(np.log(0.1), np.log(1.0)))),
                in_scale=float(np.exp(rng.uniform(np.log(0.03), np.log(2.0)))),
                bias=0.0 if rng.random() < 0.25 else
                float(np.exp(rng.uniform(np.log(0.01), np.log(1.0)))))


METRIC = ["run"]


def run(cfg, N, dmax, seed, fanin, do_test):
    mk, fl = EF.make_esn_fb(N, cfg["rho"], cfg["leak"], cfg["in_scale"], cfg["bias"],
                            fanin=fanin, dmax=dmax, seed=seed)
    r = F.evaluate_freerun(mk, do_test=do_test, metric=METRIC[0])
    if METRIC[0] == "inst":                       # tune and select on the instantaneous VPT
        r["vpt_val"] = r["vpt_inst_val"]
    r["fwd_flops_step"] = fl
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--N", type=int, default=300)
    ap.add_argument("--dmax", type=int, default=1)
    ap.add_argument("--fanin", type=int, default=10)
    ap.add_argument("--n-search", type=int, default=40)
    ap.add_argument("--top", type=int, default=4)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--search-seed", type=int, default=0)
    ap.add_argument("--metric", default="run", choices=["run", "inst"])
    a = ap.parse_args()
    METRIC[0] = a.metric
    tag = f"CONTROL esn_fb N={a.N} dmax={a.dmax} fanin={a.fanin}" + \
        (" metric=inst" if a.metric == "inst" else "")
    rng = np.random.default_rng(1000 + a.search_seed)
    res = []
    for i in range(a.n_search):
        cfg = sample(rng)
        r = run(cfg, a.N, a.dmax, 0, a.fanin, False)
        res.append((r["vpt_val"], cfg))
        print(f"{tag} search {i} {json.dumps(cfg)} vpt_val {r['vpt_val']:.1f} "
              f"alpha {r['alpha']:.0e} t {r['t_total']:.1f}s", flush=True)
    res.sort(key=lambda z: -z[0])
    best, bcfg = -1, None
    for v0, cfg in res[:a.top]:
        vs = [v0] + [run(cfg, a.N, a.dmax, s, a.fanin, False)["vpt_val"] for s in (1, 2)]
        print(f"{tag} rescore {json.dumps(cfg)} vpt_val seeds0-2 "
              f"{' '.join(f'{v:.1f}' for v in vs)} mean {np.mean(vs):.1f}", flush=True)
        if np.mean(vs) > best:
            best, bcfg = np.mean(vs), cfg
    print(f"{tag} chosen {json.dumps(bcfg)} vpt_val_mean3 {best:.1f}", flush=True)
    tv, ti = [], []
    for s in range(a.seeds):
        r = run(bcfg, a.N, a.dmax, s, a.fanin, True)
        tv.append(r["vpt_test"])
        ti.append(r["vpt_inst_test"])
        print(f"{tag} seed {s} vpt_test {r['vpt_test']:.1f} sd_windows {r['vpt_test_sd']:.1f} "
              f"vpt_inst_test {r['vpt_inst_test']:.1f} vpt_val {r['vpt_val']:.1f} "
              f"alpha {r['alpha']:.0e} nrmse1_test {r['nrmse1_test']:.2e} "
              f"ridge_flops {r['ridge_flops']:.3e} fwd_flops_step {r['fwd_flops_step']} "
              f"t_train {r['t_train']:.2f}s t_ridge {r['t_ridge']:.2f}s t_val {r['t_val']:.2f}s "
              f"t_test {r['t_test']:.2f}s t_total {r['t_total']:.2f}s", flush=True)
    print(f"{tag} RESULT vpt_test mean {np.mean(tv):.1f} sd {np.std(tv):.1f} vpt_inst_test mean "
          f"{np.mean(ti):.1f} sd {np.std(ti):.1f} over {a.seeds} seeds (each = mean of {F.N_TEST} test windows, HORIZON {F.HORIZON})", flush=True)


if __name__ == "__main__":
    main()
