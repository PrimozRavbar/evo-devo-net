"""CONTROL pre-check (b) for --mi (MI-DEND): the CLGRP s0 genome, unchanged (warm-start mapping
spec.map_theta: old params keep their index, --mi params = mi_init), with --mi 1 must reproduce the
plain game's scores exactly at the same seeds (ES it-0 data seed and the fixed TEST seeds, both
scale-fit grids). Example: OMP_NUM_THREADS=1 python scripts/mi_zero_check.py --log runs/devnet/CONTROL_mi_zero_check.log"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import train_devnet as T  # noqa: E402
from evo_devo_net.devnet import game as G  # noqa: E402
from evo_devo_net.genome.es import ep_seed  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--genome-log", default="runs/devnet/CLGRP_charlm_screen_s0.log")
p.add_argument("--theta", default="runs/devnet/CLGRP_charlm_screen_s0_theta.npy")
p.add_argument("--log", default="")
a = p.parse_args()
fh = open(a.log, "a") if a.log else None


def log(s):
    print(s, flush=True)
    if fh:
        fh.write(s + "\n")
        fh.flush()


conf = json.loads(open(a.genome_log).readline()[7:])
base = G.Cfg(**{k: conf[k] for k in G.Cfg().dict() if k in conf})
th0 = np.load(a.theta)
log(f"CONTROL mi_zero_check genome {a.theta} scale_fit {conf['scale_fit']} seed {conf['seed']}")
for cfg in T.size_cfgs(base, conf["scale_fit"]):
    res = {}
    for mi in (0, 1):
        c = G.Cfg(**{**cfg.dict(), "mi": mi})
        sp = G.spec_for(c)
        th = sp.map_theta(th0)
        s = ep_seed(conf["seed"], 0, 1000)
        r = G.episode_charlm(th, sp, c, s)
        t = G.episode_charlm(th, sp, c, 0, test=True)
        res[mi] = (r, t)
        log(f"size {c.H} mi {mi} P {sp.P} it0-seed acc_val {r['acc_val']:.4f} N {r['N']} E {r['E']} "
            f"E_in {r['E_in']} | TEST acc_test {t['acc_test']:.4f} acc_val {t['acc_val']:.4f} N {t['N']} "
            f"E {t['E']} | fwd_dev {t['fwd_dev']:.4g} learn {t['learn']:.4g} learn/fwd_dev "
            f"{t['learn'] / t['fwd_dev']:.3f} fwd_step {t['fwd_step']}"
            + (f" | mi E_B {t['mi_E_B']} Ein_B {t['mi_Ein_B']} g_nz {t['mi_g_nz']} wired_B "
               f"{t['mi_wired_B']} flips {t['mi_flips']} gset {t['mi_gset']}" if mi else ""))
    same = all(res[0][k]["acc_val"] == res[1][k]["acc_val"] and res[0][k]["N"] == res[1][k]["N"]
               and res[0][k]["E"] == res[1][k]["E"] for k in (0, 1)) \
        and res[0][1]["acc_test"] == res[1][1]["acc_test"]
    log(f"size {cfg.H} {'IDENTICAL' if same else 'DIFFERENT (failed)'} scores mi 0 vs mi 1")
