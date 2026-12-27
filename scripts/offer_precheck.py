"""Pre-check for --offer 8 (game OFFER, does not gate): the CLGRP s0 genome at it 0 (warm-start
mapping spec.map_theta: old params keep their index, offer params = offer_init, a declared
non-identical continuation), developed with --offer 8 on the fixed TEST seeds at scale-fit sizes 16
and 32: E/N, E_in, in_active, ridge acc_test, learn/fwd_dev, offer counters.
Example: OMP_NUM_THREADS=1 python scripts/offer_precheck.py --log runs/devnet/OFFER_precheck.log"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import train_devnet as T  # noqa: E402
from evo_devo_net.devnet import game as G  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--genome-log", default="runs/devnet/CLGRP_charlm_screen_s0.log")
p.add_argument("--theta", default="runs/devnet/CLGRP_charlm_screen_s0_theta.npy")
p.add_argument("--size", type=int, default=0, help="0: all scale-fit sizes")
p.add_argument("--log", default="")
a = p.parse_args()
fh = open(a.log, "a") if a.log else None


def log(s):
    print(s, flush=True)
    if fh:
        fh.write(s + "\n")
        fh.flush()


conf = json.loads(open(a.genome_log).readline()[7:])
base = G.Cfg(**{**{k: conf[k] for k in G.Cfg().dict() if k in conf}, "offer": 8})
th0 = np.load(a.theta)
log(f"offer_precheck genome {a.theta} (it-0 parent, mapped) offer 8 scale_fit {conf['scale_fit']}")
for c in T.size_cfgs(base, conf["scale_fit"]):
    if a.size and c.H != a.size:
        continue
    sp = G.spec_for(c)
    th = sp.map_theta(th0)
    t0 = time.time()
    t = G.episode_charlm(th, sp, c, 0, test=True)
    log(f"size {c.H} P {sp.P} (P_base {sp.P_base}) TEST acc_test {t['acc_test']:.4f} acc_val {t['acc_val']:.4f} "
        f"bpc_test {t['bpc_test']:.3f} step0 {t['step0_acc_test']:.4f} | N {t['N']} E {t['E']} E/N "
        f"{t['E'] / t['N']:.2f} E_in {t['E_in']} n_in {t['n_in']} in_active {t['in_active']:.3f} coverage "
        f"{t.get('coverage', 0)} | learn/fwd_dev {t['learn'] / t['fwd_dev']:.3f} (obs {t['obs'] / t['fwd_dev']:.3f} "
        f"pol {t['pol'] / t['fwd_dev']:.3f} offer_fl {t['offer_fl'] / t['fwd_dev']:.3f}) fwd_dev {t['fwd_dev']:.4g} "
        f"fwd_step {t['fwd_step']} | ops {t['ops']} syn_ops {t['syn_ops']} | offer calls {t['offer_calls']} cands "
        f"{t['offer_cands']} (in {t['offer_cand_in']}) tries {t['offer_tries']} acc {t['offer_acc']} (in "
        f"{t['offer_acc_in']}) made {t['offer_made']} made_in {t['offer_made_in']} refused {t['offer_refused']} "
        f"wire_noop {t['offer_wire_noop']} | {time.time() - t0:.0f}s")
