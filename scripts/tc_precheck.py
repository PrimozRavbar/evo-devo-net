"""--twocomp (TWO-COMP) pre-checks on the CLGRP s0 charlm genome (warm-start mapping spec.map_theta:
old params keep their index, appended params = tc_init, so no c-tag can be drawn at it 0).

--part zero (CONTROL zero check): with --twocomp 1 the genome must reproduce the plain game's scores
  exactly (ES it-0 data seed and the fixed TEST seeds, scale-fit sizes 16 and 32), with zero c-tags
  wired / flipped (asserted).
--part twin (CONTROL, does not gate; framework broken on purpose): the TEST-developed net of the
  genome (--twocomp 1, identical to plain) gets c-tags forced on a random 50% of its recurrent DRIVE
  synapses and r ~ log-uniform [0.005, 0.5] per HN (rng 4000 + size), set from outside the policy;
  ridge acc_test of that twin vs the plain net. Example:
OMP_NUM_THREADS=1 python scripts/tc_precheck.py --part zero --log runs/devnet/CONTROL_tc_zero_check.log"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import train_devnet as T  # noqa: E402
from evo_devo_net.devnet import game as G  # noqa: E402
from evo_devo_net.genome.es import ep_seed  # noqa: E402
from evo_devo_net.tasks2 import charlm as CL  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--part", choices=["zero", "twin"], required=True)
p.add_argument("--sizes", default="16,32")
p.add_argument("--genome-log", default="runs/devnet/CLGRP_charlm_screen_s0.log")
p.add_argument("--theta", default="runs/devnet/CLGRP_charlm_screen_s0_theta.npy")
p.add_argument("--frac", type=float, default=0.5)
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
sizes = [int(s) for s in a.sizes.split(",")]
cfgs = [c for c in T.size_cfgs(base, conf["scale_fit"]) if c.H in sizes]
t0 = time.time()
TCK = ("tc_E_c", "tc_wired_c", "tc_flips", "tc_rset", "tc_r_mean")

if a.part == "zero":
    log(f"CONTROL tc_zero_check genome {a.theta} scale_fit {conf['scale_fit']} seed {conf['seed']}")
    for cfg in cfgs:
        res = {}
        for tc in (0, 1):
            c = G.Cfg(**{**cfg.dict(), "twocomp": tc})
            sp = G.spec_for(c)
            th = sp.map_theta(th0)
            r = G.episode_charlm(th, sp, c, ep_seed(conf["seed"], 0, 1000))
            t = G.episode_charlm(th, sp, c, 0, test=True)
            res[tc] = (r, t)
            log(f"size {c.H} twocomp {tc} P {sp.P} it0-seed acc_val {r['acc_val']:.4f} N {r['N']} E {r['E']} "
                f"E_in {r['E_in']} | TEST acc_test {t['acc_test']:.4f} acc_val {t['acc_val']:.4f} N {t['N']} "
                f"E {t['E']} | fwd_dev {t['fwd_dev']:.4g} learn {t['learn']:.4g} learn/fwd_dev "
                f"{t['learn'] / t['fwd_dev']:.3f} fwd_step {t['fwd_step']}"
                + (" | it0-seed " + " ".join(f"{k} {r[k]:.4g}" for k in TCK) + " | TEST "
                   + " ".join(f"{k} {t[k]:.4g}" for k in TCK) + f" fwd_tc/fwd_dev {t['fwd_tc'] / t['fwd_dev']:.4f}"
                   if tc else "") + f" | {time.time() - t0:.0f}s")
            if tc:
                for q in (r, t):
                    assert q["tc_E_c"] == 0 and q["tc_wired_c"] == 0 and q["tc_flips"] == 0, "c-tag drawn at it 0"
        same = all(res[0][k]["acc_val"] == res[1][k]["acc_val"] and res[0][k]["N"] == res[1][k]["N"]
                   and res[0][k]["E"] == res[1][k]["E"] for k in (0, 1)) \
            and res[0][1]["acc_test"] == res[1][1]["acc_test"]
        log(f"size {cfg.H} {'IDENTICAL' if same else 'DIFFERENT (failed)'} scores twocomp 0 vs 1; "
            f"c-tag counters 0 (asserted)")
else:
    log(f"CONTROL tc_twin pre-check (framework broken on purpose, does not gate): genome {a.theta}, TEST "
        f"development (dev seed {G.CHARLM_DEV_TEST_SEED}), then c-tags forced on {a.frac:.0%} of recurrent "
        f"drive synapses, r log-uniform [0.005, 0.5] per HN (rng 4000 + size); ridge acc_test vs plain")
    for cfg in cfgs:
        c = G.Cfg(**{**cfg.dict(), "twocomp": 1})
        sp = G.spec_for(c)
        net = G.Net(c, 0)
        net.develop(sp.map_theta(th0), sp, CL.dev_stream(c.T_d, G.CHARLM_DEV_TEST_SEED))
        net.frozen_flag = True
        assert (net.tct == 0).all()
        A = np.flatnonzero(net.alive)
        res = {}
        for arm in ("plain", "twin"):
            if arm == "twin":                           # CONTROL: set outside the policy
                rng = np.random.default_rng(4000 + c.H)
                fill = net.src[A] < net.cap
                drive = fill & (net.gt[A] == 0)
                net.tct[A] = ((rng.random(fill.shape) < a.frac) & drive).astype(np.int64)
                net.rr[A] = np.exp(rng.uniform(np.log(0.005), np.log(0.5), len(A)))
            sf, fs = net.frozen()
            ev = CL.evaluate_charlm(sf, CL.CHARLM_SEED, True)
            res[arm] = ev
            log(f"size {c.H} arm {arm} N {net.N} E {net.edges()} E_drive {int(((net.src[A] < net.cap) & (net.gt[A] == 0)).sum())} "
                f"E_c {int((net.tct[A] == 1).sum())} r mean {net.rr[A].mean():.4f} | acc_test {ev['acc_test']:.4f} "
                f"bpc_test {ev['bpc_test']:.3f} acc_val {ev['acc_val']:.4f} fwd_step {fs} | {time.time() - t0:.0f}s")
        log(f"size {c.H} CONTROL twin - plain acc_test {res['twin']['acc_test'] - res['plain']['acc_test']:+.4f}")
