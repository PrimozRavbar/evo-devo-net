"""Pre-eval of a charlm-evolved genome (CLGRP s0, its config, in-layout full) on --task smnist at
one scale-fit size: python scripts/smnist_preeval.py SIZE train|test. Info only."""
import json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from evo_devo_net.devnet import game as G
from evo_devo_net.tasks2 import smnist as SM
cfgd = json.loads(open("runs/devnet/CLGRP_charlm_screen_s0.log").readline()[7:])
keys = G.Cfg().dict().keys()
c = {k: v for k, v in cfgd.items() if k in keys}
c.update(task="smnist", in_layout="full")
th = np.load("runs/devnet/CLGRP_charlm_screen_s0_theta.npy")
sz = int(sys.argv[1]); test = sys.argv[2] == "test"
f = sz / c["H"]
c.update(H=sz, W=sz, in_cols=max(1, round(c["in_cols"] * f)), T_d=round(c["T_d"] * f * f))
cfg = G.Cfg(**c); spec = G.spec_for(cfg)
print("P", spec.P, "theta", th.shape, "T_d", cfg.T_d, flush=True)
t = time.time()
r = G.episode_smnist(th, spec, cfg, 0, test=test)
ks = ["acc_val", "acc_test", "step0_acc_test", "N", "E", "fwd_dev", "learn", "readout", "fwd", "fwd_step"]
print(f"PREEVAL size {sz} test {test}", {k: (round(r[k], 4) if isinstance(r[k], float) else r[k]) for k in ks if k in r},
      f"learn/fwd_dev {r['learn']/r['fwd_dev']:.3f} readout/fwd {r['readout']/r['fwd']:.2f} | {time.time()-t:.0f}s", flush=True)
