"""The container restarted after the V9 start selection, before the first checkpoint. Rebuilds the chosen start genome (same seed, same sieve file) and the spreads from the log, checkpoint at round 0.
Not exact: spreads as printed (2 decimals); ops of the start selection were lost, estimated from V8b's (start + round 0), scaled by the run time."""
import re
import sys

import numpy as np

sys.path.insert(0, ".")
from evo_devo_net.rules import genome as G  # noqa: E402

V8 = {0: (9.13e11, 8.47e11, 1.93e13, 5380), 1: (1.11e12, 1.12e12, 7.87e12, 6470)}
for s in (0, 1):
    L = open(f"runs/rules/V9_s{s}.log").read()
    line = re.findall(r"^spread .*$", L, re.M)[0]
    k, secs = int(line.split("-> genome ")[1]), float(re.findall(r"^start: .*\| (\d+)s", L, re.M)[0])
    x = line.split(" | ")[0].split()[1:]
    spread = np.array([max(float(v), 0.02) for v in x[1::2]])
    assert len(spread) == 28
    z = np.load(f"runs/search/sieve9_start_s{s}.npz")
    th = G.rescale(G.start([s, k], k % 2 == 1), 0.35) if k < 64 else z["th"][k - 64]
    tot = np.array(V8[s][:3]) * secs / V8[s][3] + np.array([0, float(z["ops"]), 0])
    np.savez(f"runs/rules/V9_s{s}_ck.npz", th=th, th0=th, sigma=0.012, rate=6.0, spread=spread, wins=0, it=-1, tot=tot)
    m = f"REBUILT after a container restart: start genome {k} from its seed, spreads as printed, ops of the start selection ESTIMATED from V8b: fwd {tot[0]:.2e} learn {tot[1]:.2e} (sieve included) train {tot[2]:.2e}"
    open(f"runs/rules/V9_s{s}.log", "a").write(m + "\n")
    print(s, m)
