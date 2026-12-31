"""Genomes (or 'hand', CONTROL) unchanged on the moving-agent tasks: mean return per episode in the last quarter of a life. argv: <steps> <seeds> <genome,...> [env,...]"""
import sys, time
sys.path[:0] = ['.']
import numpy as np
from evo_devo_net.answer import game as A, envs as V
n, seeds = int(sys.argv[1]), int(sys.argv[2])
for t in sys.argv[4].split(",") if len(sys.argv) > 4 else V.ENVS:
    e, D, C, L, _ = V.ENVS[t]
    r = [f"{t:12s} random {V.random_return(e, D, C, L, 100000, 0)[0]:8.2f}"]
    for g in sys.argv[3].split(","):
        th, g2 = (A.hand(), 0.95) if g == "hand" else (A.pad(np.load(g)["th"]), 0.9)
        if th[A.P + 11] < -50 or g == "hand":
            th[A.P + 11] = np.log(g2 / (1 - g2))              # gamma: older genomes have none
        t0, q = time.time(), [A.agent(th, t, n, s, max_ops=2e10) for s in range(seeds)]
        r.append(f"{g.split('/')[-1][:14]} {np.mean([x[3] for x in q]):8.2f} (N {np.mean([len(x[0][5]) for x in q]):.0f} learn {np.mean([x[1][1] / x[1][0] for x in q]):.2f} {time.time() - t0:.0f}s)")
    print(" | ".join(r), flush=True)
