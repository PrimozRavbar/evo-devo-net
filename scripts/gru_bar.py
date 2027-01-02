"""CONTROL for a p-cost: validation score of a GRU trained by backprop (the trainer of our nets) at each total compute, per task. Written to evo_devo_net/rules/gru_bar.json, only read by the fitness.
Compute in units of 15 training steps of a GRU-16. Best of sizes x learning rates at each compute (picked on <seeds> seeds, scored on as many fresh ones), and never below what less compute reached. Our nets and the ES never see it otherwise.
argv: <task,...> <seeds> <most steps, clips> <most steps, agents>. Tasks already in the file are skipped."""
import fcntl
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, ".")
from evo_devo_net.answer import envs as V  # noqa: E402
from evo_devo_net.answer.es import RANDOM  # noqa: E402
from evo_devo_net.rules import es as S, train as T  # noqa: E402

OUT, UNITS = "evo_devo_net/rules/gru_bar.json", [0, 0.1, 0.33, 1, 3.3, 10, 33, 100, 333]
load = lambda: json.load(open(OUT)) if os.path.exists(OUT) else {}  # noqa: E731
for t in sys.argv[1].split(","):
    if t in load():
        continue
    S.need(t)
    t0, env = time.time(), t.startswith("env_")
    if env:
        D, C, L, div = V.ENVS[t[4:]][1], V.ENVS[t[4:]][2], 1, V.ENVS[t[4:]][4]
    else:
        d = S.DATA[t]
        D, C, L = d["X"].shape[2], d["C"], d["X"].shape[1]
    cap = int(sys.argv[4 if env else 3])
    steps = lambda H: [min(cap, int(u * 15 * T.gru_ops(D, 16, C, L) / T.gru_ops(D, H, C, L))) for u in UNITS]  # noqa: E731

    def curve(H, lr, seed):
        T.torch.manual_seed(seed)
        net = T.GRU(D, C, H)
        if env:
            return [(x - RANDOM[t[4:]]) / div for x in T.agent_curve(net, t[4:], lr, seed, V.life_numbers(seed), 0, 1, [x * 976 for x in steps(H)], 0.1, 1)[0]]
        net.D, net.N, net.ticks, net.I = D, H, 1, [0]
        return T.clips_curve(net, d, lr, seed, steps(H), [(d["Xv"][:300], d["yv"][:300])])[0][:, 0]
    n = int(sys.argv[2])
    val = {(H, lr): np.mean([curve(H, lr, 30_000_000 + s) for s in range(n)], 0) for H in (16, 64) for lr in (0.003, 0.01, 0.03)}
    pick = [max(val, key=lambda x: val[x][k]) for k in range(len(UNITS))]
    fresh = {x: np.mean([curve(*x, 31_000_000 + s) for s in range(n)], 0) for x in set(pick)}      # fresh seeds: no luck of the best of six
    best, who = [fresh[x][k] for k, x in enumerate(pick)], [(*x, steps(x[0])[k]) for k, x in enumerate(pick)]
    best = np.maximum.accumulate(best).round(4).tolist()
    with open(OUT + ".lock", "w") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        b = dict(load(), **{t: dict(units=UNITS, score=best, setting=who)})
        json.dump(b, open(OUT, "w"), indent=0)
    print(t, best, who, f"{time.time() - t0:.0f}s", flush=True)
print("DONE")
