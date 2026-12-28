"""CONTROL (no learning): trivial-policy floors of the closed-loop xtask members, through the same wrappers the game
uses. Every constant action + uniform random (discrete); zero thrust, 8 constant thrusts + uniform random
(waterworld). Constants are ranked on SEL_SEED; the reported floor is that policy re-scored on REF_SEED (no
best-of-n bias). Neither is a TEST or ES seed."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from evo_devo_net.tasks2 import closedloop as CLP  # noqa: E402

SEL_SEED, REF_SEED = 31337, 41337
EPS = {"waterworld": (16, 64), "fourrooms": (50, 100), "breakout": (50, 200), "freeway": (4, 24)}


def score(task, pol, seed, n):
    env, rng, rets = CLP.make(task, seed), np.random.default_rng(seed), []
    for _ in range(n):
        env.reset()
        R, done = 0.0, False
        while not done:
            _, r, done = env.step(pol(rng))
            R += r
        rets.append(R)
    return np.mean(rets), np.std(rets) / np.sqrt(n)


for t in (sys.argv[1].split(",") if len(sys.argv) > 1 else EPS):
    n_out, disc = CLP.TASKS[t]["n_out"], CLP.TASKS[t]["discrete"]
    if disc:
        pols = {f"const_{a}": (lambda rng, y=np.eye(n_out)[a]: y) for a in range(n_out)}
        rand = lambda rng: np.eye(n_out)[rng.integers(n_out)]  # noqa: E731
    else:
        pols = {"zero": lambda rng: np.zeros(2)}
        for k in range(8):
            v = 0.5 * np.array([np.cos(k * np.pi / 4), np.sin(k * np.pi / 4)])
            pols[f"thrust0.5_{45 * k}deg"] = lambda rng, v=v: v
        rand = lambda rng: rng.uniform(-1, 1, 2)  # noqa: E731
    ns, nr = EPS[t]
    sel = {k: score(t, p, SEL_SEED, ns)[0] for k, p in pols.items()}
    b = max(sel, key=sel.get)
    m, se = score(t, pols[b], REF_SEED, nr)
    r, rse = score(t, rand, REF_SEED, nr)
    print(f"CONTROL const {t} sel_seed {SEL_SEED} n {ns}: " + " ".join(f"{k} {v:.4f}" for k, v in sel.items())
          + f" | best {b} ref_seed {REF_SEED} n {nr}: {m:.4f} se {se:.4f} | uniform_random {r:.4f} se {rse:.4f}", flush=True)
