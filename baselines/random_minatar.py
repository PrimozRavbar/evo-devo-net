"""CONTROL: uniform-random play on MinAtar, held-out seeds 9_000_000 + k, same protocol as es_linear_minatar
(sticky 0.1, env seeded via minatar_game.env_seed(ep_seed, 1)). Reports capped (1000) and uncapped (100k) return and
native episode length; for freeway also always-up (action 2) capped vs uncapped."""
from __future__ import annotations

import argparse

import numpy as np

from evo_devo_net.genome.minatar_game import N_ACT, MinAtarGame


def run(g, ep_seed, cap, pol):
    g.start(ep_seed, 1)
    rng = np.random.default_rng([int(ep_seed), 31337])
    ret, t, ret_cap = 0.0, 0, None
    while t < cap:
        a = int(rng.integers(N_ACT)) if pol == "random" else int(pol)
        r, d = g.step(a)
        ret += r; t += 1
        if t == 1000:
            ret_cap = ret
        if d:
            break
    return (ret if ret_cap is None else ret_cap), ret, t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", required=True)
    a = ap.parse_args()
    g = MinAtarGame(a.game)
    ho = [9_000_000 + k for k in range(16)]
    pols = ["random"] + (["2"] if a.game == "freeway" else [])
    print(f"CONTROL random_minatar game {a.game} n_ch {g.n_ch}", flush=True)
    for pol in pols:
        out = np.array([run(g, s, 100_000, pol) for s in ho])
        tag = "random" if pol == "random" else f"always_{pol}"
        print(f"EVAL {tag} cap1000 mean {out[:,0].mean():.2f} sd {out[:,0].std():.2f} | uncapped mean {out[:,1].mean():.2f} "
              f"sd {out[:,1].std():.2f} | native_len mean {out[:,2].mean():.0f} min {out[:,2].min():.0f} max {out[:,2].max():.0f} "
              f"frac_len>1000 {(out[:,2] > 1000).mean():.2f}", flush=True)


if __name__ == "__main__":
    main()
