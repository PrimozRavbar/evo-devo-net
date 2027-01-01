"""VERSION 8 ONLY (runs in runs/code_v8_f2fdbbb, not with the version 9 genome). PRE-CHECK: do random rule programs exist that LEARN during development? A genome keeps its growth numbers; its REWARD, HN and SYN programs are redrawn at random from the whole alphabet.
Scored without any training (step 0), validation clips. Cheap sieve: iris 1 life -> iris 2 new lives + cancer + digits -> 6 tasks. Within the learning bound, as always."""
import sys
import time
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

sys.path.insert(0, ".")
from evo_devo_net.rules import es as S, genome as G  # noqa: E402

torch.set_num_threads(1)
S.POINTS, S.LR = [0], 0.01
BASE = [np.load(f)["th"] for f in sys.argv[1].split(",")]
GUESS = dict(iris=1 / 3, cancer=0.63, digits=0.1, power=0.5, xor=0.5, tmaze=0.5, motions=0.25, mnist=0.1)


def genome(i):
    r = np.random.default_rng([77, i])
    th = BASE[i % len(BASE)].copy()
    if i < 2 * len(BASE):                                     # the base genomes themselves
        return th
    on = r.choice([0.2, 0.4, 0.7])
    for n in ("REWARD", "HN", "SYN"):
        p = G.part(th, n)
        p[:] = r.normal(size=p.shape) * 0.3
        p[:, :12] = r.normal(size=(len(p), 12)) * 0.6
        p[r.random(len(p)) >= on, :3] = G.CODES["op"][0]
    return G.rescale(th, 0.35)


def at0(i, t, s):
    r = S.life(genome(i), "std_" + t, 1000 * i + s, 300, 2e9)
    return -1.0 if r["over"] else (r["at0"] - GUESS[t]) / (1 - GUESS[t])


def one(i):
    a = [at0(i, "iris", 1)]
    if a[0] > 0.3 or i < 2 * len(BASE):
        a += [at0(i, "iris", 2), at0(i, "iris", 3), at0(i, "cancer", 1), at0(i, "digits", 1)]
        if np.mean(a[1:]) > 0.3:
            a += [at0(i, t, 4) for t in ("digits", "power", "xor", "tmaze", "motions", "mnist")]
    return i, a


if __name__ == "__main__":
    for t in GUESS:
        S.need("std_" + t)
    n, t0, best, n1, n2, over = int(sys.argv[3]), time.time(), [], 0, 0, 0
    with ProcessPoolExecutor(int(sys.argv[2]), mp_context=mp.get_context("fork")) as p:
        for k, (i, a) in enumerate(p.map(one, range(n), chunksize=8)):
            over += a[0] < 0
            if len(a) > 1:
                n1 += 1
                best.append((np.mean(a[1:5]), i))
            if len(a) > 5 or i < 2 * len(BASE):
                n2 += len(a) > 5
                print(f"genome {i} gain over a guess (1 = perfect), untrained: iris {a[0]:.2f} | iris iris cancer digits {np.round(a[1:5], 2).tolist()} | digits power xor tmaze motions mnist {np.round(a[5:], 2).tolist()} | {G.show(G.decode(genome(i))).split('SYN:')[-1].strip()[:200] if len(a) > 5 else 'base'}", flush=True)
            if (k + 1) % 2000 == 0:
                print(f"-- {k + 1} genomes, over bound or below a guess {over}, passed sieve 1 {n1}, sieve 2 {n2}, best {[(round(float(x), 2), j) for x, j in sorted(best)[::-1][:5]]} | {time.time() - t0:.0f}s", flush=True)
    print("DONE")
