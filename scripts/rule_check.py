"""Do the found rules learn from the reward? Untrained scores over 12 new lives, true against wrong reward (CONTROL). Validation clips."""
import sys
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.argv = [sys.argv[0], "runs/search/base_s1.npz,runs/search/base_s0.npz"] + sys.argv[1:]
sys.path.insert(0, "scripts")
import rule_search as R  # noqa: E402

T = ("iris", "cancer", "motions", "digits", "power", "gunpoint")


def f(j):
    i, t, s, c = j
    r = R.S.life(R.genome(i), "std_" + t, 5_000_000 + 1000 * i + s, 300, 2e9, False, c)
    return 0.0 if r["over"] else r["at0"], r["N"], r["learn"]


if __name__ == "__main__":
    for t in T:
        R.S.need("std_" + t)
    with ProcessPoolExecutor(2, mp_context=mp.get_context("fork")) as p:
        for i in map(int, sys.argv[2].split(",")):
            for c in ("", "wrong"):
                V = np.array(list(p.map(f, [(i, t, s, c) for t in T for s in range(12)]))).reshape(len(T), 12, 3)
                print(f"genome {i} {'CONTROL wrong reward' if c else 'true reward         '} " + " ".join(f"{t} {v[:, 0].mean():.2f}({v[:, 0].std() / 3.46:.2f})" for t, v in zip(T, V)) + f" | N {V[:, :, 1].mean():.0f} learn {V[:, :, 2].mean():.2f}", flush=True)
