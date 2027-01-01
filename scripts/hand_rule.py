"""(hand1.log, hand2.log: BROKEN, the synapse program ran before the reward was written. Now the order is REWARD, HN, SYN, actions.)
CONTROL, diagnosis only, never used for evolution: can the game learn from the reward during development at all? A hand-written rule (weight += rate x (reward - base) x own option answered x sender output) is put into the
s1 genome; untrained scores, validation clips, true against wrong reward."""
import sys
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

sys.path.insert(0, ".")
from evo_devo_net.rules import es as S, genome as G  # noqa: E402

torch.set_num_threads(1)
S.POINTS, S.LR = [0], 0.01
T = sys.argv[2].split(",")


def hand(rate, gate, base=0.4, off=True, call=None, still=False, dev=None):
    th = np.load("runs/search/base_s1.npz")["th"].copy()
    G.part(th, "SYN")[:, :3] = G.CODES["op"][0]
    G.part(th, "HN")[:, :3] = G.CODES["op"][0]
    G.put(th, "HN", 0, "glob", 14, 1)
    G.put(th, "HN", 1, "lin", 14, 14, 4, 1.0, -base)
    G.put(th, "HN", 2, "mul", 14, 14, 3, 1.0)
    G.put(th, "SYN", 0, "read_t", 2, 14)
    G.put(th, "SYN", 1, "read_s", 3, 0)
    G.put(th, "SYN", 2, "mul", 2, 2, 3, rate)
    G.put(th, "SYN", 3, "lin", 0, 0, 2, 1.0, 1.0)
    G.part(th, "misc")[G.MISC.index("tgt_b")] = gate
    G.part(th, "order")[:] = [0.0, 1.0, 2.0, 3.0]
    G.part(th, "SB")[:2] = 0                                  # the synapse P-net writes nothing
    if off:                                                   # the synapse P-net is switched off: no cost
        G.part(th, "Son")[:] = -1.0
    if call is not None:                                      # how often HNs act
        G.part(th, "misc")[G.MISC.index("call_b")] = call
        G.part(th, "misc")[G.MISC.index("call_a")] = 0
    if still:                                                 # HNs that vote already do not act any more
        G.part(th, "misc")[G.MISC.index("call_a")] = -6.0
        G.part(th, "call_p")[:] = G.CODES["H"][2]
        G.part(th, "misc")[G.MISC.index("call_b")] = -3.0
    if dev is not None:
        G.part(th, "misc")[G.MISC.index("dev")] = dev
    return G.rescale(th, 0.35)


def f(j):
    th, t, s, c = j
    r = S.life(th, "std_" + t, 7_000_000 + s, 300, 2e10, False, c)
    return -1.0 if r["over"] else r["at0"], r["N"], r["E"], r["learn"]


if __name__ == "__main__":
    for t in T:
        S.need("std_" + t)
    if sys.argv[1] == "show":
        print(G.show(G.decode(hand(0.1, 0.0))))
    with ProcessPoolExecutor(2, mp_context=mp.get_context("fork")) as p:
        for base in (0.4, 0.0):                               # 0: plain reward x own option answered x sender output
            for c in ("", "wrong"):
                V = np.array(list(p.map(f, [(hand(0.03, 0.0, base), t, s, c) for t in T for s in range(24)]))).reshape(len(T), 24, 4)
                print(f"order fixed, rate 0.03 base {base} {c or 'true':5s} " + " ".join(f"{t} {v[:, 0].mean():.2f}({v[:, 0].std() / 4.9:.2f})" for t, v in zip(T, V)) + f" | N {V[:, :, 1].mean():.0f} E {V[:, :, 2].mean():.0f} learn {V[:, :, 3].mean():.2f}", flush=True)
    print("DONE")
