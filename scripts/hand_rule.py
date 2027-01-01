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


GL, TO, FROM = 3 * G.HP, G.HP, 2 * G.HP                      # where global, receiver and sender places start in the table


def hand(rate, base=0.4, gate=0.0, seed=(0, 2)):
    """Version 9: a start genome whose list is replaced by: h14 = reward - base; h14 = h14 x own option answered; weight += rate x receiver h14 x sender output; act."""
    th = G.start(list(seed))
    G.part(th, "LEARN")[:, 3:6] = G.CODES["op"][0]
    G.line(th, 0, "hn", "lin", 14, GL + 1, GL, 0, 1.0, -base)
    G.line(th, 1, "hn", "mul", 14, 14, 3, 0, 1.0)
    G.line(th, 2, "syn", "prod", 0, GL, TO + 14, FROM, rate)
    G.line(th, 3, "act")
    G.part(th, "misc")[G.MISC.index("tgt_b")] = gate
    return G.rescale(th, 0.35)


def f(j):
    th, t, s, c = j
    r = S.life(th, "std_" + t, 7_000_000 + s, 300, 2e10, False, c)
    return -1.0 if r["over"] else r["at0"], r["N"], r["E"], r["learn"]


if __name__ == "__main__":
    for t in T:
        S.need("std_" + t)
    print(G.show(G.decode(hand(0.03))), flush=True)
    with ProcessPoolExecutor(2, mp_context=mp.get_context("fork")) as p:
        for base in (0.4, 0.0):
            for c in ("", "wrong"):
                V = np.array(list(p.map(f, [(hand(0.03, base), t, s, c) for t in T for s in range(24)]))).reshape(len(T), 24, 4)
                print(f"version 9, rate 0.03 base {base} {c or 'true':5s} " + " ".join(f"{t} {v[:, 0].mean():.2f}({v[:, 0].std() / 4.9:.2f})" for t, v in zip(T, V)) + f" | N {V[:, :, 1].mean():.0f} E {V[:, :, 2].mean():.0f} learn {V[:, :, 3].mean():.2f}", flush=True)
    print("DONE")
