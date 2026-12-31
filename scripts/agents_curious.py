"""CONTROL: hand-set policy on the rare-reward agents with the curiosity gene off / on. argv: <steps> <task,...>. Prints return (random actions in brackets) and finished episodes with reward."""
import sys
sys.path[:0] = ['.', 'scripts']
import numpy as np
from answer_hand_std import A, G, S
for t in sys.argv[2].split(","):
    for beta in (0, .1, .5, 2.):
        for noise in (-2., -.7):
            q = []
            for s in range(3):
                h = G(-6., 1., scale=5., gamma=3., noise=noise)
                h[A.P + 15] = np.log(beta) if beta else -60
                q.append(A.agent(h, t, int(sys.argv[1]), s, n0=150, max_ops=1e11))
            print(f"{t} novelty x{beta} noise {np.exp(noise):.2f}: return {np.round([x[3] for x in q], 2).tolist()} random {S.RANDOM[t]} learn/fwd {q[0][1][1] / q[0][1][0]:.2f}", flush=True)
