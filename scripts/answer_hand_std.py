"""CONTROL: hand-set policy (silent HNs with random weights, a minority of voters taught by dopamine minus own vote) on standard tasks and agents, version 6. argv: <task,...>"""
import sys
sys.path[:0] = ['.', 'scripts']
import numpy as np
from evo_devo_net.answer import es as S
A = S.A


def G(join, step=1., spread=1.6, hid=6, adapt=5., scale=5., gate=60., gamma=2., noise=-2.0):
    h, off, k = A.hand(), {}, 0
    for n, sh in A.SHAPES:
        off[n] = h[k:k + int(np.prod(sh))].reshape(sh)
        k += int(np.prod(sh))
    HB, HA, GA, SD = off['HB'], off['HA'], off['GA'], off['SD']
    HB[A.A_DIV, -1], HB[A.A_JOIN, -1], HB[A.NACT + 3, -1], HB[A.NACT + 3, 0] = -30, join, spread, -15
    HA[1, 7], HA[1, 0], HA[1, 5] = -40, -3 * np.log(hid + 1), 3
    GA[:] = 0
    GA[[0, 5, 6]] = -6, 7, 5
    SD[1, 9] += step
    h[A.P + 5], h[A.P + 9:A.P + 13] = noise, (adapt, scale, gamma, gate)
    return h


if __name__ == "__main__":
    S.LIVES = 2
    for t in sys.argv[1].split(","):
        S.need(t)
        for n0, j, st, sc in ((64, -4., 1, -60.), (64, -4., 2, -60.), (64, -4., 1, 5.), (300, -6., 1, 5.), (300, -6., 2, 5.)):
            r = S.job((G(j, st, scale=sc), t, 3, 1500, 300, False, dict(max_ops=1e11, n0=n0)))
            print(t, "N", n0, "step", st, "scale", sc, {k: round(float(r[k]), 3) for k in ('val', 'voters', 'E', 'learn', 'skipped')}, flush=True)
