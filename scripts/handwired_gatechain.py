"""GATE-CHAIN expressivity check (info only, CONTROL: weights/types written by hand, not by the
policy). Same neuron model as devnet --gate-syn (x = tanh((sum_drive w x + w_u u) * prod_gate
sigmoid(w x) + b), leak a = 1). Hand net: 6 sensor HNs (w_u = 2), suit delay lines d[m][s]
(driving chains), a play-onset chain q[m], 'not at answer position j' HNs nj (driving + bias),
and readout HNs r[j][s] = drive from d[m_j][s] gated by nj (gating synapse, w = -10). Ridge
readout on all HNs (popgym_tasks.ridge_acc). Timing offsets (o1, o2) picked on val. Baselines
(CONTROL): random nets of the same N, k = 6 random sources, w ~U[-1,1]*g, driving only or 30%
gating, best of seeds x g on val.
  PYTHONPATH=. python scripts/handwired_gatechain.py --L 4 --log runs/devnet/handwired_gatechain.log"""
import argparse
import itertools

import numpy as np

from evo_devo_net.devnet import game as G
from evo_devo_net.tasks2 import popgym_tasks as P


class Builder:
    def __init__(self, cap):
        self.cfg = G.Cfg(H=16, W=max(16, cap // 16 + 1), FI=16, syn_head=1, gate_syn=1, task="popauto")
        self.net = G.Net(self.cfg, 0)
        n = self.net
        n.alive[:] = False
        n.src[:] = n.cap
        n.w[:] = 0.0
        n.gt[:] = 0
        n.wu[:] = 0.0
        n.b[:] = 0.0
        n.a[:] = 1.0
        self.k = 0

    def unit(self, b=0.0, ch=None, wu=0.0):
        i = self.k
        self.k += 1
        self.net.alive[i] = True
        self.net.b[i] = b
        if ch is not None:
            self.net.ch[i], self.net.wu[i] = ch, wu
        return i

    def syn(self, i, j, w, gate=0):
        n = self.net
        sl = int(np.flatnonzero(n.src[i] == n.cap)[0])
        n.src[i, sl], n.w[i, sl], n.gt[i, sl] = j, w, gate


def hand(L, M, o1, o2):
    B = Builder(6 + 5 * M + 5 * L + 8)
    sen = [B.unit(ch=c, wu=2.0) for c in range(6)]
    d = {0: [sen[2 + s] for s in range(4)]}
    for m in range(1, M + 1):
        d[m] = []
        for s in range(4):
            i = B.unit()
            B.syn(i, d[m - 1][s], 2.0)
            d[m].append(i)
    q = {0: sen[0]}
    for m in range(1, M + 1):
        q[m] = B.unit()
        B.syn(q[m], q[m - 1], 2.0)
    for j in range(L):
        a, b = j + o1, j + o1 + 1
        if a < 0 or b > M:
            continue
        nj = B.unit(b=3.0)
        B.syn(nj, q[a], -6.0)
        B.syn(nj, q[b], 6.0)
        m = 2 * j - 1 + o2
        if m < 0 or m > M:
            continue
        for s in range(4):
            r = B.unit()
            B.syn(r, d[m][s], 2.0)
            B.syn(r, nj, -10.0, gate=1)
    return B.net


def rand_net(N, seed, g, frac_gate, k=6):
    B = Builder(N + 8)
    r = np.random.default_rng(seed)
    for c in range(6):
        B.unit(ch=c, wu=2.0)
    for _ in range(N - 6):
        B.unit(b=r.uniform(-0.1, 0.1))
    for i in range(6, N):
        for j in r.integers(0, N, k):
            B.syn(i, int(j), r.uniform(-1, 1) * g, gate=int(r.random() < frac_gate))
    return B.net


def score(net, U, Y, M, E, sc):
    f, fl = net.frozen()
    return P.ridge_acc(f(U), Y, M, E, scale=sc), net.N, fl


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--L", type=int, default=4)
    p.add_argument("--log", default="")
    a = p.parse_args()
    fh = open(a.log, "a") if a.log else None

    def log(s):
        print(s, flush=True)
        if fh:
            fh.write(s + "\n")
            fh.flush()

    L = a.L
    U, Y, M, E, sc = P.auto_stream(L, P.N_FIT + P.N_VAL + P.N_TEST, P.POP_SEED)
    best = None
    for o1, o2 in itertools.product([-1, 0, 1], [-1, 0, 1, 2]):
        r, N, fl = score(hand(L, 2 * L + 2, o1, o2), U, Y, M, E, sc)
        if best is None or r["acc_val"] > best[0]["acc_val"]:
            best = (r, N, fl, o1, o2)
    r, N, fl, o1, o2 = best
    log(f"CONTROL hand-wired gate chain Autoencode-{L}: acc_test {r['acc_test']:.4f} reward "
        f"{r['reward_test']:+.4f} acc_val {r['acc_val']:.4f} (o1 {o1} o2 {o2}) N {N} fwd/step {fl}")
    for fg in (0.0, 0.3):
        bb = None
        for s, g in itertools.product(range(4), [0.5, 1.0, 2.0]):
            rr, NN, ff = score(rand_net(N, s, g, fg), U, Y, M, E, sc)
            if bb is None or rr["acc_val"] > bb[0]["acc_val"]:
                bb = (rr, s, g)
        log(f"CONTROL random net N {N} gating frac {fg}: acc_test {bb[0]['acc_test']:.4f} reward "
            f"{bb[0]['reward_test']:+.4f} acc_val {bb[0]['acc_val']:.4f} (seed {bb[1]} g {bb[2]})")


if __name__ == "__main__":
    main()
