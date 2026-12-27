"""CONTROL references for the closed-loop tasks on the fixed TEST scoring seed (devnet/closed.py):
random policy (uniform actions), no-op (constant action / zero thrust), and random fixed nets with fixed
random motor readout (no head training, no development): leaky tanh ESN N (fan-in 16, rho 0.95, leak 0.5,
input weights N(0, 1/din)), motor y = Wout x with Wout ~ N(0, 1/N) (2 or 7 outputs, same argmax / clip
rule as the game's motors). Usage: python scripts/closed_refs.py fourrooms [n_eps] [n_nets]"""
import sys

import numpy as np

from evo_devo_net.devnet import closed as C
from evo_devo_net.tasks2 import closedloop as CLP


def run(task, pol, n_eps, seed=C.CLOSED_TEST_SEED, reset=None):
    env = CLP.make(task, seed)
    R = []
    for _ in range(n_eps):
        u = env.reset()
        if reset:
            reset()
        done, tot = False, 0.0
        while not done:
            u, r, done = env.step(pol(u))
            tot += r
        R.append(tot)
    return np.array(R)


def main():
    task = sys.argv[1]
    n_eps = int(sys.argv[2]) if len(sys.argv) > 2 else C.N_TEST
    n_nets = int(sys.argv[3]) if len(sys.argv) > 3 else 5
    T = CLP.TASKS[task]
    rng = np.random.default_rng(0)
    k = T["n_out"]
    if T["discrete"]:
        rp = run(task, lambda u: np.eye(k)[rng.integers(k)], n_eps)
        print(f"REF {task} random_policy mean {rp.mean():.4f} sd {rp.std():.4f} success {np.mean(rp > 0):.3f}")
        for a in range(k):
            r = run(task, lambda u, a=a: np.eye(k)[a], n_eps)
            print(f"REF {task} const_action {a} mean {r.mean():.4f} success {np.mean(r > 0):.3f}")
    else:
        rp = run(task, lambda u: rng.uniform(-1, 1, k), n_eps)
        print(f"REF {task} random_policy mean {rp.mean():.4f} sd {rp.std():.4f}")
        r = run(task, lambda u: np.zeros(k), n_eps)
        print(f"REF {task} zero_action mean {r.mean():.4f} sd {r.std():.4f}")
    for N in (256, 1024):
        res = []
        for j in range(n_nets):
            g = np.random.default_rng([N, j])
            W = np.zeros((N, N))
            for i in range(N):
                W[i, g.choice(N, 16, replace=False)] = g.standard_normal(16)
            W *= 0.95 / np.max(np.abs(np.linalg.eigvals(W)))
            Win = g.standard_normal((T["din"], N)) / np.sqrt(T["din"])
            Wout = g.standard_normal((N, k)) / np.sqrt(N)
            st = {"x": np.zeros(N)}

            def pol(u, W=W, Win=Win, Wout=Wout, st=st):
                st["x"] = 0.5 * st["x"] + 0.5 * np.tanh(st["x"] @ W.T + u @ Win)
                return st["x"] @ Wout

            def rs(st=st):
                st["x"] = np.zeros(N)
            res.append(run(task, pol, n_eps, reset=rs).mean())
        print(f"REF {task} random_net_fixed_motors N {N} nets {n_nets} mean {np.mean(res):.4f} best "
              f"{np.max(res):.4f} per-net {' '.join(f'{x:.3f}' for x in res)}")


if __name__ == "__main__":
    main()
