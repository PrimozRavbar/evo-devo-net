"""CONTROL, bar (a) of docs/game_answer_hns.md on the word tasks: tuned random local net (no policy, N HNs) + the hand-written online reward rule (sources z-scored online,
one voter per word), same lives (words, clips, streams) as es.py. argv: <task> <N> <lives>. Settings chosen on lives 0..L-1 by validation, TEST on 8 other lives."""
import sys, time
sys.path[:0] = ['.']
import numpy as np
from evo_devo_net.answer import es as S
t, N, L, T0 = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), time.time()
S.need(t)


def net(seed, s_in, rho, leak, D=40, K=6, k_in=2):
    r = np.random.default_rng(seed)
    B, A = np.zeros((N, D)), np.zeros((N, N))
    for i in range(N):
        c = i * D // N
        B[i, (c + r.permutation(5)[:k_in] - 2) % D] = r.uniform(-1, 1, k_in) * s_in
        A[i, r.integers(0, N, K)] = r.uniform(-1, 1, K) * rho / np.sqrt(K / 3)
    b = r.uniform(-1, 1, N) * 0.24

    def f(X):
        x, m = np.zeros((len(X), N)), 0
        for k in range(X.shape[1]):
            x = x + leak * (np.tanh(x @ A.T + X[:, k] @ B.T + b) - x)
            m = m + x
        return np.hstack([x, m / X.shape[1]])
    return f


def life(F, y, V, C, lr, r, eps=0.1):
    mu, va, W = F[0].copy(), np.ones(F.shape[1]) * 0.1, np.zeros((C, F.shape[1]))
    for k in range(1, len(F)):
        s = max(0.01, 1 / (k + 1))
        q = F[k] - mu
        mu += s * q
        va += s * (q * q - va)
        x = (F[k] - mu) / np.sqrt(va + 1e-6)
        o = W @ x + 1 / C
        a = r.integers(C) if r.random() < eps else int(np.argmax(o + 1e-6 * r.random(C)))
        W[a] += lr / (x @ x + 1e-6) * ((a == y[k]) - o[a]) * x
    return (((V - mu) / np.sqrt(va + 1e-6)) @ W.T).argmax(1)


sd, sets = 777, [(a, b, c) for a in (.25, .5, 1.) for b in (0., .6) for c in (.1, .3, 1.)]
D = [S.words_task(t, sd + 7919 * q, 1500, 200, False) for q in range(L)]
res = {}
for z in sets:
    f = net(1, *z)
    H = [(f(d["X"]), f(d["Xv"])) for d in D]
    for lr in (.03, .1, .3):
        res[z + (lr,)] = np.mean([(life(F, d["y"], V, d["C"], lr, np.random.default_rng(q)) == d["yv"]).mean() for q, ((F, V), d) in enumerate(zip(H, D))])
z = max(res, key=res.get)
x = []
for q in range(8):
    d, f = S.words_task(t, 10_000_000 + 7919 * q, 1500, 200, True), net(11 + q, *z[:3])
    x.append((life(f(d["X"]), d["y"], f(d["Xt"]), d["C"], z[3], np.random.default_rng(q)) == d["yt"]).mean())
print(f"{t} N {N} random net + hand-written reward rule: val {res[z]:.3f} TEST {np.mean(x):.3f} sd {np.std(x):.3f} setting s_in, rho, leak, lr {z} | {time.time() - T0:.0f}s")
