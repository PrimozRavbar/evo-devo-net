"""CONTROL, bar (a) of docs/game_answer_hns.md on the word and pattern tasks: tuned random local net (no policy, N HNs) + the hand-written online reward rule (sources z-scored online,
one voter per word), on exactly the 80 TEST lives of run seed <run> of es.py (same draws, same clip order with repeats).
argv: <task> <N> <tuning lives> <run> [clips] [lives]. Settings chosen by validation on other lives, TEST on the 80 lives. Ops counted as in the game (2 per synapse, 5 per HN per step)."""
import sys, time
sys.path[:0] = ['.']
import numpy as np
from evo_devo_net.answer import es as S
t, N, L, RUN, T0 = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), time.time()
K = int(sys.argv[5]) if len(sys.argv) > 5 else 1500      # clips per life
LT = int(sys.argv[6]) if len(sys.argv) > 6 else 8         # lives per development, as es.py --lives
make = S.pattern_task if t.startswith("pat") else S.words_task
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
D = [make(t, sd + 7919 * q, K, 200, False) for q in range(L)]
res = {}
for z in sets:
    f = net(1, *z)
    H = [(f(d["X"]), f(d["Xv"])) for d in D]
    for lr in (.03, .1, .3):
        res[z + (lr,)] = np.mean([(life(F, d["y"], V, d["C"], lr, np.random.default_rng(q)) == d["yv"]).mean() for q, ((F, V), d) in enumerate(zip(H, D))])
z = max(res, key=res.get)
x = []
for s in range(10):
    y = []
    for q in range(LT):
        sd = 10_000_000 + 1000 * RUN + s + 7919 * q
        d, f, o = make(t, sd, K, 200, True), net(sd, *z[:3]), np.random.default_rng([sd, 1]).integers(0, K, K)
        F = f(d["X"])[o]
        y.append((life(F, d["y"][o], f(d["Xt"]), d["C"], z[3], np.random.default_rng([sd, 2])) == d["yt"]).mean())
    x.append(np.mean(y))
fwd = d["X"].shape[1] * N * (2 * 8 + 5)
learn = 2 * N * (10 + 2 * d["C"] + 4) + d["X"].shape[1] * N    # per clip: z-scoring, votes, one row of weights, clip means
print(f"{t} clips {K} run {RUN} N {N} random net + hand-written reward rule: val {res[z]:.3f} TEST {np.mean(x):.3f} sd {np.std(x):.3f} each {np.round(x, 3).tolist()} learn/fwd {learn / fwd:.2f} ops {K * fwd:.2e} setting s_in, rho, leak, lr {z} | {time.time() - T0:.0f}s")
