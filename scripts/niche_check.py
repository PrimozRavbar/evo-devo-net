"""Pre-check of game NICHE (docs/games_reward_dev.md), CONTROL only: scripted stand-in, no policy, no ES. argv: <group> <seed> <N>.
Tuned random net; ROUNDS times 30% of the HNs are removed and redrawn at random (weights in and out, bias, input), then the net is run anew:
 niche: the HNs most like 32 near HNs (mean corr^2 of the final state over 400 development clips) | turnover: the same number at random.
Accuracy: ridge on 12000 fit clips, all validation clips (never TEST; alpha chosen on them, the same for every arm)."""
import sys, time
sys.path[:0] = ['.']
import numpy as np
import scipy.sparse as sp
from evo_devo_net.tasks2 import seqcls as SQ, shd as SH
T, SEED, N, ROUNDS, K, T0 = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), 6, 6, time.time()
M = SQ.module(T)
X, y = M.data5()[:2]
fp = M.pools()[0]
U = np.asarray(M.seqs(X[np.sort(np.random.default_rng(100 + SEED).choice(fp, 400, replace=False))]), np.float32)
D = U.shape[2]
site, h = np.arange(N) * D // N, max(K, int(1.5 * N / D))


def draw(r, ids, P):
    n = len(ids)
    P["ch"][ids] = (site[ids, None] + np.argsort(r.random((n, 5)), 1)[:, :2] - 2) % D
    P["wi"][ids] = r.uniform(-1, 1, (n, 2)) * .484
    P["src"][ids] = (ids[:, None] + r.integers(1, h + 1, (n, K)) * r.choice([-1, 1], (n, K))) % N
    P["w"][ids] = r.uniform(-1, 1, (n, K)) * .6 / np.sqrt(2)
    P["b"][ids] = r.uniform(-1, 1, n) * .24


def states(P, u):
    A = sp.csr_matrix((P["w"].ravel(), (np.repeat(np.arange(N), K), P["src"].ravel())), (N, N), dtype=np.float32)
    B = sp.csr_matrix((P["wi"].ravel(), (np.repeat(np.arange(N), 2), P["ch"].ravel())), (N, D), dtype=np.float32)
    x, m, b = np.zeros((N, len(u)), np.float32), 0, P["b"][:, None].astype(np.float32)
    for t in range(u.shape[1]):
        x = x + np.float32(.1) * (np.tanh(A @ x + B @ u[:, t].T + b) - x)
        m = m + x
    return x, m / u.shape[1]


def acc(P):
    def q(V):
        o = [np.hstack([z.T for z in states(P, np.asarray(V[k:k + 250], np.float32))]) for k in range(0, len(V), 250)]
        return np.vstack(o)
    return SH.evaluate_ds(M, q, 7, True, n_fit=12000)["acc_val"]


def alike(P, r):
    x = states(P, U)[0]
    x = (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-6)
    j = (np.arange(N)[:, None] + r.integers(1, h + 1, (N, 32)) * r.choice([-1, 1], (N, 32))) % N
    return np.array([((x[j[i]] @ x[i] / x.shape[1]) ** 2).mean() for i in range(N)])


base = {k: np.zeros((N, 2) if k in ("ch", "wi") else (N, K) if k != "b" else N, int if k in ("ch", "src") else float) for k in ("ch", "wi", "src", "w", "b")}
draw(np.random.default_rng(SEED), np.arange(N), base)
out = {"random": acc(base)}
for arm in ("niche", "turnover"):
    P, r = {k: v.copy() for k, v in base.items()}, np.random.default_rng(50 + SEED)
    a0 = alike(P, r).mean()
    for _ in range(ROUNDS):
        s = alike(P, r)
        draw(r, np.argsort(-s)[:int(.3 * N)] if arm == "niche" else r.permutation(N)[:int(.3 * N)], P)
    out[arm] = acc(P)
    print(f"{T} seed {SEED} {arm}: mean corr^2 {a0:.3f} -> {alike(P, r).mean():.3f}", flush=True)
print(f"RESULT {T} seed {SEED} N {N} " + " ".join(f"{k} {v:.4f}" for k, v in out.items()) + f" | {time.time() - T0:.0f}s", flush=True)
