"""CONTROL only, no policy: how much of the full readout do 32 OUTPUT HNs keep on speech? argv: <group> <N>.
One tuned random local net (settings: B search of evo_controls.py, s0/s1) of N - 32 HNs; 32 output HNs read K of them, in the linear range,
so their [final, mean] = W x [final, mean]. Head: the same ridge on the 32 output HNs only. TEST accuracy, 2 nets, 3 draws of W.
 full: ridge on all HNs | rand K: random sources, random weights | pca: top 32 principal components of the states on the development
 stream, dense (what label-free learning could reach) | pcaK: sparse version, each output's K largest PCA weights."""
import sys, time
T, N, T0 = sys.argv[1], int(sys.argv[2]), time.time()
sys.path[:0] = ['.']
import numpy as np
import scipy.sparse as sp
from evo_devo_net.devnet import game as G
from evo_devo_net.tasks2 import seqcls as SQ, shd as SH
M, n, O = SQ.module(T), N - 32, 32
dev = np.asarray(M.dev_stream(8000, G.SHD_DEV_TEST_SEED), np.float64)
D = dev.shape[1]


def net(seed, k_in=2, s_in=.484, rho=.6, bias=.24, leak=.1, K=6):
    r = np.random.default_rng(seed)
    site = np.arange(n) * D // n
    ch = (site[:, None] + np.argsort(r.random((n, 5)), 1)[:, :k_in] - 2) % D
    B = sp.csr_matrix((r.uniform(-1, 1, ch.size) * s_in, (np.repeat(np.arange(n), k_in), ch.ravel())), (n, D))
    h = max(K, int(1.5 * n / D))
    src = (np.arange(n)[:, None] + r.integers(1, h + 1, (n, K)) * r.choice([-1, 1], (n, K))) % n
    A = sp.csr_matrix((r.uniform(-1, 1, n * K) * rho / np.sqrt(K / 3), (np.repeat(np.arange(n), K), src.ravel())), (n, n))
    b = r.uniform(-1, 1, n)[:, None] * bias

    def run(U, each=None):
        x, m = np.zeros((n, len(U))), 0
        for t in range(U.shape[1]):
            x = x + leak * (np.tanh(A @ x + B @ U[:, t].T + b) - x)
            m = m + x
            if each is not None:
                each(x)
        return x.T, m.T / U.shape[1]
    return run


for s in (11, 12):
    run, memo, X = net(s), {}, []

    def feats(U):
        k = (np.shape(U), float(np.sum(U[:50])), float(np.sum(U[-50:])))
        if k not in memo:
            p = [run(np.asarray(U[i:i + 128], np.float64)) for i in range(0, len(U), 128)]
            memo[k] = [np.vstack(z) for z in zip(*p)]
        return memo[k]

    def acc(W=None):
        q = lambda U: np.hstack([z if W is None else z @ W.T for z in feats(U)])  # noqa: E731
        return SH.evaluate_ds(M, q, M.GSC_SEED, True, n_fit=None, n_val=None)["acc_test"]
    print(T, "N", N, "net", s, f"full {acc():.3f} | {time.time() - T0:.0f}s", flush=True)
    r = np.random.default_rng(s)
    for K in (8, 32, n):
        v = []
        for _ in range(3):
            W = np.zeros((O, n))
            for o in range(O):
                W[o, r.choice(n, K, replace=False)] = r.normal(size=K) / np.sqrt(K)
            v.append(acc(W))
        print(f"  rand K {K}: {np.round(v, 3)}", flush=True)
    run(dev[None], lambda x: X.append(x[:, 0].copy()))
    Z = np.array(X[200:])
    V = np.linalg.svd(Z - Z.mean(0), full_matrices=False)[2][:O]
    print(f"  pca: {acc(V):.3f}", flush=True)
    for K in (8, 32):
        W = np.where(np.abs(V) >= np.sort(np.abs(V), 1)[:, [-K]], V, 0)
        print(f"  pca K {K}: {acc(W):.3f} | {time.time() - T0:.0f}s", flush=True)
