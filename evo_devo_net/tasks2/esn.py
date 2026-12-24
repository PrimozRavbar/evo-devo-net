"""CONTROL baselines for the reservoir tasks: random leaky-tanh ESN and a linear lag line.

These are CONTROLS (not the system): random fixed reservoirs / delay lines + ridge readout.
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


def make_esn(N, edges, rho, in_scale, leak, seed):
    """x(t) = (1-a) x(t-1) + a tanh(W x(t-1) + w_in u(t)); W has `edges` nonzeros ~U[-1,1]
    (random positions, no duplicates), rescaled to spectral radius rho; w_in ~U[-1,1]*in_scale.
    Returns states_fn(u) -> X (T x N) and forward flops per step."""
    rng = np.random.default_rng(seed)
    edges = min(edges, N * N)
    idx = rng.choice(N * N, size=edges, replace=False)
    W = sp.csr_matrix((rng.uniform(-1, 1, edges), (idx // N, idx % N)), shape=(N, N))
    try:
        r = abs(spla.eigs(W, k=1, which="LM", return_eigenvectors=False, maxiter=5000,
                          tol=1e-6)[0])
    except Exception:
        r = np.max(np.abs(np.linalg.eigvals(W.toarray())))
    W = (W * (rho / max(r, 1e-12))).tocsr()
    w_in = rng.uniform(-1, 1, N) * in_scale
    dense = edges > 0.2 * N * N
    Wd = W.toarray() if dense else None

    def states_fn(u):
        T = len(u)
        X = np.empty((T, N))
        x = np.zeros(N)
        for t in range(T):
            pre = (Wd @ x if dense else W @ x) + w_in * u[t]
            x = (1 - leak) * x + leak * np.tanh(pre)
            X[t] = x
        return X

    flops_step = 2 * edges + 2 * N + 4 * N        # matvec + input + leak/tanh (approx)
    return states_fn, flops_step


def make_lags(L):
    """Linear delay line: X[t] = [u(t), u(t-1), ..., u(t-L+1)] (zeros before start)."""
    def states_fn(u):
        T = len(u)
        X = np.zeros((T, L))
        for k in range(min(L, T)):
            X[k:, k] = u[:T - k]
        return X
    return states_fn
