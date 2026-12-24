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


def make_random_leaky(N, rho, in_scale, frac_in, seed, fanin=10, leak_lo=0.1, leak_hi=1.0,
                      bias_scale=0.0):
    """CONTROL 'random undeveloped net' in the G1 neuron model:
    x_i <- (1-a_i) x_i + a_i tanh(sum_j W_ij x_j + b_i + w_u,i u), random fan-in `fanin` per
    neuron (no self-dup), W ~U[-1,1] rescaled to spectral radius rho, leaks a_i ~U[lo,hi],
    only a random fraction `frac_in` of neurons is input-wired (w_u ~U[-1,1]*in_scale, else 0)."""
    rng = np.random.default_rng(seed)
    rows = np.repeat(np.arange(N), fanin)
    cols = np.concatenate([rng.choice(N, size=min(fanin, N), replace=False) for _ in range(N)])
    W = sp.csr_matrix((rng.uniform(-1, 1, len(rows)), (rows, cols)), shape=(N, N))
    try:
        r = abs(spla.eigs(W, k=1, which="LM", return_eigenvectors=False, maxiter=5000,
                          tol=1e-6)[0])
    except Exception:
        r = np.max(np.abs(np.linalg.eigvals(W.toarray())))
    W = (W * (rho / max(r, 1e-12))).tocsr()
    a = rng.uniform(leak_lo, leak_hi, N)
    b = rng.uniform(-1, 1, N) * bias_scale
    w_u = rng.uniform(-1, 1, N) * in_scale * (rng.random(N) < frac_in)

    def states_fn(u):
        X = np.empty((len(u), N))
        x = np.zeros(N)
        for t in range(len(u)):
            x = (1 - a) * x + a * np.tanh(W @ x + b + w_u * u[t])
            X[t] = x
        return X

    return states_fn, 2 * N * fanin + 8 * N


def make_esn_bias(N, edges_per_node, rho, in_scale, leak, bias_scale, seed):
    """CONTROL ESN with bias and optional leak spread: x <- (1-a) x + a tanh(W x + b + w_in u).
    W: N*edges_per_node nonzeros ~U[-1,1] at random positions (edges_per_node may be fractional),
    rescaled to spectral radius rho; w_in ~U[-1,1]*in_scale (all neurons); b ~U[-1,1]*bias_scale;
    leak: a float (all neurons) or 'U' (a_i ~U[0.1, 1])."""
    rng = np.random.default_rng(seed)
    edges = min(int(round(N * edges_per_node)), N * N)
    idx = rng.choice(N * N, size=edges, replace=False)
    W = sp.csr_matrix((rng.uniform(-1, 1, edges), (idx // N, idx % N)), shape=(N, N))
    try:
        r = abs(spla.eigs(W, k=1, which="LM", return_eigenvectors=False, maxiter=5000,
                          tol=1e-6, v0=np.ones(N))[0])           # deterministic start
    except Exception:
        r = np.max(np.abs(np.linalg.eigvals(W.toarray())))
    W = (W * (rho / max(r, 1e-12))).tocsr()
    w_in = rng.uniform(-1, 1, N) * in_scale
    b = rng.uniform(-1, 1, N) * bias_scale
    a = rng.uniform(0.1, 1.0, N) if leak == "U" else np.full(N, float(leak))

    def states_fn(u):
        X = np.empty((len(u), N))
        x = np.zeros(N)
        for t in range(len(u)):
            x = (1 - a) * x + a * np.tanh(W @ x + b + w_in * u[t])
            X[t] = x
        return X

    return states_fn, 2 * edges + 8 * N
