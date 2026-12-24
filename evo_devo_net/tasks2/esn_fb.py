"""CONTROL nets for the free-run harness (freerun.py): random leaky-tanh ESN whose input is the
fed-back output, and the same with random per-edge delays 1..D. Not the system.

x(t) = (1-a) x(t-1) + a tanh(sum_j W_ij x_j(t-d_ij) + w_in,i u(t) + b_i)
W: `fanin` random presynaptic partners per neuron (no duplicates), U[-1,1], rescaled so the
undelayed matrix has spectral radius rho; w_in ~U[-1,1]*in_scale; b ~U[-1,1]*bias.
d_ij = 1 for the plain ESN; ~U{1..dmax} for the random-delay ESN.
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


def _spectral_radius(W):
    try:
        return abs(spla.eigs(W, k=1, which="LM", return_eigenvectors=False, maxiter=20000,
                             tol=1e-6)[0])
    except Exception:
        return np.max(np.abs(np.linalg.eigvals(W.toarray())))


def make_esn_fb(N, rho, leak, in_scale, bias=0.0, fanin=10, dmax=1, seed=0):
    """Returns (make_states_fn, fwd_flops_per_step)."""
    rng = np.random.default_rng(seed)
    k = min(fanin, N)
    rows = np.repeat(np.arange(N), k)
    cols = np.concatenate([rng.choice(N, size=k, replace=False) for _ in range(N)])
    vals = rng.uniform(-1, 1, len(rows))
    W = sp.csr_matrix((vals, (rows, cols)), shape=(N, N))
    s = rho / max(_spectral_radius(W), 1e-12)
    vals = vals * s
    w_in = rng.uniform(-1, 1, N) * in_scale
    b = rng.uniform(-1, 1, N) * bias
    d = rng.integers(1, dmax + 1, len(rows)) if dmax > 1 else np.ones(len(rows), int)
    # W_d^T for right-multiplying batch states (B x N) @ W_d^T
    Wt = [sp.csr_matrix((vals[d == q], (cols[d == q], rows[d == q])), shape=(N, N))
          for q in range(1, dmax + 1)]

    def make_states_fn(B):
        hist = np.zeros((dmax, B, N))   # hist[(t-q) % dmax] = x(t-q)
        st = {"t": 0}

        def step(u):
            t = st["t"]
            pre = np.outer(u, w_in) + b
            for q in range(1, dmax + 1):
                pre += hist[(t - q) % dmax] @ Wt[q - 1]
            x = (1 - leak) * hist[(t - 1) % dmax] + leak * np.tanh(pre)
            hist[t % dmax] = x
            st["t"] = t + 1
            return x

        return step

    flops = 2 * len(rows) + 2 * N + 6 * N
    return make_states_fn, flops
