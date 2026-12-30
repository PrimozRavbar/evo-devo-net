"""CONTROL only, random nets, no policy: does Lorenz-96 need memory when the net sees and predicts only every k-th site (argv 1: k; argv 2: N)?
Family and search as part B of scripts/evo_controls.py (local inputs / partners), 40 draws per arm, 40 sites, F 8, ES protocol for the search:
 arm memory: any rho, leak | arm none: rho 0, leak 1 (state = function of the present input). Best on validation, then 2 fresh nets on TEST.
 arm chains (hand-built, shows whether STRUCTURE can pay at the same N): per site a chain of L HNs passing the input on, each HN one step later;
 all other HNs read 2-6 chain HNs of sites within +/-2, no other recurrence."""
import sys, time
K_, N, T, T0 = int(sys.argv[1]), int(sys.argv[2]), "l96_40_8", time.time()
sys.path[:0] = ['.']
import numpy as np
import scipy.sparse as sp
from evo_devo_net.tasks2 import chaos as H
full = H.data(T)
part = (full[0][:, ::K_], full[1][..., ::K_], full[2][..., ::K_])
H.data = lambda t: part
D = part[0].shape[1]


def rnet(N, seed, z):
    r = np.random.default_rng(seed)
    site, K = np.arange(N) * D // N, 6
    ch = (site[:, None] + np.argsort(r.random((N, 5)), 1)[:, :z["k_in"]] - 2) % D
    B = sp.csr_matrix((r.uniform(-1, 1, ch.size) * z["s_in"], (np.repeat(np.arange(N), z["k_in"]), ch.ravel())), (N, D))
    h = max(K, int(1.5 * N / D))
    src = (np.arange(N)[:, None] + r.integers(1, h + 1, (N, K)) * r.choice([-1, 1], (N, K))) % N
    A = sp.csr_matrix((r.uniform(-1, 1, N * K) * z["rho"] / np.sqrt(K / 3), (np.repeat(np.arange(N), K), src.ravel())), (N, N))
    b = r.uniform(-1, 1, N) * z["bias"]

    def make(M):
        st = [np.zeros((N, M))]

        def step(u):
            st[0] = st[0] + z["leak"] * (np.tanh(A @ st[0] + B @ u.T + b[:, None]) - st[0])
            return st[0].T
        return step
    return make


def cnet(N, seed, z):
    r, L = np.random.default_rng(seed), z["L"]
    n0, g = D * L, z["g"]                                     # chain HN (site d, delay l) = d * L + l
    d, l = np.arange(n0) // L, np.arange(n0) % L
    m = N - n0
    site = np.arange(m) * D // m
    c = ((site[:, None] + r.integers(-2, 3, (m, z["k"]))) % D) * L + r.integers(0, L, (m, z["k"]))
    rows, cols = np.r_[np.flatnonzero(l > 0), n0 + np.repeat(np.arange(m), z["k"])], np.r_[np.flatnonzero(l > 0) - 1, c.ravel()]
    A = sp.csr_matrix((np.r_[np.ones(D * (L - 1)), r.uniform(-1, 1, c.size) * z["s_in"] / g], (rows, cols)), (N, N))
    B = sp.csr_matrix((np.full(D, g), (np.arange(D) * L, np.arange(D))), (N, D))
    b = np.r_[np.zeros(n0), r.uniform(-1, 1, m) * z["bias"]]

    def make(M):
        st = [np.zeros((N, M))]

        def step(u):
            st[0] = np.tanh(A @ st[0] + B @ u.T + b[:, None])
            return st[0].T
        return step
    return make


for arm in sys.argv[3].split(",") if len(sys.argv) > 3 else ("memory", "none"):
    r = np.random.default_rng(5)
    ch = lambda *v: v[r.integers(len(v))]  # noqa: E731
    lu = lambda a, b: float(np.exp(r.uniform(np.log(a), np.log(b))))  # noqa: E731
    zs = [dict(k_in=ch(1, 2, 3, 5), s_in=lu(.05, 3), rho=ch(.2, .5, .8, 1.1, 1.4), leak=ch(1., .7, .4, .2), bias=lu(.2, 3)) for _ in range(40)]
    if arm == "none":
        zs = [{**z, "rho": 0.0, "leak": 1.0} for z in zs]
    if arm == "chains":
        zs = [dict(L=ch(3, 5, 8, 12), g=ch(.02, .1), k=ch(2, 3, 4, 6), s_in=lu(.05, 3), bias=lu(.2, 3)) for _ in range(40)]
        zs = [z for z in zs if D * z["L"] < N]
    net = cnet if arm == "chains" else rnet
    v = [H.score(net(N, 1, z), N, T, False)["val"] for z in zs]
    z = zs[int(np.argmax(v))]
    x = [H.score(net(N, q, z), N, T, True)["test"] for q in (11, 12)]
    print(f"every {K_} N {N} {arm}: val best {max(v):.3f} median {np.median(v):.3f} TEST {np.round(x, 3)} time units", z, f"| {time.time() - T0:.0f}s", flush=True)
