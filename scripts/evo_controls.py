"""CONTROL only, L96 members: what makes the final genome of an ES_C run good? argv: <run path without .log> <member>. Needs <run>_score.jsonl.
Part A, same 4 test developments as evo_score.py, TEST scores:
  grown | norec: recurrent weights 0 | near: partners redrawn within 8 squares | shuffle: near + leak, bias, input rows and recurrent weights
  permuted over the HNs (keeps every number the policy set, loses where it set it).
Part B, random nets never touched by the policy, N = mean grown N: every HN reads k_in of the 5 sites around its own, partners within 1.5 sites; settings
  by random search on validation (60 draws, best 6 again on 2 other nets), then 4 fresh nets on TEST. HN model tanh or sigmoid is one of the settings."""
import json, sys, time
sys.argv = [sys.argv[0], sys.argv[1], "1"] + sys.argv[2:]
sys.path[:0] = ['.', 'scripts']
import numpy as np
import scipy.sparse as sp
import evo_score as S
from evo_devo_net.devnet import gamegene as GG, xtask as XE, chaos_game as CG
from evo_devo_net.tasks2 import chaos as H
RUN, T = sys.argv[1], sys.argv[3]
D, NS, T0 = H.TASKS[T]["din"], 60, time.time()
R = {(r["who"], r["t"], r["s"]): r for r in map(json.loads, open(RUN + "_score.jsonl"))}
SEEDS = S.TE[:4]
say = lambda *a: print(T, *a, f"| {time.time() - T0:.0f}s", flush=True)  # noqa: E731


def final():
    from evo_devo_net.genome.es import centred_ranks
    rk = np.mean([centred_ranks(np.array([R[f"p{i}", t, s]["val"] for i in range(4)])) for s in S.CH for t in S.TS], 0)
    return np.load(RUN + "_parents/it39.npy")[int(np.argmax(rk))]


def part_a():
    p, c, spec = GG.GeneSpace(S.base).resolve(final(), S.base)
    c, res = XE.member_cfg(c, T), {}
    for s in SEEDS:
        net = CG_net(c, s)
        net.develop(p, spec, H.dev_stream(T, c.T_d, CG.DEV_TEST_SEED), starts=np.arange(c.T_d) % H.EPISODE == 0)
        r, A = np.random.default_rng(s), np.flatnonzero(net.alive)
        sc = lambda: H.score(net.frozen_batch()[0], net.N, T, True)["test"]  # noqa: E731
        res.setdefault("grown", []).append(sc())
        assert abs(res["grown"][-1] - R["final", T, s]["test"]) < 1e-9, (res["grown"][-1], R["final", T, s]["test"])
        w = net.w.copy()
        net.w = np.zeros_like(w); res.setdefault("norec", []).append(sc()); net.w = w  # noqa: E702
        for i in A:
            f = np.flatnonzero(net.src[i] < net.cap)
            C = A[np.abs(net.pos[A] - net.pos[i]).max(1) <= 8]
            C = C[C != i]
            if len(f) and len(C):
                net.src[i, f] = r.choice(C, len(f), replace=len(C) < len(f))
        res.setdefault("near", []).append(sc())
        for x in (net.a, net.b, net.wu):
            x[A] = x[r.permutation(A)]
        on = net.src[A] < net.cap
        q = net.w[A]; q[on] = r.permutation(q[on]); net.w[A] = q  # noqa: E702
        res.setdefault("shuffle", []).append(sc())
        if s == SEEDS[0]:
            say("one net: N", net.N, "recurrent", int(on.sum()), "HNs with input", int(net.inp(A).sum()), "input synapses", int((net.wu[A] != 0).sum()),
                "leak q10/50/90", np.round(np.quantile(net.a[A], [.1, .5, .9]), 2), "bias", np.round(np.quantile(net.b[A], [.1, .5, .9]), 2))
    for k, v in res.items():
        say(f"A {k} TEST mean {np.mean(v):.3f} each", np.round(v, 3))


def CG_net(c, s):
    from evo_devo_net.devnet import game as G
    return G.Net(c, s)


def rnet(N, seed, z):
    r = np.random.default_rng(seed)
    site, K = np.arange(N) * D // N, 6
    ch = (site[:, None] + np.argsort(r.random((N, 5)), 1)[:, :z["k_in"]] - 2) % D
    B = sp.csr_matrix((r.uniform(-1, 1, ch.size) * z["s_in"], (np.repeat(np.arange(N), z["k_in"]), ch.ravel())), (N, D))
    h = max(K, int(1.5 * N / D))
    src = (np.arange(N)[:, None] + r.integers(1, h + 1, (N, K)) * r.choice([-1, 1], (N, K))) % N
    A = sp.csr_matrix((r.uniform(-1, 1, N * K) * z["rho"] / np.sqrt(K / 3), (np.repeat(np.arange(N), K), src.ravel())), (N, N))
    b, f = r.uniform(-1, 1, N) * z["bias"], np.tanh if z["act"] == "tanh" else lambda q: 1 / (1 + np.exp(-q))

    def make(M):
        st = [np.zeros((N, M))]

        def step(u):
            st[0] = st[0] + z["leak"] * (f(A @ st[0] + B @ u.T + b[:, None]) - st[0])
            return st[0].T
        return step
    return make


def part_b(N):
    r = np.random.default_rng(5)
    ch = lambda *v: v[r.integers(len(v))]  # noqa: E731
    zs = [dict(act=ch("tanh", "sigmoid"), k_in=ch(1, 2, 3, 5), s_in=float(np.exp(r.uniform(np.log(.05), np.log(5)))), rho=ch(0.0, .1, .3, .6, .9),
               bias=float(np.exp(r.uniform(np.log(.2), np.log(4)))), leak=ch(1.0, 1.0, .8, .5)) for _ in range(NS)]
    v = [H.score(rnet(N, 1, z), N, T, False)["val"] for z in zs]
    top = np.argsort(v)[::-1][:6]
    say("B search: best 6 on validation", np.round(np.array(v)[top], 3), "median", np.round(np.median(v), 3))
    m = [np.mean([v[i]] + [H.score(rnet(N, q, zs[i]), N, T, False)["val"] for q in (2, 3)]) for i in top]
    z = zs[top[int(np.argmax(m))]]
    x = [H.score(rnet(N, q, z), N, T, True)["test"] for q in (11, 12, 13, 14)]
    say(f"B random local, tuned, N {N}: TEST mean {np.mean(x):.3f} each", np.round(x, 3), z)


part_a()
part_b(int(np.mean([R["final", T, s]["N"] for s in SEEDS])))
say("DONE")
