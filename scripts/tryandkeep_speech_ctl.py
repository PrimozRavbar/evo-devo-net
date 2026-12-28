"""CONTROL, step 4 of the TRY-AND-KEEP speech pre-check (no learning, no pass rule): which explanation does a win allow?
Only READS a finished log of scripts/tryandkeep_speech.py (and its _rec files); writes its own log (--out).
Regrows the selected grown net (deterministic; N, E checked against the log) and scores, on TEST with the full fit, once
per draw, like the grown net:
  wperm      final weights permuted within each HN over the synapses it holds, recurrent and input apart (sources, channels,
             fan-in kept). Below grown: which synapse got which weight matters.
  inswap     random recurrent sources (own weights) + whole input vectors permuted among HNs holding the same number of
             channels, values placed on the receiver's own channels in channel order (order, signs, sum of a vector kept;
             channel identity and pairing with the cell lost). HNs with a unique count keep theirs (counted).
  inmask     the same, but the channel mask moves along (any HN with input): every vector keeps its channels, only its
             pairing with a cell (leak, bias, recurrent synapses) is lost.
Statistics lines for the grown net and its selected twins: N, E, input synapses, mean |w|, positive share, correlation of
the weights an HN holds on neighbouring channels (c, c + 1; pooled over HNs), spectral radius of the recurrent matrix.
--export-theta PATH instead: save the theta of the best-by-val check policy (step 1) for train_devnet.py --init-theta.
Usage: OMP_NUM_THREADS=1 python scripts/tryandkeep_speech_ctl.py --task gsc --check runs/trykeep/speech_gsc.log
       --out runs/trykeep/CONTROL_speech_gsc_step4.log"""
import argparse
import json
import os
import sys
import types

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tryandkeep_speech as S  # noqa: E402
from evo_devo_net.devnet import trykeep as TK  # noqa: E402

ARMS = ("wperm", "inswap", "inmask")


def read_check(path, task):
    """Units of a check log (read only)."""
    lines = open(path).read().splitlines()
    head = [x for x in lines if x.startswith("tryandkeep_speech")][0]
    want = {k: v for k, v in S.cfg_of(task).dict().items() if v != getattr(S.G.Cfg(), k)}
    got = json.loads(head.split(" cfg ")[1])
    assert {k: v for k, v in got.items() if k != "sel"} == want, "check log of another task / config"
    d = {}
    for x in lines:
        if x.startswith("DATA ") and x.endswith("}"):
            v = json.loads(x[5:])
            d[v["key"]] = v
    return d, any(x.startswith("RESULT TRY-AND-KEEP") for x in lines)


def best_policy(d):
    assert all(f"pol{p}" in d for p in range(S.N_POL)), "step 1 of the check is not finished"
    return S.best([d[f"pol{p}"] for p in range(S.N_POL)])     # validation accuracy only


def arm_net(net, arm, draw):
    """Edit the grown net in place (CONTROL). Returns (net, input-holding HNs whose vector could not move)."""
    rng = np.random.default_rng([888, ARMS.index(arm), draw])
    A, stay = np.flatnonzero(net.alive), 0
    if arm == "wperm":
        for i in A:
            for w, m in ((net.w[i], net.src[i] < net.cap), (net.wu[i], net.wu[i] != 0)):
                w[m] = rng.permutation(w[m])
        return net, 0
    for i in A:
        m = net.src[i] < net.cap
        net.src[i, m] = rng.choice(A[A != i], int(m.sum()), replace=False)
    I = A[(net.wu[A] != 0).any(1)]
    if arm == "inmask":
        net.wu[I] = net.wu[rng.permutation(I)]
        return net, 0
    k, old = (net.wu[I] != 0).sum(1), net.wu.copy()
    for c in np.unique(k):
        g = I[k == c]
        stay += len(g) == 1
        for i, j in zip(g, rng.permutation(g)):
            net.wu[i, old[i] != 0] = old[j, old[j] != 0]
    return net, int(stay)


def stats(net):
    A = np.flatnonzero(net.alive)
    m = net.src[A] < net.cap
    w, wu = net.w[A][m], net.wu[A]
    vi = wu[wu != 0]
    both = (wu[:, :-1] != 0) & (wu[:, 1:] != 0)
    a, b = wu[:, :-1][both], wu[:, 1:][both]
    W, r = np.zeros((net.cap, net.cap)), np.nonzero(m)
    W[A[r[0]], net.src[A][m]] = w
    f = lambda g, x: float(g(x)) if len(x) else float("nan")  # noqa: E731
    return dict(N=len(A), E=len(w), E_in=len(vi), absw_rec=f(lambda x: np.abs(x).mean(), w), absw_in=f(lambda x: np.abs(x).mean(), vi),
                pos_rec=f(lambda x: (x > 0).mean(), w), pos_in=f(lambda x: (x > 0).mean(), vi),
                nbr_corr_in=float(np.corrcoef(a, b)[0, 1]) if len(a) > 2 else float("nan"), nbr_pairs=len(a),
                spec_rad=float(np.abs(np.linalg.eigvals(W[np.ix_(A, A)])).max()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=TK.SPEECH)
    ap.add_argument("--check", required=True, help="finished log of tryandkeep_speech.py (read only)")
    ap.add_argument("--out", default="")
    ap.add_argument("--draws", type=int, default=5)
    ap.add_argument("--export-theta", dest="export", default="")
    a = ap.parse_args()
    d, done = read_check(a.check, a.task)
    b = best_policy(d)
    if a.export:
        np.save(a.export, S.theta(b)[0])
        print(f"theta of check policy {b} (val {d[f'pol{b}']['acc_val']:.4f}, scale {S.theta(b)[2]:g}, P "
              f"{len(S.theta(b)[0])}) -> {a.export}")
        return
    assert done and a.out and os.path.abspath(a.out) != os.path.abspath(a.check), "needs a finished check log and its own --out"
    assert d["grown_test"]["p"] == b
    log, src = S.K.Log(a.out), types.SimpleNamespace(path=a.check)
    log.say(f"CONTROL step 4 {a.task} of {a.check}: grown net = policy {b}, TEST {d['grown_test']['acc_test']:.4f} (from that "
            f"log), {a.draws} draws per arm")

    def grown():
        net = S.grow(a.task, b)
        assert (net.N, net.edges()) == (d[f"pol{b}"]["N"], d[f"pol{b}"]["E"]), "regrown net differs from the check"
        return net

    draws = sorted(int(k[14:-5]) for k in d if k.startswith("CONTROL_twin_d") and k.endswith("_test"))
    st = [("grown", log.unit("stats_grown", lambda: stats(grown())))]
    for q in draws:
        p = d[f"CONTROL_twin_d{q}_test"]["p"]
        st.append((f"twin d{q} (policy {p})", log.unit(f"CONTROL_stats_twin_d{q}", lambda: stats(
            TK.yoked(S.cfg_of(a.task), p, S.load_rec(src, a.task, p), q)))))
    for n, s in st:
        log.say(f"STATS {n}: " + " ".join(f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}" for k, v in s.items()
                                          if k not in ("key", "sec")))
    for arm in ARMS:
        def one(q):
            net, stay = arm_net(grown(), arm, q)
            return dict(N=net.N, E=net.edges(), not_moved=stay, **S.score(net, a.task, True))
        t = [log.unit(f"CONTROL_{arm}_d{q}", lambda: one(q))["acc_test"] for q in range(a.draws)]
        log.say(f"RESULT CONTROL {a.task} {arm}: TEST mean {np.mean(t):.4f} max {max(t):.4f} each "
                f"{' '.join(f'{x:.4f}' for x in t)} | grown {d['grown_test']['acc_test']:.4f}")


if __name__ == "__main__":
    main()
