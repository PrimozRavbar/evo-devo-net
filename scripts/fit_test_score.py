"""Scores the FIT SIZE TEST exactly as written in docs/game_try_and_keep.md (VALIDATION clips only, TEST not read).
Genomes: the start (final genome of ES_gsc_long_s2) and the top parent of every ES_gsc_fit{A,B}_s{seed} run. Each is grown with the
same --nets fresh net seeds; readout fitted on 8000 clips. A - B and A - start are tested over ES SEEDS (paired, one-sided).
CONTROL beside it: sparse random nets with A's own counts, best of 3 settings by mean.
Usage: OMP_NUM_THREADS=1 python scripts/fit_test_score.py --seeds 4,5,6,7 --out runs/trykeep/SCORE_gsc_fit.log"""
import argparse
import copy
import json
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sparse_random_control as C  # noqa: E402
import tryandkeep_score as Q  # noqa: E402
from evo_devo_net.devnet import game as G  # noqa: E402

STREAM, FIT, N_VAL, GAIN, ALPHA = 63000, 8000, 3000, 0.02, 0.05       # net seeds used nowhere else


def finished(log):
    lines = open(log).read().splitlines()
    conf = json.loads([x for x in lines if x.startswith("config ")][0][7:])
    return {**G.Cfg().dict(), "look_arm": "", "init_parents": "", "max_learn": 0.0, **conf}, any(x.startswith("TEST top parent") for x in lines)


def verdict(a, b, s):
    """a, b: run means per seed; s: start mean. PASS needs both gains >= GAIN, each p <= ALPHA over seeds."""
    gb, pb = Q.ttest(a, b)
    gs, ps = Q.ttest(a, [s] * len(a))
    return gb, pb, gs, ps, bool(gb >= GAIN and gs >= GAIN and pb <= ALPHA and ps <= ALPHA)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", default="4,5,6,7")
    p.add_argument("--dir", default="runs/trykeep")
    p.add_argument("--nets", type=int, default=10)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    seeds, start = [int(x) for x in a.seeds.split(",")], f"{a.dir}/ES_gsc_long_s2_theta.npy"
    gen, bill, ref = {"start": np.load(start)}, {}, finished(f"{a.dir}/ES_gsc_long_s2.log")[0]
    free = ("sq_fit", "sq_val", "seed", "iters", "log", "init_theta", "init_theta_src")       # may differ from ES_gsc_long
    for s in seeds:
        cf = {}
        for arm, fit in (("A", 8000), ("B", 600)):
            lg = f"{a.dir}/ES_gsc_fit{arm}_s{s}.log"
            c, done = finished(lg)
            assert done, f"{lg}: not finished"
            assert (c["sq_fit"], c["sq_val"], c["seed"], c["iters"]) == (fit, 1000, s, 40), lg
            assert os.path.samefile(c["init_theta"], start), f"{lg}: other start genome"
            bad = {k for k in set(c) | set(ref) if k not in free and c.get(k) != ref.get(k)}
            assert not bad, f"{lg}: differs from ES_gsc_long in {bad}"
            z = np.load(lg.replace(".log", "_ckpt.npz"))
            bill[f"{arm}{s}"] = [float(z[k]) for k in ("cum_fwd", "cum_learn", "cum_readout", "cum_eps")]
            cf[arm] = {k: v for k, v in c.items() if k not in ("sq_fit", "log")}
            gen[f"{arm}{s}"] = np.load(lg.replace(".log", "_theta.npy"))
        assert cf["A"] == cf["B"], f"seed {s}: the arms differ in more than sq_fit"
    d = {}
    if os.path.exists(a.out):
        for x in open(a.out):
            if x.startswith("DATA ") and x.endswith("}\n"):
                v = json.loads(x[5:])
                d[v["key"]] = v
    f = open(a.out, "a")

    def say(x):
        print(x, flush=True)
        f.write(x + "\n")
        f.flush()

    def ev(net, s):
        net.frozen_flag = True
        q, _ = G.shd_query(net)
        return C.SH.evaluate_ds(C.M, q, G.data_seeds(s)[1], False, n_fit=FIT, n_val=N_VAL)["acc_val"]
    say(f"fit_test_score seeds {seeds} nets {a.nets} fit {FIT} n_val {N_VAL} | validation only")
    for n, th in gen.items():
        for k in range(a.nets):
            key = f"{n}_k{k}"
            if key in d:
                assert d[key]["theta"] == Q.sha(th), f"{key}: other genome in this log"
                continue
            net = Q.grow(np.asarray(th, np.float64), STREAM + k)
            v = dict(key=key, theta=Q.sha(th), acc=ev(copy.deepcopy(net), STREAM + k), N=net.N, E=net.edges(),
                     learn_fwd_dev=Q.S.cost(net)["learn_fwd_dev"])
            if n[0] == "A":
                v["CONTROL_sparse"] = [ev(C.randomise(copy.deepcopy(net), c, 200 + k), STREAM + k) for c in C.CFGS]
            d[key] = v
            say("DATA " + json.dumps(v))
    m = {n: float(np.mean([d[f"{n}_k{k}"]["acc"] for k in range(a.nets)])) for n in gen}
    for n in gen:
        r = [d[f"{n}_k{k}"] for k in range(a.nets)]
        x = f" | CONTROL sparse {np.mean([v['CONTROL_sparse'] for v in r], 0).max():.4f}" if n[0] == "A" else ""
        say(f"  {n}: {m[n]:.4f} sd {np.std([v['acc'] for v in r], ddof=1):.4f} N {np.mean([v['N'] for v in r]):.0f} E "
            f"{np.mean([v['E'] for v in r]):.0f} learn/fwd_dev max {max(v['learn_fwd_dev'] for v in r):.3f}{x}")
    for n, (fw, le, ro, ep) in bill.items():
        say(f"  BILL {n}: total ES ops {fw + le + ro:.3e} over {ep:.0f} evaluations (forward incl. development {fw:.2e}, learning in "
            f"development {le:.2e}, ridge {ro:.2e}; up to the last checkpoint) | GRU BPTT training 8.9e12")
    gb, pb, gs, ps, ok = verdict([m[f"A{s}"] for s in seeds], [m[f"B{s}"] for s in seeds], m["start"])
    say(f"RESULT FIT SIZE TEST (validation gain): A - B {gb:+.4f} p {pb:.4f} | A - start {gs:+.4f} p {ps:.4f} | n {len(seeds)} seeds -> "
        f"{'PASS' if ok else 'FAIL'} (gains >= {GAIN}, p <= {ALPHA}); same iterations, NOT the same cost")


if __name__ == "__main__":
    main()
