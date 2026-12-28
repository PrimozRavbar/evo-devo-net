"""Scores the TRY-AND-KEEP ES screen on Waterworld (closed loop, motor HNs are the only output). No learning. Rule below:
PROPOSED, to be passed by the auditor before step b runs.
  step a  final genome of each run = best of the parents after the last iteration (<log>_parents/it<last>.npy, written by
          train_devnet.py --save-parents 1; parent 0 must equal the saved *_theta.npy) by mean return on VAL[0] fresh
          developments x VAL[1] episodes. No TEST.
  step b  READS TEST = TEST[0] fresh developments x TEST[1] fresh episodes per net, the same for every arm; refused until step
          a of every run is in this log. Start genome (scored once, shared by the runs: their gains are not independent) and
          final genome; on the final genome's own developments (CONTROL) the same net with the input zeroed, one yoked twin,
          one wperm and one layerswap net (devnet/paths.py: sources / input vectors traded only at equal depth).
  step c  paired one-sided t-tests over developments, per run and overall (overall = every run passes):
          (i)  mean(final - start) >= 15, p <= 0.05, AND mean final > +85 (the blind wobble)
          (ii) final > zeroed input, yoked, wperm and layerswap, each p <= 0.05
Refused unless every ES log ends with the last iteration and the TEST line, with the flags of the rule. The automatic TEST
line of train_devnet is informative only. Resumable: one "DATA {json}" line per unit. TEST needs an explicit --steps b.
Usage: OMP_NUM_THREADS=1 python scripts/tryandkeep_ww_score.py --steps a --start runs/trykeep/ww_start_theta.npy
       --runs runs/trykeep/ES_ww_s0.log,runs/trykeep/ES_ww_s1.log --log runs/trykeep/SCORE_ww.log      (then b,c)"""
import argparse
import dataclasses
import json
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tryandkeep_speech_ctl as T  # noqa: E402
import tryandkeep_ww as V  # noqa: E402
from tryandkeep_score import sha, ttest  # noqa: E402
from evo_devo_net.devnet import closed as C  # noqa: E402
from evo_devo_net.devnet import game as G  # noqa: E402
from evo_devo_net.devnet import trykeep as TK  # noqa: E402
from evo_devo_net.devnet.paths import layerswap  # noqa: E402
from evo_devo_net.genome.es import ep_seed  # noqa: E402

VAL, TEST = (8, 4), (10, 10)                               # (developments, episodes per net)
VAL_STREAM, TEST_STREAM = 990_014, 990_015                 # first argument of ep_seed; ES runs use --seed (0, 1)
RUN = dict(pairs=4, ga_mu=4, eval_seeds=8, iters=30, sigma=V.SIGMA, game_gene=None, scale_fit="", save_parents=1, rs_init=0)
N_VAL_ES = 2                                               # --n-val of the ES
MIN_GAIN, BLIND, ALPHA, MAX_COST, PPO = 15.0, 85.0, 0.05, 2.0, 145.6
ARMS = ("zeroed", "yoked", "wperm", "layerswap")
SEC = dict(dev=5.0, ep=0.45)                               # s per development / episode on 1 loaded core


def es_cfg():
    return dataclasses.replace(V.CFG, n_val=N_VAL_ES)


def read_run(path, start):
    """A FINISHED ES run (read only): name, seed, last parents (best first)."""
    lines = open(path).read().splitlines()
    c0 = max(i for i, x in enumerate(lines) if x.startswith("config "))
    conf, body = json.loads(lines[c0][7:]), lines[c0:]
    want = {**{k: v for k, v in es_cfg().dict().items() if k != "offer"}, **RUN}      # --offer is logged as its constants
    bad = {k: (conf[k], v) for k, v in want.items() if (tuple(conf[k]) if isinstance(v, tuple) else conf[k]) != v}
    assert not bad and conf["offer"]["M"] == V.CFG.offer, f"{path}: flags differ from the rule: {bad}"
    assert os.path.basename(conf["init_theta"]) == os.path.basename(start), f"{path}: started from {conf['init_theta']}"
    last = RUN["iters"] - 1
    f, th = path.replace(".log", f"_parents/it{last}.npy"), path.replace(".log", "_theta.npy")
    assert any(x.startswith(f"it {last} top_parent") for x in body) and any(x.startswith("TEST top parent") for x in body) \
        and os.path.exists(f) and os.path.exists(th), f"{path}: ES run not finished"
    ps = np.load(f)
    assert len(ps) == RUN["ga_mu"] and np.array_equal(ps[0], np.load(th)), f"{path}: saved parents are not those of its theta"
    return dict(name=os.path.basename(path)[:-4], seed=conf["seed"], parents=ps)


def step_a(log, runs):
    for r in runs:
        n, sds = r["name"], V.seeds(VAL_STREAM, VAL[0])
        us = [log.unit(f"a_val_{n}_p{i}", lambda: dict(theta=sha(th), **V.unit(th, sds, VAL[1]))) for i, th in
              enumerate(r["parents"])]
        assert all(u["theta"] == sha(th) for u, th in zip(us, r["parents"])), "this log scored another ES run"
        m = [float(np.mean(u["ret"])) for u in us]
        b = int(np.argmax(m))
        log.unit(f"a_final_{n}", lambda: dict(parent=b, val_mean=m, theta=[float(x) for x in r["parents"][b]]))
        for i, u in enumerate(us):
            log.say(f"step a {n} parent {i}: {V.line(u)}")
        log.say(f"step a {n}: final genome = last parent {b} (best mean return)")


def test_unit(log, runs, th, seed, k, arm=None):
    """TEST returns of one net. The only place that plays TEST episodes; refused before every step-a choice is logged."""
    logged = {json.loads(x[5:])["key"] for x in open(log.path) if x.startswith("DATA ") and x.endswith("}\n")}
    assert all(f"a_final_{r['name']}" in logged for r in runs), "TEST refused: step a is not finished for every run"
    net, out = V.grow(th, seed), {}
    q = V.S.cost(net)["learn_fwd_dev"]                      # controls: the cost of the development they come from
    if arm == "yoked":
        net = TK.yoked(net.cfg, seed, net.rec, k)
        out = dict(net.yk)
    elif arm == "wperm":
        A = np.flatnonzero(net.alive)
        out["wperm_cannot"] = int((((net.src[A] < net.cap).sum(1) < 2) & ((net.wu[A] != 0).sum(1) < 2)).sum())
        net, _ = T.arm_net(net, "wperm", k)
    elif arm == "layerswap":
        out = layerswap(net, C.motor_groups(net, 2)[0], k)
    r = V.play(net, seed, TEST[1], arm == "zeroed")
    return dict(theta=sha(th), ret=float(np.mean(r)), each=r, learn_fwd_dev=q, **T.stats(net), **V.paths(net), **out)


def step_b(log, runs, start):
    assert all(f"a_final_{r['name']}" in log.d for r in runs), "TEST refused: step a is not finished for every run"
    fin = {r["name"]: np.array(log.d[f"a_final_{r['name']}"]["theta"]) for r in runs}
    for k, s in enumerate(V.seeds(TEST_STREAM, TEST[0])):
        todo = [(f"b_start_k{k}", start, None)]
        for n, th in fin.items():
            todo += [(f"b_{n}_final_k{k}", th, None)] + [(f"CONTROL_b_{n}_{a}_k{k}", th, a) for a in ARMS]
        for key, th, arm in todo:
            u = log.unit(key, lambda: test_unit(log, runs, th, s, k, arm))
            assert u["theta"] == sha(th), f"{key}: this log scored another genome"


def step_c(log, runs):
    K = TEST[0]
    pre = ["b_start"] + [x for r in runs for x in [f"b_{r['name']}_final"] + [f"CONTROL_b_{r['name']}_{a}" for a in ARMS]]
    assert all(f"{x}_k{k}" in log.d for x in pre for k in range(K)), "step c needs step b finished"

    def get(x, f="ret"):
        return [log.d[f"{x}_k{k}"][f] for k in range(K)]

    def show(x):
        v, d = get(x), get(x, "io_depth")
        return (f"mean {np.mean(v):+.2f} sd {np.std(v, ddof=1):.2f} each {' '.join(f'{q:.1f}' for q in v)} | N "
                f"{np.mean(get(x, 'N')):.0f} E {np.mean(get(x, 'E')):.0f} motors reached {sum(get(x, 'reached'))}/"
                f"{sum(get(x, 'motors'))} depth {np.nanmean(d) if np.isfinite(d).any() else float('nan'):.2f} ch/motor "
                f"{np.mean(get(x, 'ch_per_motor')):.1f}")
    st, one, two = get("b_start"), [], []
    log.say(f"TEST start genome (scored once, shared by all runs): {show('b_start')}")
    for r in runs:
        n = r["name"]
        f = get(f"b_{n}_final")
        log.say(f"TEST {n} final genome: {show(f'b_{n}_final')}")
        g, p = ttest(f, st)
        ok = (g >= MIN_GAIN, p <= ALPHA, float(np.mean(f)) > BLIND)
        one.append(all(ok))
        log.say(f"RESULT {n} (i) final - start {g:+.2f} (>= {MIN_GAIN:g}: {ok[0]}) one-sided paired p {p:.4f} (<= {ALPHA}: "
                f"{ok[1]}) mean final {np.mean(f):+.2f} (> +{BLIND:g}: {ok[2]}) -> {'PASS' if one[-1] else 'FAIL'}")
        w = []
        for a in ARMS:
            x = f"CONTROL_b_{n}_{a}"
            g, p = ttest(f, get(x))
            w.append(p <= ALPHA)
            log.say(f"CONTROL {n} {a}: {show(x)} | final - {a} {g:+.2f} p {p:.4f} -> beaten: {w[-1]}")
        two.append(all(w))
        same = sum(log.d[f"b_{n}_final_k{k}"]["each"] == log.d[f"CONTROL_b_{n}_zeroed_k{k}"]["each"] for k in range(K))
        log.say(f"INFO {n}: {same}/{K} nets return exactly the same with the input zeroed | layerswap left "
                f"{sum(get(f'CONTROL_b_{n}_layerswap', 'ls_edges_same'))}/{sum(get(f'CONTROL_b_{n}_layerswap', 'E'))} synapses and "
                f"{sum(get(f'CONTROL_b_{n}_layerswap', 'ls_vec_same'))}/{sum(get(f'CONTROL_b_{n}_layerswap', 'ls_vec'))} input "
                "vectors unchanged")
        log.say(f"RESULT {n} (ii) final above zeroed input, yoked, wperm and layerswap -> {'PASS' if two[-1] else 'FAIL'}")
    q = [v for x in pre if not x.startswith("CONTROL") for v in get(x, "learn_fwd_dev")]
    log.say(f"COST learn/fwd_dev over the {len(q)} start / final nets: mean {np.mean(q):.3f} max {max(q):.3f} (< {MAX_COST:g}: "
            f"{'OK' if max(q) < MAX_COST else 'FAIL'})")
    log.say(f"RESULT OVERALL (i) in every run: {'PASS' if all(one) else 'FAIL'} ({sum(one)}/{len(one)}) | runs share the start "
            "scores")
    log.say(f"RESULT OVERALL (ii) in every run: {'PASS' if all(two) else 'FAIL'} ({sum(two)}/{len(two)})")
    log.say(f"REFS waterworld return (other episodes): zero thrust +21.3, blind wobble ~+{BLIND:g}, PPO GRU64 60 min +{PPO}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True, help="comma-separated logs of the finished ES runs (read only)")
    ap.add_argument("--start", required=True, help="start genome (*_theta.npy)")
    ap.add_argument("--steps", default="a", help="a | b (reads TEST) | c")
    ap.add_argument("--log", required=True)
    a = ap.parse_args()
    files, st = a.runs.split(","), a.steps.split(",")
    assert os.path.abspath(a.log) not in map(os.path.abspath, files) and set(st) <= set("abc")
    start = np.load(a.start).astype(np.float64)
    runs = [read_run(p, a.start) for p in files]
    assert len({r["name"] for r in runs}) == len(runs) == len({r["seed"] for r in runs}), "ES runs must differ"
    es = {ep_seed(r["seed"], i, 1000 + k) for r in runs for i in range(RUN["iters"]) for k in range(RUN["eval_seeds"])}
    es |= set(V.seeds(V.SEL_STREAM, V.SEL[0]) + V.seeds(V.NOISE_STREAM, V.NOISE[0]) + V.seeds(V.SIGHT_STREAM, V.SIGHT[0]))
    fresh = V.seeds(VAL_STREAM, VAL[0]) + V.seeds(TEST_STREAM, TEST[0])
    env = [x for s in fresh for x in G.data_seeds(s)]       # development and scoring env seeds
    used = {x for s in es for x in G.data_seeds(s)} | {C.CLOSED_DEV_TEST_SEED, C.CLOSED_TEST_SEED}
    assert len(set(fresh)) == len(fresh) and len(set(env)) == len(env) and not es & set(fresh) and not used & set(env), \
        "seeds are not fresh"
    log = V.S.K.Log(a.log)
    tag = json.dumps(dict(runs=[r["name"] for r in runs], start=sha(start), val=[VAL_STREAM, *VAL], test=[TEST_STREAM, *TEST]))
    old = [x for x in open(a.log) if x.startswith("tryandkeep_ww_score")]
    assert not old or old[0].split(" cfg ")[1].strip() == tag, "log of other runs / genomes"
    log.say(f"tryandkeep_ww_score steps {a.steps} cfg {tag}")
    na = RUN["ga_mu"] * len(runs) - sum(k.startswith("a_val") for k in log.d)
    nb = TEST[0] * (1 + len(runs) * (1 + len(ARMS))) - sum(k.startswith(("b_", "CONTROL_b_")) for k in log.d)
    log.say(f"estimate on 1 core: step a {na} units left, {na * VAL[0] * (SEC['dev'] + 2 * VAL[1] * SEC['ep']) / 60:.0f} min | step "
            f"b {nb} units left, {nb * (SEC['dev'] + TEST[1] * SEC['ep']) / 60:.0f} min")
    if "a" in st:
        step_a(log, runs)
    if "b" in st:
        step_b(log, runs, start)
    if "c" in st:
        step_c(log, runs)


if __name__ == "__main__":
    main()
