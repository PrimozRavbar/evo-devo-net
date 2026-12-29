"""Scores the TRY-AND-KEEP ES screen on Waterworld (closed loop, motor HNs are the only output) by the rule of
docs/ww_tryandkeep_screen.md. No learning. Needs an auditor PASS before step b runs.
  step a  final genome of each run = best of the parents after the last iteration (<log>_parents/it<last>.npy, written by
          train_devnet.py --save-parents 1; parent 0 must equal the saved *_theta.npy) by mean return on VAL[0] fresh
          developments x VAL[1] episodes. No TEST.
  step b  READS TEST = TEST[0] fresh developments x TEST[1] fresh episodes per net, the same for every arm; refused until step
          a of every run is in this log. Start genome (scored once, shared by the runs: their gains are not independent) and
          final genome. CONTROL:
          blind_ref  the known input-blind net of --blind (grown once, as scripts/closed_twins.py does), same episodes
          and on the final genome's own developments
          zeroed     the same net, input zeroed
          replayed   the same net in the real environment, but in episode e it gets, step by step, the sensor input recorded
                     while that very net played (normally) episode e + 1 (the last one gets the first) of the same TEST set.
                     Every Waterworld episode has the same fixed length, so input step t of the donor is shown at step t: no
                     padding, cutting, looping or shift. A length mismatch stops the script.
          yoked, wperm, layerswap (devnet/paths.py: sources / input vectors traded only at equal depth)
  step c  over developments, per run and overall (overall = every run passes):
          (i)  mean(final - start) >= 15 with paired one-sided p <= 0.05, AND final above floor = max(85, mean blind_ref) by a
               one-sided one-sample t-test, p <= 0.05
          (ii) final > zeroed, replayed, yoked, wperm and layerswap, each paired one-sided p <= 0.05
          layerswap: share of the synapses on input -> motor paths (recurrent + input) that did not move; mean over nets above
          0.5 is printed as 'uninformative' (then "not beaten" says nothing). It does not change the verdict.
          COST: every scored net with learn/fwd_dev >= 2 is named (step a included); any -> COST FAIL beside every verdict.
Refused unless every ES log ends with the last iteration and the TEST line, with the flags of the rule. The automatic TEST
line of train_devnet is informative only. Resumable: one "DATA {json}" line per unit. TEST needs an explicit --steps b.
Usage: OMP_NUM_THREADS=1 python scripts/tryandkeep_ww_score.py --steps a --start runs/trykeep/ww_start_theta.npy
       --runs runs/trykeep/ES_ww_s0.log,runs/trykeep/ES_ww_s1.log --blind runs/closed/ww_gg_screen_s1.log
       --log runs/trykeep/SCORE_ww.log      (then b,c)"""
import argparse
import copy
import dataclasses
import json
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import closed_twins as CT  # noqa: E402
import tryandkeep_speech_ctl as T  # noqa: E402
import tryandkeep_ww as V  # noqa: E402
import tryandkeep_score as TS  # noqa: E402
from tryandkeep_score import logged_gene, logged_range, no_twin, sha, ttest  # noqa: E402
from evo_devo_net.devnet import closed as C  # noqa: E402
from evo_devo_net.devnet import game as G  # noqa: E402
from evo_devo_net.devnet import reach as RG  # noqa: E402
from evo_devo_net.devnet import trykeep as TK  # noqa: E402
from evo_devo_net.devnet.paths import depths, edges, layerswap  # noqa: E402
from evo_devo_net.genome.es import ep_seed  # noqa: E402

VAL, TEST = (8, 4), (20, 5)                                # (developments, episodes per net)
VAL_STREAM, TEST_STREAM = 990_014, 990_015                 # first argument of ep_seed; ES runs use --seed (0, 1)
RUN = dict(pairs=4, ga_mu=4, eval_seeds=8, iters=30, sigma=V.SIGMA, game_gene=None, scale_fit="", save_parents=1)
N_VAL_ES = 2                                               # --n-val of the ES
MIN_GAIN, BLIND, ALPHA, MAX_COST, PPO = 15.0, 85.0, 0.05, 2.0, 145.6
ARMS = ("zeroed", "replayed", "yoked", "wperm", "layerswap")
MAX_STUCK = 0.5                                            # layerswap: above this mean share it is uninformative
SEC = dict(dev=5.0, ep=0.45)                               # s per development / episode on 1 loaded core


RANGE_ARM = "yoked_reach"                                  # --offer-range runs only: yoked twin with the reaches shuffled among HNs


def arms():
    return ARMS + ((RANGE_ARM,) if V.CFG.offer_range or V.GENE is not None else ())


def es_cfg():
    return dataclasses.replace(V.CFG, n_val=N_VAL_ES)


def read_run(path, start):
    """A FINISHED ES run (read only): name, seed, last parents (best first)."""
    lines = open(path).read().splitlines()
    c0 = max(i for i, x in enumerate(lines) if x.startswith("config "))
    conf, body = {**G.Cfg().dict(), **json.loads(lines[c0][7:])}, lines[c0:]    # a field newer than the log = its default
    want = {**{k: v for k, v in es_cfg().dict().items() if k != "offer"}, **RUN,
            **({"game_gene": conf["game_gene"]} if V.GENE is not None else {})}      # --offer is logged as its constants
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
        log.say(f"step a {n}: final genome = last parent {b} (best mean return) | {cost_flag(log)[0]}")


def cost_flag(log):
    """(flag, text): every net developed and scored so far with learn/fwd_dev >= MAX_COST, by unit and development. The
    CONTROL edits of a final net share that net's development and are not listed twice."""
    bad, n = [], 0
    for key, u in log.d.items():
        if "learn_fwd_dev" not in u or key.startswith("CONTROL_b_"):
            continue
        q = u["learn_fwd_dev"]
        for i, v in enumerate(q if isinstance(q, list) else [q]):
            n += 1
            if not v < MAX_COST:
                bad.append(f"{key}{f' development {i}' if isinstance(q, list) else ''} ({v:.3f})")
    return (f"COST FAIL ({len(bad)}/{n} nets with learn/fwd_dev >= {MAX_COST:g})" if bad else f"COST OK ({n} nets)"), bad


class Rec(V.W.Env):
    """The real environment; keeps the inputs of every episode."""
    def __init__(self, seed):
        super().__init__(seed)
        self.eps = []

    def reset(self):
        self.U = []
        self.eps.append(self.U)
        return super().reset()


class Replay(V.W.Env):
    """The real environment and rewards, but the net sees tape[e][t] at step t of episode e."""
    def __init__(self, seed, tape):
        super().__init__(seed)
        self.tape, self.e_, self.t = tape, -1, 0

    def reset(self):
        self.e.reset()
        self.e_, self.t = self.e_ + 1, 0
        return self.tape[self.e_][0]

    def step(self, y):
        _, r, d = self.e.step(y)
        self.t += 1
        assert self.t < len(self.tape[self.e_]) and d == (self.t == len(self.tape[self.e_]) - 1), "episode lengths differ"
        return self.tape[self.e_][self.t], r, d


def replayed(net, seed, n):
    """(returns with the input of the next episode, returns of the recording = the normal ones)."""
    net.frozen_flag = True
    s = G.data_seeds(seed)[1]
    env = Rec(s)
    r0 = C.live(net, env, 0, n, 2)[0]
    assert n >= 2 and len(env.eps) == n
    r = C.live(net, Replay(s, env.eps[1:] + env.eps[:1]), 0, n, 2)[0]
    return [float(x) for x in r], [float(x) for x in r0]


def stuck_share(net, src0, wu0, d_in, d_out):
    """After an edit of the net: synapses on input -> motor paths of the ORIGINAL net (src0, wu0, its depths) that did not
    move. Recurrent j -> i is on a path if j is reached from the input and i reaches a motor; an input synapse of i if i
    reaches a motor. No such synapse: share 1 (nothing on a path could move)."""
    i, s = np.nonzero(net.alive[:, None] & (src0 < net.cap))
    on = np.isfinite(d_in[src0[i, s]]) & np.isfinite(d_out[i])
    rec, rec_same = int(on.sum()), int((on & (net.src[i, s] == src0[i, s])).sum())
    k = np.where(net.alive & np.isfinite(d_out), (wu0 != 0).sum(1), 0)
    inp, inp_same = int(k.sum()), int(k[(net.wu == wu0).all(1)].sum())
    return dict(path_rec=rec, path_rec_same=rec_same, path_in=inp, path_in_same=inp_same,
                stuck=(rec_same + inp_same) / (rec + inp) if rec + inp else 1.0)


def refuse_test(log, runs):
    logged = {json.loads(x[5:])["key"] for x in open(log.path) if x.startswith("DATA ") and x.endswith("}\n")}
    assert all(f"a_final_{r['name']}" in logged for r in runs), "TEST refused: step a is not finished for every run"


def blind_unit(log, runs, ref, seed):
    """TEST returns of the blind reference net (CONTROL)."""
    refuse_test(log, runs)
    if "net" not in ref:
        ref["net"] = CT.grow(ref["log"])[0]
        assert not ref["net"].cfg.lifelong and ref["net"].cfg.task == "waterworld"
        k = ref["net"].cnt                                  # read before the net plays (playing adds forward flops)
        ref["cost"] = (k["obs"] + k["pol"]) / k["fwd"]
    net = copy.deepcopy(ref["net"])
    r = V.play(net, seed, TEST[1])
    return dict(theta=ref["sha"], ret=float(np.mean(r)), each=r, N=net.N, E=net.edges(), learn_fwd_dev=ref["cost"])


def test_unit(log, runs, th, seed, k, arm=None):
    """TEST returns of one net. TEST episodes are played only here and in blind_unit; refused before every step-a choice is
    logged."""
    refuse_test(log, runs)
    net, out = V.grow(th, seed), {}
    q = V.S.cost(net)["learn_fwd_dev"]                      # controls: the cost of the development they come from
    if net.rg:
        out.update(RG.spread(net.rec, net.cfg.K))
    if arm and no_twin(net.cfg, arm):                       # --game-gene: the evolved game has no such twin -> never "beaten"
        return dict(theta=sha(th), ret=float("nan"), each=[], learn_fwd_dev=q, no_twin=True, **T.stats(net), **V.paths(net), **out)
    if arm in ("yoked", RANGE_ARM):
        net = TK.yoked(net.cfg, seed, net.rec, k, shuffle=arm == RANGE_ARM)
        out.update(net.yk)
    elif arm == "wperm":
        A = np.flatnonzero(net.alive)
        out["wperm_cannot"] = int((((net.src[A] < net.cap).sum(1) < 2) & ((net.wu[A] != 0).sum(1) < 2)).sum())
        net, _ = T.arm_net(net, "wperm", k)
    elif arm == "layerswap":
        m = C.motor_groups(net, 2)[0]
        old = net.src.copy(), net.wu.copy(), *depths(net, m)
        out = layerswap(net, m, k)
        out.update(stuck_share(net, *old))
    if arm == "replayed":
        r, out["recorded"] = replayed(net, seed, TEST[1])
    else:
        r = V.play(net, seed, TEST[1], arm == "zeroed")
    return dict(theta=sha(th), ret=float(np.mean(r)), each=r, learn_fwd_dev=q, **T.stats(net), **V.paths(net), **out)


def step_b(log, runs, start, ref):
    assert all(f"a_final_{r['name']}" in log.d for r in runs), "TEST refused: step a is not finished for every run"
    fin = {r["name"]: np.array(log.d[f"a_final_{r['name']}"]["theta"]) for r in runs}
    for k, s in enumerate(V.seeds(TEST_STREAM, TEST[0])):
        u = log.unit(f"CONTROL_blind_ref_k{k}", lambda: blind_unit(log, runs, ref, s))
        assert u["theta"] == ref["sha"], "this log scored another blind reference"
        todo = [(f"b_start_k{k}", start, None)]
        for n, th in fin.items():
            todo += [(f"b_{n}_final_k{k}", th, None)] + [(f"CONTROL_b_{n}_{a}_k{k}", th, a) for a in arms()]
        for key, th, arm in todo:
            u = log.unit(key, lambda: test_unit(log, runs, th, s, k, arm))
            assert u["theta"] == sha(th), f"{key}: this log scored another genome"
            if arm == "replayed":
                f = log.d[key.replace("CONTROL_", "").replace("_replayed_", "_final_")]
                assert u["recorded"] == f["each"], f"{key}: the recording is not the final net's own play"


def step_c(log, runs):
    K = TEST[0]
    pre = ["CONTROL_blind_ref", "b_start"] + [x for r in runs for x in [f"b_{r['name']}_final"] +
                                              [f"CONTROL_b_{r['name']}_{a}" for a in arms()]]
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
    cost, bad = cost_flag(log)
    br = get("CONTROL_blind_ref")
    floor = max(BLIND, float(np.mean(br)))
    log.say(f"CONTROL blind reference net on the same TEST episodes: mean {np.mean(br):+.2f} sd {np.std(br, ddof=1):.2f} each "
            f"{' '.join(f'{q:.1f}' for q in br)} -> floor max({BLIND:g}, mean) = {floor:.2f}")
    log.say(f"TEST start genome (scored once, shared by all runs): {show('b_start')}")
    for r in runs:
        n = r["name"]
        f = get(f"b_{n}_final")
        log.say(f"TEST {n} final genome: {show(f'b_{n}_final')}")
        g, p = ttest(f, st)
        h, ph = ttest(f, [floor] * K)
        ok = (g >= MIN_GAIN, p <= ALPHA, ph <= ALPHA)
        one.append(all(ok))
        log.say(f"RESULT {n} (i) final - start {g:+.2f} (>= {MIN_GAIN:g}: {ok[0]}) one-sided paired p {p:.4f} (<= {ALPHA}: "
                f"{ok[1]}) | final - floor {h:+.2f} one-sided one-sample p {ph:.4f} (<= {ALPHA}: {ok[2]}) -> "
                f"{'PASS' if one[-1] else 'FAIL'} | {cost}")
        w = []
        for a in ARMS:
            x = f"CONTROL_b_{n}_{a}"
            g, p = ttest(f, get(x))
            w.append(p <= ALPHA)
            log.say(f"CONTROL {n} {a}: {show(x)} | final - {a} {g:+.2f} p {p:.4f} -> beaten: {w[-1]}")
        two.append(all(w))
        if RANGE_ARM in arms():
            y, z = get(f"CONTROL_b_{n}_yoked"), get(f"CONTROL_b_{n}_{RANGE_ARM}")
            log.say("CONTROL {} {} (not part of the rule): {} | yoked - {} {:+.4f} p {:.4f} (does each HN's OWN reach matter)".format(
                n, RANGE_ARM, show(f"CONTROL_b_{n}_{RANGE_ARM}"), RANGE_ARM, *ttest(y, z)))
            log.say(f"INFO {n}: " + TS.reach_line(log, n, K, arms()))
        else:
            log.say(f"INFO {n}: {TS.repairs(log, n, K, arms())}")
        if V.GENE is not None:
            from evo_devo_net.devnet import gamegene as GGM
            c = V.GENE.resolve(np.array(log.d[f"a_final_{n}"]["theta"]), V.CFG)[1]
            log.say(f"INFO {n}: decoded game [{GGM.short(c)}]" + (" | it has no yoked twin: (ii) cannot pass" if no_twin(c, "yoked") else ""))
        same = sum(log.d[f"b_{n}_final_k{k}"]["each"] == log.d[f"CONTROL_b_{n}_zeroed_k{k}"]["each"] for k in range(K))
        x = f"CONTROL_b_{n}_layerswap"
        sh = get(x, "stuck")
        log.say(f"INFO {n} layerswap: share of synapses on input->motor paths that did not move, per net "
                f"{' '.join(f'{q:.2f}' for q in sh)} (1 if the net has no such path) mean {np.mean(sh):.3f} | recurrent "
                f"{sum(get(x, 'path_rec_same'))}/{sum(get(x, 'path_rec'))} input {sum(get(x, 'path_in_same'))}/"
                f"{sum(get(x, 'path_in'))} -> " + (f"uninformative (> {MAX_STUCK}): 'not beaten' says nothing"
                                                   if np.mean(sh) > MAX_STUCK else "informative"))
        log.say(f"INFO {n}: {same}/{K} nets return exactly the same with the input zeroed | layerswap left "
                f"{sum(get(f'CONTROL_b_{n}_layerswap', 'ls_edges_same'))}/{sum(get(f'CONTROL_b_{n}_layerswap', 'E'))} synapses and "
                f"{sum(get(f'CONTROL_b_{n}_layerswap', 'ls_vec_same'))}/{sum(get(f'CONTROL_b_{n}_layerswap', 'ls_vec'))} input "
                "vectors unchanged")
        log.say(f"RESULT {n} (ii) final above {', '.join(ARMS)} -> {'PASS' if two[-1] else 'FAIL'} | {cost}")
        if one[-1] and not (w[0] and w[1]):
            log.say(f"CLAIM {n}: at most 'a better blind policy' (zeroed and replayed input not both beaten)")
    q = [v for x in pre if not x.startswith("CONTROL") for v in get(x, "learn_fwd_dev")]
    log.say(f"COST learn/fwd_dev over the {len(q)} start / final TEST nets: mean {np.mean(q):.3f} max {max(q):.3f} | all scored "
            f"nets, step a included: {cost}" + "".join(f"\nCOST FAIL net {x}" for x in bad))
    log.say(f"RESULT OVERALL (i) in every run: {'PASS' if all(one) else 'FAIL'} ({sum(one)}/{len(one)}) | runs share the start "
            f"scores | {cost}")
    log.say(f"RESULT OVERALL (ii) in every run: {'PASS' if all(two) else 'FAIL'} ({sum(two)}/{len(two)}) | {cost}")
    log.say(f"REFS waterworld return (other episodes): zero thrust +21.3, blind wobble ~+{BLIND:g}, PPO GRU64 60 min +{PPO}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True, help="comma-separated logs of the finished ES runs (read only)")
    ap.add_argument("--start", required=True, help="start genome (*_theta.npy)")
    ap.add_argument("--blind", default="runs/closed/ww_gg_screen_s1.log", help="log of the input-blind net (read only)")
    ap.add_argument("--steps", default="a", help="a | b (reads TEST) | c")
    ap.add_argument("--log", required=True)
    a = ap.parse_args()
    files, st = a.runs.split(","), a.steps.split(",")
    assert os.path.abspath(a.log) not in map(os.path.abspath, files + [a.blind]) and set(st) <= set("abc")
    V.CFG = dataclasses.replace(V.CFG, offer_range=logged_range(files))
    V.GENE, V.CFG = logged_gene(files, V.CFG)
    start = np.load(a.start)                                # an older start genome is mapped as the ES did
    start = V.GENE.lift(start) if V.GENE is not None else G.spec_for(V.CFG).map_theta(start)
    runs = [read_run(p, a.start) for p in files]
    assert len({r["name"] for r in runs}) == len(runs) == len({r["seed"] for r in runs}), "ES runs must differ"
    es = {ep_seed(r["seed"], i, 1000 + k) for r in runs for i in range(RUN["iters"]) for k in range(RUN["eval_seeds"])}
    es |= set(V.seeds(V.SEL_STREAM, V.SEL[0]) + V.seeds(V.NOISE_STREAM, V.NOISE[0]) + V.seeds(V.SIGHT_STREAM, V.SIGHT[0]))
    fresh = V.seeds(VAL_STREAM, VAL[0]) + V.seeds(TEST_STREAM, TEST[0])
    env = [x for s in fresh for x in G.data_seeds(s)]       # development and scoring env seeds
    used = {x for s in es for x in G.data_seeds(s)} | {C.CLOSED_DEV_TEST_SEED, C.CLOSED_TEST_SEED}
    assert len(set(fresh)) == len(fresh) and len(set(env)) == len(env) and not es & set(fresh) and not used & set(env), \
        "seeds are not fresh"
    ref = dict(log=a.blind, sha=sha(CT.load_theta(a.blind)[0]))
    log = V.S.K.Log(a.log)
    tag = json.dumps(dict(runs=[r["name"] for r in runs], start=sha(start), blind=ref["sha"],
                          val=[VAL_STREAM, *VAL], test=[TEST_STREAM, *TEST]))
    old = [x for x in open(a.log) if x.startswith("tryandkeep_ww_score")]
    assert not old or old[0].split(" cfg ")[1].strip() == tag, "log of other runs / genomes"
    log.say(f"tryandkeep_ww_score steps {a.steps} cfg {tag}")
    na = RUN["ga_mu"] * len(runs) - sum(k.startswith("a_val") for k in log.d)
    nb = TEST[0] * (2 + len(runs) * (1 + len(arms()))) - sum(k.startswith(("b_", "CONTROL_")) for k in log.d)
    log.say(f"estimate on 1 core: step a {na} units left, {na * VAL[0] * (SEC['dev'] + 2 * VAL[1] * SEC['ep']) / 60:.0f} min | step "
            f"b {nb} units left, {nb * (SEC['dev'] + TEST[1] * SEC['ep']) / 60:.0f} min")
    if "a" in st:
        step_a(log, runs)
    if "b" in st:
        step_b(log, runs, start, ref)
    if "c" in st:
        step_c(log, runs)


if __name__ == "__main__":
    main()
