"""Scores the TRY-AND-KEEP ES screen on GSC by RULE v2 (end of docs/game_try_and_keep.md). No learning.
  step a  per ES run: rebuild the parents after the LAST iteration. train_devnet checkpoints only the state before it, so that
          iteration is replayed (deterministic) and must reproduce the logged top / best / median and the saved *_theta.npy
          exactly. Then each parent is scored by validation accuracy (the ES protocol: 600 fit / 300 val clips) on N_VAL_SEEDS
          fresh net + development seeds; final genome = best mean (ties: better ES rank). No TEST.
  step b  READS TEST; refused until step a of every run is in this log. Start and final genome develop on the same
          N_TEST_SEEDS fresh net + development seeds and are scored on TEST with the full fit; on the final genome's own
          developments one yoked twin, one wperm and one inswap net per seed (CONTROL). The start genome is the same for all
          runs, so its nets are scored once and shared: the runs' gains are not independent of each other.
  step c  verdicts, paired over seeds, one-sided t-test, per run and overall (overall = every run passes):
          (i)  mean(final - start) >= 0.02 AND p <= 0.05
          (ii) final > yoked, final > wperm and final > inswap, each with p <= 0.05
Seeds: ep_seed(VAL_STREAM / TEST_STREAM, 0, k) = net seed; data_seeds(net seed) = development stream and val-clip draw, as
in the ES. Checked to differ from every ES seed and from the check's seeds.
An ES run is refused unless its log ends with the last iteration and the TEST line, with the flags of the rule.
Resumable: one "DATA {json}" line per unit. TEST needs an explicit --steps b (default: step a only).
Usage: OMP_NUM_THREADS=1 python scripts/tryandkeep_score.py --steps a --start runs/trykeep/gsc_best_theta.npy
       --runs runs/trykeep/ES_gsc_s0.log,runs/trykeep/ES_gsc_s1.log --log runs/trykeep/SCORE_gsc.log      (then b,c)"""
import argparse
import copy
import dataclasses
import hashlib
import json
import os
import re
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tryandkeep_speech as S  # noqa: E402
import tryandkeep_speech_ctl as T  # noqa: E402
from evo_devo_net.devnet import game as G  # noqa: E402
from evo_devo_net.devnet import reach as RG  # noqa: E402
from evo_devo_net.devnet import trykeep as TK  # noqa: E402
from evo_devo_net.genome.es import EliteGA, ep_seed  # noqa: E402
from evo_devo_net.tasks2 import seqcls as SQ  # noqa: E402
from evo_devo_net.tasks2 import shd as SH  # noqa: E402

TASK = "gsc"
N_VAL_SEEDS, N_TEST_SEEDS = 8, 10
VAL_STREAM, TEST_STREAM = 990_001, 990_002                  # first argument of ep_seed; ES runs use their --seed (0, 1)
MIN_GAIN, ALPHA, MAX_COST = 0.02, 0.05, 2.0
RUN = dict(pairs=4, ga_mu=4, eval_seeds=2, iters=30, sigma=0.05, game_gene=None, scale_fit="")     # flags of the rule
ARMS = ("yoked", "wperm", "inswap")
SEC = dict(a=2.0, b=10.0)                                   # per unit, measured on 1 loaded core (GSC, N ~100)


GENE = None                                                # GeneSpace of --game-gene runs, or None
RANGE_ARM = "yoked_reach"                                  # --offer-range runs: yoked twin with the reaches shuffled among HNs


def arms():
    return ARMS + ((RANGE_ARM,) if S.CFG.offer_range or GENE is not None else ())


def logged_range(paths):
    """--offer-range of finished ES runs (missing in an older log = 0); all runs of one scoring must agree."""
    v = {json.loads([x for x in open(p) if x.startswith("config ")][-1][7:]).get("offer_range", 0) for p in paths}
    assert len(v) == 1, f"runs with different --offer-range: {v}"
    return v.pop()


def reach_line(log, n, K, arms):
    """--offer-range: reach spread between the HNs of one call round (final nets) and each twin's repairs."""
    f = [log.d[f"b_{n}_final_k{k}"] for k in range(K)]
    return (f"reach sd between HNs in the same call round, per net {' '.join('%.2f' % u['reach_sd'] for u in f if 'reach_sd' in u) or 'none'} "
            f"cells | {repairs(log, n, K, arms)}")


def repairs(log, n, K, arms):
    """'short' repairs of the yoked twins: accepts without enough candidates, given to a uniform other HN / channel."""
    out = []
    for a in arms:
        u = [log.d[f"CONTROL_b_{n}_{a}_k{k}"] for k in range(K)] if a.startswith("yoked") else []
        if u and all("short" in x for x in u):
            out.append(f"{a}: short repairs {'/'.join(str(x['short']) for x in u)} of {'/'.join(str(x['made']) for x in u)} accepts")
    return " | ".join(out) or "short repairs: not logged"


# ---- --game-gene runs: the genome holds the game; every net is grown and scored in the game its genome decodes to
GENE_ES = {}                                               # tasks / clips of their ES, read from the logs


def config(path):
    return {**G.Cfg().dict(), **json.loads([x for x in open(path) if x.startswith("config ")][-1][7:])}


def logged_gene(paths, base):
    """(GeneSpace or None, base Cfg): --game-gene of the runs; with it the base game's look / range and the ES tasks are the
    logged ones. Runs must agree."""
    cs = [config(p) for p in paths]
    on = {bool(c.get("game_gene")) for c in cs}
    assert len(on) == 1, "runs with and without --game-gene"
    if not on.pop():
        return None, base
    keys = [k for k in ("look", "offer_range", "tasks", "sq_fit", "sq_val") if k in cs[0]]
    kw = {k: cs[0][k] for k in keys}
    assert all({k: c[k] for k in keys} == kw for c in cs), "game-gene runs with different base games / tasks"
    if base.task not in ("seqcls",) + TK.SPEECH:
        kw = {k: v for k, v in kw.items() if k in ("look", "offer_range")}
    base = dataclasses.replace(base, **kw)
    from evo_devo_net.devnet import gamegene as GGM
    gs = GGM.GeneSpace(base)
    assert all(c["game_gene"]["P_genome"] == gs.P for c in cs), "genome size of another gene registry"
    return gs, base


def gene_sigma(gs, conf):
    return conf["sigma"] if gs is None else gs.sigma_vec(conf["sigma"], conf["gg_sigma"], conf["gf_sigma"] if conf["gf_sigma"] > 0 else None)


def no_twin(cfg, arm):
    """The yoked twin replays accepted offers: a game without try-and-keep, or without a chosen reach, has none."""
    return arm.startswith("yoked") and (not cfg.offer_tk or arm == RANGE_ARM and not cfg.offer_range)


def es_cfg():
    """The Cfg the ES ran: the check's game as --task seqcls."""
    return dataclasses.replace(S.CFG, **{**dict(task="seqcls", tasks=TASK, sq_fit=S.SEL_FIT, sq_val=S.SEL_VAL), **GENE_ES})


def play_cfg(th, scored=True):
    """(theta, Cfg, spec) that genome th plays: the rule's game, or the game it decodes to. scored: on TASK alone."""
    c = es_cfg()
    sp = G.spec_for(c)
    if GENE is not None:
        th, c, sp = GENE.resolve(th, c)
    return th, (dataclasses.replace(c, **{**S.cfg_of(TASK).dict(), **{k: v for k, v in c.dict().items() if k not in
                                                                    ("task", "tasks", "sq_fit", "sq_val")}}) if scored else c), sp


def val_seeds():
    return [ep_seed(VAL_STREAM, 0, k) for k in range(N_VAL_SEEDS)]


def test_seeds():
    return [ep_seed(TEST_STREAM, 0, k) for k in range(N_TEST_SEEDS)]


def read_run(path, start):
    """A FINISHED ES run (read only): dict(name, seed, parents before the last iteration, its log line, saved theta)."""
    lines = open(path).read().splitlines()
    c0 = max(i for i, x in enumerate(lines) if x.startswith("config "))
    conf, body = {**G.Cfg().dict(), **json.loads(lines[c0][7:])}, lines[c0:]    # a field newer than the log = its default
    want = {k: v for k, v in es_cfg().dict().items() if k != "offer"}        # train_devnet logs --offer as its constants
    bad = {k: (conf[k], v) for k, v in {**want, **RUN, **({"game_gene": conf["game_gene"]} if GENE is not None else {})}.items() if (tuple(conf[k]) if isinstance(v, tuple) else conf[k]) != v}
    assert not bad and conf["offer"]["M"] == S.CFG.offer, f"{path}: flags differ from the rule: {bad}"
    assert os.path.basename(conf["init_theta"]) == os.path.basename(start), f"{path}: started from {conf['init_theta']}"
    last = RUN["iters"] - 1
    it = [x for x in body if x.startswith(f"it {last} top_parent")]
    ck, th = path.replace(".log", "_ckpt.npz"), path.replace(".log", "_theta.npy")
    assert it and any(x.startswith("TEST top parent") for x in body) and os.path.exists(th), f"{path}: ES run not finished"
    z = np.load(ck)
    assert int(z["it"]) == last - 1, f"{ck}: checkpoint of it {int(z['it'])}, expected {last - 1}"
    return dict(name=os.path.basename(path)[:-4], seed=conf["seed"], parents=z["parents"], line=it[-1], theta=np.load(th),
                sigma=gene_sigma(GENE, conf), max_learn=conf.get("max_learn", 0.0))


def sha(th):
    return hashlib.sha256(np.ascontiguousarray(th, np.float64).tobytes()).hexdigest()[:16]


def last_parents(log, run):
    """The parents after the last iteration, best first, by replaying it exactly as train_devnet does."""
    n, it = run["name"], RUN["iters"] - 1
    es = EliteGA(run["parents"][0], run["sigma"], RUN["ga_mu"], 2 * RUN["pairs"], run["seed"],
                 GENE.active if GENE is not None else None)
    es.parents = [x.copy() for x in run["parents"]]
    cands, seeds = es.ask(it), [ep_seed(run["seed"], it, 1000 + k) for k in range(RUN["eval_seeds"])]

    def score(th, sd):
        x, c, sp = play_cfg(th, False)
        r = G.episode_seqcls(x, sp, c, sd)
        return dict(score=float(r["score"]), **({k: r[k] for k in ("learn", "fwd_dev", "learn_by_task")} if run["max_learn"] > 0 else {}))
    s = [log.unit(f"a_replay_{n}_c{i}_k{k}", lambda: dict(theta=sha(th), **score(th, sd))) for i, th in enumerate(cands) for k, sd in enumerate(seeds)]
    assert all(x["theta"] == sha(cands[j // len(seeds)]) for j, x in enumerate(s)), "this log scored another ES run"
    sc = np.array([x["score"] for x in s]).reshape(len(cands), 1, len(seeds)).mean(2).mean(1)
    if run["max_learn"] > 0:                                # the ES's own eligibility rule
        from evo_devo_net.devnet import gamegene as GGM
        m = len(seeds)
        es.tell(GGM.eligible_scores(sc, [GGM.worst_ratio(s[j * m:(j + 1) * m]) for j in range(len(cands))], run["max_learn"]))
    else:
        es.tell(sc)
    got = f"it {it} top_parent acc_val {sc[0]:.4f} best {sc.max():.4f} median {np.median(sc):.4f} "
    assert run["line"].startswith(got), f"replay differs from the ES log: {got} vs {run['line'][:90]}"
    assert np.array_equal(es.parents[0], run["theta"]), "replay: best parent is not the saved _theta.npy"
    return es.parents


def grow(th, seed):
    """One development with a fresh net seed and its development stream; decisions recorded for the yoked twin."""
    (th, c, sp), M = play_cfg(th), SQ.module(TASK)
    net = G.Net(c, seed)
    net.rec = [] if c.offer_tk else None
    net.develop(th, sp, M.dev_stream(c.T_d, G.data_seeds(seed)[0]), starts=TK.clip_starts(net, M))
    return net


def val_unit(th, seed):
    net = grow(th, seed)
    net.frozen_flag = True
    q, _ = G.shd_query(net)
    e = SH.evaluate_ds(SQ.module(TASK), q, G.data_seeds(seed)[1], False, n_fit=S.SEL_FIT, n_val=S.SEL_VAL)
    return dict(theta=sha(th), acc_val=e["acc_val"], N=net.N, E=net.edges(), learn_fwd_dev=S.cost(net)["learn_fwd_dev"])


def chosen(log, name):
    return log.d.get(f"a_final_{name}")


def step_a(log, runs):
    for r in runs:
        ps, n, vs = last_parents(log, r), r["name"], val_seeds()
        v = [[log.unit(f"a_val_{n}_p{i}_k{k}", lambda: val_unit(th, s)) for k, s in enumerate(vs)] for i, th in enumerate(ps)]
        assert all(x["theta"] == sha(ps[i]) for i, u in enumerate(v) for x in u), "this log scored another ES run"
        m = [float(np.mean([x["acc_val"] for x in u])) for u in v]
        b = int(np.argmax(m))
        log.unit(f"a_final_{n}", lambda: dict(parent=b, val_mean=m, theta=[float(x) for x in ps[b]], sha=sha(ps[b])))
        log.say(f"step a {n}: final genome = last parent {b}, val mean each {' '.join(f'{x:.4f}' for x in m)}")


def test_unit(log, runs, th, seed, k, arm=None):
    """TEST score of one net. The only place that reads TEST; refuses to run before every step-a choice is logged."""
    logged = {json.loads(x[5:])["key"] for x in open(log.path) if x.startswith("DATA ") and x.endswith("}\n")}
    assert all(f"a_final_{r['name']}" in logged for r in runs), "TEST refused: step a is not finished for every run"
    net, out = grow(th, seed), {}
    out["learn_fwd_dev"] = S.cost(net)["learn_fwd_dev"]       # controls: the cost of the development they come from
    if net.rg:
        out.update(RG.spread(net.rec, net.cfg.K))
    if arm and no_twin(net.cfg, arm):                       # --game-gene: the evolved game has no such twin -> never "beaten"
        return dict(theta=sha(th), acc_test=float("nan"), no_twin=True, N=net.N, E=net.edges(), **out)
    if arm in ("yoked", RANGE_ARM):
        net = TK.yoked(net.cfg, seed, net.rec, k, shuffle=arm == RANGE_ARM)
        out.update(short=net.yk["short"], made=net.yk["made"])
    elif arm:
        g = copy.deepcopy((net.w, net.wu))
        A = np.flatnonzero(net.alive)
        none = ((net.src[A] < net.cap).sum(1) < 2) & ((net.wu[A] != 0).sum(1) < 2)
        net, stay = T.arm_net(net, arm, k)
        if arm == "wperm":                                  # HNs with nothing to permute / whose weights came out equal
            out.update(wperm_cannot=int(none.sum()), wperm_unchanged=int(((net.w[A] == g[0][A]).all(1)
                                                                          & (net.wu[A] == g[1][A]).all(1)).sum()))
        else:
            out["not_moved"] = stay
    return dict(theta=sha(th), **S.score(net, TASK, True), **T.stats(net), **out)


def step_b(log, runs, start):
    assert all(chosen(log, r["name"]) for r in runs), "TEST refused: step a is not finished for every run"
    fin = {r["name"]: np.array(chosen(log, r["name"])["theta"]) for r in runs}
    for k, s in enumerate(test_seeds()):
        todo = [(f"b_start_k{k}", start, None)]
        for n, th in fin.items():
            todo += [(f"b_{n}_final_k{k}", th, None)] + [(f"CONTROL_b_{n}_{a}_k{k}", th, a) for a in arms()]
        for key, th, arm in todo:
            u = log.unit(key, lambda: test_unit(log, runs, th, s, k, arm))
            assert u["theta"] == sha(th), f"{key}: this log scored another genome"


def ttest(a, b):
    """Paired one-sided t-test of mean(a - b) > 0: (mean difference, p)."""
    d = np.asarray(a, float) - np.asarray(b, float)
    if d.std() < 1e-12:                                     # identical differences (e.g. final genome = start genome)
        return float(d.mean()), 0.0 if d.mean() > 1e-12 else 1.0
    from scipy.stats import t
    z = d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))
    return float(d.mean()), float(t.sf(z, len(d) - 1))


def step_c(log, runs):
    need = [f"b_start_k{k}" for k in range(N_TEST_SEEDS)] + [x for r in runs for k in range(N_TEST_SEEDS) for x in
            [f"b_{r['name']}_final_k{k}"] + [f"CONTROL_b_{r['name']}_{a}_k{k}" for a in arms()]]
    assert all(x in log.d for x in need), "step c needs step b finished"
    acc = lambda pre: [log.d[f"{pre}_k{k}"]["acc_test"] for k in range(N_TEST_SEEDS)]  # noqa: E731
    fmt = lambda x: f"mean {np.mean(x):.4f} sd {np.std(x, ddof=1):.4f} each {' '.join(f'{v:.4f}' for v in x)}"  # noqa: E731
    st, one, two, yk = acc("b_start"), [], [], []
    log.say(f"TEST start genome (scored once, shared by all runs): {fmt(st)}")
    for r in runs:
        n = r["name"]
        f = acc(f"b_{n}_final")
        log.say(f"TEST {n} final genome: {fmt(f)}")
        g, p = ttest(f, st)
        one.append(g >= MIN_GAIN and p <= ALPHA)
        log.say(f"RESULT {n} (i) final - start: {g:+.4f} (>= {MIN_GAIN}: {g >= MIN_GAIN}) one-sided paired p {p:.4f} "
                f"(<= {ALPHA}: {p <= ALPHA}) -> {'PASS' if one[-1] else 'FAIL'}")
        w = {}
        for a in ARMS:
            c = acc(f"CONTROL_b_{n}_{a}")
            g, p = ttest(f, c)
            w[a] = p <= ALPHA
            log.say(f"CONTROL {n} {a}: {fmt(c)} | final - {a} {g:+.4f} p {p:.4f} -> beaten: {w[a]} (gain >= {MIN_GAIN}, not "
                    f"part of the rule: {g >= MIN_GAIN})")
        two.append(all(w.values()))
        if RANGE_ARM in arms():
            y, z = acc(f"CONTROL_b_{n}_yoked"), acc(f"CONTROL_b_{n}_{RANGE_ARM}")
            log.say("CONTROL {} {} (not part of the rule): {} | yoked - {} {:+.4f} p {:.4f} (does each HN's OWN reach matter)".format(
                n, RANGE_ARM, fmt(z), RANGE_ARM, *ttest(y, z)))
            log.say(f"INFO {n}: " + reach_line(log, n, N_TEST_SEEDS, arms()))
        else:
            log.say(f"INFO {n}: {repairs(log, n, N_TEST_SEEDS, arms())}")
        if GENE is not None:
            log.say(f"INFO {n}: decoded game [{game_str(np.array(chosen(log, n)['theta']))}]" +
                    (" | it has no yoked twin: (ii) cannot pass" if no_twin(play_cfg(np.array(chosen(log, n)["theta"]))[1], "yoked") else ""))
        yk.append(w["yoked"])
        log.say(f"RESULT {n} (ii) final above yoked, wperm and inswap -> {'PASS' if two[-1] else 'FAIL'}")
    grown = [log.d[x] for x in need if not x.startswith("CONTROL")]
    q = [x["learn_fwd_dev"] for x in grown]
    log.say(f"COST learn/fwd_dev over the {len(q)} start / final nets: mean {np.mean(q):.3f} max {max(q):.3f} (< {MAX_COST:g}: "
            f"{'OK' if max(q) < MAX_COST else 'FAIL'}) | N mean {np.mean([x['N'] for x in grown]):.0f} max {max(x['N'] for x in grown)}")
    log.say(f"RESULT OVERALL (i) genome improved, in every run: {'PASS' if all(one) else 'FAIL'} ({sum(one)}/{len(one)}) | runs "
            "share the start scores")
    log.say(f"RESULT OVERALL (ii) above every control, in every run: {'PASS' if all(two) else 'FAIL'} ({sum(two)}/{len(two)})")
    if all(one):
        log.say("CLAIM allowed: ES improved the genome" + ("; individual synapse choices matter" if all(two) else
                "; NOT that individual synapse choices matter" + (" (only yoked beaten in every run)" if all(yk) else "")))
    log.say(f"REFS GSC acc_test: random net N 1024 + trained head {S.BAR[TASK]}, GRU BPTT {S.GRU[TASK]}")


def game_str(th):
    from evo_devo_net.devnet import gamegene as GGM
    return GGM.short(play_cfg(th)[1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True, help="comma-separated logs of the finished ES runs (read only)")
    ap.add_argument("--start", required=True, help="start genome (*_theta.npy)")
    ap.add_argument("--iters", type=int, default=RUN["iters"], help="iterations of the ES runs (rule: 30; long GSC runs: 120)")
    ap.add_argument("--steps", default="a", help="a | b (reads TEST) | c")
    ap.add_argument("--log", required=True)
    a = ap.parse_args()
    RUN["iters"] = a.iters
    paths, st = a.runs.split(","), a.steps.split(",")
    assert os.path.abspath(a.log) not in map(os.path.abspath, paths) and set(st) <= set("abc")
    global GENE
    S.CFG = dataclasses.replace(S.CFG, offer_range=logged_range(paths))
    GENE_ES.clear()
    GENE, c = logged_gene(paths, es_cfg())
    if GENE is not None:
        S.CFG = dataclasses.replace(S.CFG, look=c.look)
        GENE_ES.update(tasks=c.tasks, sq_fit=c.sq_fit, sq_val=c.sq_val)
    start = np.load(a.start)                                # an older start genome is mapped as the ES did
    start = GENE.lift(start) if GENE is not None else G.spec_for(es_cfg()).map_theta(start)
    runs = [read_run(p, a.start) for p in paths]
    assert len({r["name"] for r in runs}) == len(runs) == len({r["seed"] for r in runs}), "ES runs must differ"
    assert all(re.fullmatch(r"\w+", r["name"]) for r in runs)
    es = {ep_seed(r["seed"], i, 1000 + k) for r in runs for i in range(RUN["iters"]) for k in range(RUN["eval_seeds"])}
    fresh = val_seeds() + test_seeds()
    used = es | {x for s in es for x in G.data_seeds(s)} | {S.DEV_SEED, S.SEL_SEED, 0, G.SHD_DEV_TEST_SEED} | set(range(S.N_POL))
    mine = fresh + [G.data_seeds(s)[0] for s in fresh]
    assert len(set(mine)) == len(mine) and not used & set(mine), "seeds are not fresh"
    log = S.K.Log(a.log)
    tag = json.dumps(dict(runs=[r["name"] for r in runs], start=sha(start), val=[VAL_STREAM, N_VAL_SEEDS],
                          test=[TEST_STREAM, N_TEST_SEEDS]))
    old = [x for x in open(a.log) if x.startswith("tryandkeep_score")]
    assert not old or old[0].split(" cfg ")[1].strip() == tag, "log of other runs / genomes"
    log.say(f"tryandkeep_score steps {a.steps} cfg {tag}")
    na = len(runs) * ((RUN["ga_mu"] + 2 * RUN["pairs"]) * RUN["eval_seeds"] + RUN["ga_mu"] * N_VAL_SEEDS)
    nb = N_TEST_SEEDS * (1 + len(runs) * (1 + len(arms())))
    da, db = (sum(k.startswith(p) for k in log.d) for p in (("a_replay", "a_val"), ("b_", "CONTROL_b_")))
    est = {"a": (na - da) * SEC["a"] / 60, "b": (nb - db) * SEC["b"] / 60}
    log.say(f"estimate on 1 core: step a {na - da} of {na} units left, {est['a']:.0f} min | step b {nb - db} of {nb} units left, "
            f"{est['b']:.0f} min")
    if "a" in st:
        step_a(log, runs)
    if "b" in st:
        step_b(log, runs, start)
    if "c" in st:
        step_c(log, runs)


if __name__ == "__main__":
    main()
