"""Scores the ES screen of game LOOK AGAIN LATER on GSC by the rule of docs/game_look_again.md: 4 runs with --look 1 against 4
runs of the unchanged game (TRY-AND-KEEP). No learning. Reuses scripts/tryandkeep_score.py unchanged (reading a finished run,
replay of its last iteration, validation, seeds, tests); each run is grown with its own logged --look flag, all other flags
must equal the rule's.
  step a  final genome of every run = best of its last parents on 8 validation developments. No TEST.
  step b  READS TEST, refused until the step-a choice of EVERY run of both games is in this log. The same 10 development seeds
          for all runs: every final genome; CONTROL: for the look runs the same genome and seed developed with m scrambled
          (mperm) and with m shown as 0 (mzero); for every final net a sparse random net with its own counts
          (sparse_random_control.randomise; protocol of that script: 3 settings, the best by validation counts).
  step c  (a) COST: learn/fwd_dev < 1.0 for every scored look net, step a included (offenders named); CONTROL arms separately.
          (b) SCORE, look - long, over the run means (the runs are the sample, not the nets): one-sided 95% bounds, Welch.
              lower > -0.05 -> "not worse"; upper < 0 -> "worse"; neither -> "undecided". If both hold (surely lower, but by
              less than 0.05) "worse" is printed and the claim is withheld.
              Why Welch: runs with equal ES seed share their first noise directions and evaluation seeds, but they are
              separate evolutions of different games, so pairing them is not a design we can rely on, and it would leave 3
              degrees of freedom. Welch assumes independent runs; a positive correlation within a seed only makes its bounds
              too wide. The paired bounds are printed as information, not used. All runs share the 10 development seeds: that
              common part cancels in the difference.
          (c) MEMORY: final above mperm and above mzero, paired over the 10 nets, one-sided p <= 0.05, in every look run.
          Beside it, no verdict: every final net against its sparse random net.
Resumable: one "DATA {json}" line per unit. TEST needs an explicit --steps b.
Usage: OMP_NUM_THREADS=1 python scripts/look_score.py --steps a --start runs/trykeep/gsc_best_theta.npy
       --look runs/trykeep/ES_gsc_look_s2.log,...,_s5.log --long runs/trykeep/ES_gsc_long_s2.log,...,_s5.log
       --log runs/trykeep/SCORE_gsc_look.log      (then b,c)"""
import argparse
import contextlib
import copy
import dataclasses
import json
import os
import re
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sparse_random_control as R  # noqa: E402
import tryandkeep_score as Q  # noqa: E402
from evo_devo_net.devnet import game as G  # noqa: E402
from evo_devo_net.devnet import look as LK  # noqa: E402
from evo_devo_net.genome.es import ep_seed  # noqa: E402

S, T = Q.S, Q.T
MARGIN, ALPHA, MAX_COST = 0.05, 0.05, 1.0
ARMS = ("mperm", "mzero")
SEC = dict(a=2.0, net=23.0, sparse=67.0)                    # per unit, N 256, 1 loaded core (SCORE_gsc_long.log)


@contextlib.contextmanager
def game(look, arm="", iters=None):
    """tryandkeep_score.py and tryandkeep_speech.py work with this game's flags inside; restored after."""
    keep = S.CFG, Q.RUN
    S.CFG = dataclasses.replace(S.CFG, look=int(look), look_arm=arm)
    Q.RUN = dict(Q.RUN, iters=iters or Q.RUN["iters"])
    try:
        yield
    finally:
        S.CFG, Q.RUN = keep


def refuse_test(log, runs):
    done = {json.loads(x[5:])["key"] for x in open(log.path) if x.startswith("DATA ") and x.endswith("}\n")}
    assert all(f"a_final_{r['name']}" in done for r in runs), "TEST refused: step a is not finished for every run of both games"


@contextlib.contextmanager
def watch_m(seen):
    """Counts, during a development with a control arm, the looks shown another m than their own, and the HNs that at some
    look held two synapses of a kind (only those can be given another synapse's m)."""
    orig = LK._shown

    def shown(net, i, M, held, due, key):
        v = orig(net, i, M, held, due, key)
        seen["looks"] += len(v)
        seen["m_changed"] += int((v != M[i, held[due]]).sum())
        if len(held) >= 2 and due.any():
            seen["two"].add((int(i), int(net.birth[i])))
        return v
    LK._shown = shown
    try:
        yield
    finally:
        LK._shown = orig


def net_unit(log, runs, r, th, seed, arm):
    """TEST score of one developed net. TEST is read only here and in sparse_unit."""
    refuse_test(log, runs)
    seen = dict(looks=0, m_changed=0, two=set())
    with game(r["look"], arm), watch_m(seen) if arm else contextlib.nullcontext():
        net = Q.grow(th, seed)
        out = dict(learn_fwd_dev=S.cost(net)["learn_fwd_dev"], **(dict(look=LK.stats(net)) if net.lk else {}))
        if arm:
            A = np.flatnonzero(net.alive)
            out.update(m_changed=seen["m_changed"], hn_cannot=sum((int(i), int(net.birth[i])) not in seen["two"] for i in A))
        return dict(theta=Q.sha(th), **S.score(net, Q.TASK, True), **T.stats(net), **out)


def sparse_unit(log, runs, r, th, seed, k):
    """CONTROL: random net with this net's counts; the setting is chosen by validation accuracy."""
    refuse_test(log, runs)
    with game(r["look"]):
        base, rows = Q.grow(th, seed), []
        for c in R.CFGS:
            net = R.randomise(copy.deepcopy(base), c, k)
            assert (net.N, net.edges(), (net.wu != 0).sum()) == (base.N, base.edges(), (base.wu != 0).sum())
            rows.append(S.score(net, Q.TASK, True))
        b = int(np.argmax([x["acc_val_full"] for x in rows]))
        return dict(theta=Q.sha(th), setting=b, val_each=[x["acc_val_full"] for x in rows], **rows[b], N=base.N, E=base.edges(),
                    E_in=int((base.wu != 0).sum()))


def step_a(log, runs, iters):
    for r in runs:
        with game(r["look"], iters=iters):
            Q.step_a(log, [r])


def arms_of(r):
    return ARMS if r["look"] else ()


def step_b(log, runs):
    refuse_test(log, runs)
    for k, s in enumerate(Q.test_seeds()):
        for r in runs:
            n, th = r["name"], np.array(Q.chosen(log, r["name"])["theta"])
            todo = [(f"b_{n}_final_k{k}", lambda: net_unit(log, runs, r, th, s, ""))]
            todo += [(f"CONTROL_b_{n}_{a}_k{k}", lambda a=a: net_unit(log, runs, r, th, s, a)) for a in arms_of(r)]
            todo += [(f"CONTROL_b_{n}_sparse_k{k}", lambda: sparse_unit(log, runs, r, th, s, k))]
            for key, fn in todo:
                assert log.unit(key, fn)["theta"] == Q.sha(th), f"{key}: this log scored another genome"


def bounds(x, y, paired=False):
    """(mean difference x - y, lower, upper): one-sided 95% bounds; Welch, or paired."""
    from scipy.stats import t
    x, y = np.asarray(x, float), np.asarray(y, float)
    d = x.mean() - y.mean()
    if paired:
        se, df = (x - y).std(ddof=1) / np.sqrt(len(x)), len(x) - 1
    else:
        a, b = x.var(ddof=1) / len(x), y.var(ddof=1) / len(y)
        se = np.sqrt(a + b)
        df = se ** 4 / (a ** 2 / (len(x) - 1) + b ** 2 / (len(y) - 1)) if se > 0 else 1
    q = t.ppf(1 - ALPHA, df) * se if se > 0 else 0.0
    return float(d), float(d - q), float(d + q)


def verdict_b(lo, hi):
    return "worse" if hi < 0 else "not worse" if lo > -MARGIN else "undecided"


def step_c(log, runs):
    K = Q.N_TEST_SEEDS
    need = [f"{x}_k{k}" for r in runs for k in range(K) for x in [f"b_{r['name']}_final"] +
            [f"CONTROL_b_{r['name']}_{a}" for a in (*arms_of(r), "sparse")]]
    assert all(x in log.d for x in need), "step c needs step b finished"
    get = lambda pre, f="acc_test": [log.d[f"{pre}_k{k}"][f] for k in range(K)]  # noqa: E731
    fmt = lambda x: f"mean {np.mean(x):.4f} sd {np.std(x, ddof=1):.4f} each {' '.join(f'{v:.4f}' for v in x)}"  # noqa: E731
    mean, bad, n_cost, mem = {1: [], 0: []}, [], 0, []
    for r in runs:
        n, f = r["name"], get(f"b_{r['name']}_final")
        mean[r["look"]].append(float(np.mean(f)))
        q = get(f"b_{n}_final", "learn_fwd_dev")
        log.say(f"TEST {n} ({'look' if r['look'] else 'long'}) final genome: {fmt(f)} | N {np.mean(get(f'b_{n}_final', 'N')):.0f} E "
                f"{np.mean(get(f'b_{n}_final', 'E')):.0f} E_in {np.mean(get(f'b_{n}_final', 'E_in')):.0f} | learn/fwd_dev mean "
                f"{np.mean(q):.3f} max {max(q):.3f}" + (LK.log_str(get(f"b_{n}_final", "look")) if r["look"] else ""))
        c = get(f"CONTROL_b_{n}_sparse")
        g, p = Q.ttest(f, c)
        log.say(f"CONTROL {n} sparse random net, same counts, best of {len(R.CFGS)} settings by validation (chosen "
                f"{' '.join(map(str, get(f'CONTROL_b_{n}_sparse', 'setting')))}): {fmt(c)} | final - sparse {g:+.4f} one-sided "
                f"paired p {p:.4f} (no verdict)")
        if not r["look"]:
            continue
        for key, u in log.d.items():
            if re.fullmatch(rf"(a_val_{n}_p\d+|b_{n}_final)_k\d+", key):
                n_cost += 1
                if not u["learn_fwd_dev"] < MAX_COST:
                    bad.append(f"{key} ({u['learn_fwd_dev']:.3f})")
        ok = []
        for a in ARMS:
            pre = f"CONTROL_b_{n}_{a}"
            c, lk = get(pre), get(pre, "look")
            g, p = Q.ttest(f, c)
            ok.append(p <= ALPHA)
            s = LK.merge(get(f"b_{n}_final", "look"))
            log.say(f"CONTROL {n} {a}: {fmt(c)} | final - {a} {g:+.4f} one-sided paired p {p:.4f} -> beaten: {ok[-1]} | final's "
                    f"looks/synapse {s['looks'] / max(s['synapses'], 1):.2f} | looks shown another m than their own "
                    f"{sum(get(pre, 'm_changed'))}/{LK.merge(lk)['looks']}" + (f" | HNs mperm cannot change (never two synapses of a "
                    f"kind at a look) {sum(get(pre, 'hn_cannot'))}/{sum(get(pre, 'N'))}" if a == "mperm" else "") +
                    f" | its learn/fwd_dev max {max(get(pre, 'learn_fwd_dev')):.3f}")
        mem.append(all(ok))
    for x in bad:
        log.say(f"COST FAIL net {x}")
    log.say(f"RESULT (a) COST learn/fwd_dev < {MAX_COST:g} for every scored look net ({n_cost}, step a included): "
            f"{'FAIL (' + str(len(bad)) + ')' if bad else 'OK'}")
    d, lo, hi = bounds(mean[1], mean[0])
    v = verdict_b(lo, hi)
    pr = bounds(mean[1], mean[0], True) if [r["seed"] for r in runs if r["look"]] == [r["seed"] for r in runs if not r["look"]] else None
    log.say(f"RESULT (b) SCORE run means look {' '.join(f'{x:.4f}' for x in mean[1])} | long {' '.join(f'{x:.4f}' for x in mean[0])} | "
            f"look - long {d:+.4f}, one-sided 95% bounds (Welch, {len(mean[1])} vs {len(mean[0])} runs) lower {lo:+.4f} (> -{MARGIN}: "
            f"{lo > -MARGIN}) upper {hi:+.4f} (< 0: {hi < 0}) -> {v}" +
            (f" | paired by ES seed, not used: lower {pr[1]:+.4f} upper {pr[2]:+.4f}" if pr else ""))
    log.say(f"RESULT (c) MEMORY final above mperm and mzero, in every look run: {'YES' if all(mem) else 'NO'} ({sum(mem)}/{len(mem)}) -> "
            + ("these genomes depend on m (NOT: memory improves the game)" if all(mem) else "no claim about m; losing means little "
               "unless looks per synapse is well above 1"))
    log.say(f"CLAIM 'the same result for less': {'allowed' if not bad and v == 'not worse' else 'NOT allowed'} (needs (a) OK and (b) "
            "not worse)")
    log.say(f"REFS GSC acc_test: random net N 1024 + trained head {S.BAR[Q.TASK]}, GRU BPTT {S.GRU[Q.TASK]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--look", required=True, help="comma-separated logs of the finished --look 1 runs (read only)")
    ap.add_argument("--long", required=True, help="same for the unchanged game, same ES seeds in the same order")
    ap.add_argument("--start", required=True, help="start genome of all runs (*_theta.npy)")
    ap.add_argument("--iters", type=int, default=120)
    ap.add_argument("--steps", default="a", help="a | b (reads TEST) | c")
    ap.add_argument("--log", required=True)
    a = ap.parse_args()
    st, runs = a.steps.split(","), []
    assert set(st) <= set("abc")
    S.CFG = dataclasses.replace(S.CFG, offer_range=Q.logged_range(a.look.split(",") + a.long.split(",")))
    for look, paths in ((1, a.look.split(",")), (0, a.long.split(","))):
        for p in paths:
            assert os.path.abspath(p) != os.path.abspath(a.log)
            with game(look, iters=a.iters):
                runs.append(dict(Q.read_run(p, a.start), look=look))
    names, seeds = [r["name"] for r in runs], [[r["seed"] for r in runs if r["look"] == g] for g in (1, 0)]
    assert len(set(names)) == len(names) and all(re.fullmatch(r"\w+", n) for n in names)
    assert seeds[0] == seeds[1] and len(set(seeds[0])) == len(seeds[0]) >= 2, f"the games need the same ES seeds, each once: {seeds}"
    es = {ep_seed(s, i, 1000 + k) for s in seeds[0] for i in range(a.iters) for k in range(Q.RUN["eval_seeds"])}
    fresh = Q.val_seeds() + Q.test_seeds()
    used = es | {x for s in es for x in G.data_seeds(s)} | {S.DEV_SEED, S.SEL_SEED, 0, G.SHD_DEV_TEST_SEED} | set(range(S.N_POL))
    mine = fresh + [G.data_seeds(s)[0] for s in fresh]
    assert len(set(mine)) == len(mine) and not used & set(mine), "seeds are not fresh"
    log = S.K.Log(a.log)
    tag = json.dumps(dict(runs=names, iters=a.iters, start=Q.sha(np.load(a.start)), val=[Q.VAL_STREAM, Q.N_VAL_SEEDS],
                          test=[Q.TEST_STREAM, Q.N_TEST_SEEDS]))
    old = [x for x in open(a.log) if x.startswith("look_score")]
    assert not old or old[0].split(" cfg ")[1].strip() == tag, "log of other runs / genomes"
    log.say(f"look_score steps {a.steps} cfg {tag}")
    na = len(runs) * ((Q.RUN["ga_mu"] + 2 * Q.RUN["pairs"]) * Q.RUN["eval_seeds"] + Q.RUN["ga_mu"] * Q.N_VAL_SEEDS)
    na -= sum(k.startswith(("a_replay", "a_val")) for k in log.d)
    sp = Q.N_TEST_SEEDS * len(runs) - sum(k.startswith("CONTROL_b_") and "_sparse_k" in k for k in log.d)
    nn = Q.N_TEST_SEEDS * sum(1 + len(arms_of(r)) for r in runs) - sum(k.startswith(("b_", "CONTROL_b_")) and "_sparse_k" not in k
                                                                       for k in log.d)
    log.say(f"estimate on 1 core: step a {na} units left, {na * SEC['a'] / 60:.0f} min | step b {nn} nets + {sp} sparse controls "
            f"left, {(nn * SEC['net'] + sp * SEC['sparse']) / 60:.0f} min")
    if "a" in st:
        step_a(log, runs, a.iters)
    if "b" in st:
        step_b(log, runs)
    if "c" in st:
        step_c(log, runs)


if __name__ == "__main__":
    main()
