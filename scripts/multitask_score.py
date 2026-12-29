"""Multi-task ES, final measurement and verdicts: "LAUNCH PLAN AND RULE" in docs/multitask_es.md, nothing else. TEST clips are read here only.
MEMBERS (default, --members-only): 1. fixes every run's final genome in the log: the last top parent if its learn/fwd_dev, as the ES
measures it, is under 2.0 on every member (ELIG fresh developments, summed per member), else the first eligible saved parent, looking at the
last iteration in rank order, then at the iteration before, and so on (no score is looked at); none: the run failed. 2. scores finals and
start on the 8 members. Verdicts LEARNED and WIRING.
HELD OUT (--heldout, same --log): refused unless the finals of all 8 runs (G and F, seeds 0-3) are already fixed in the log (a run logged as
failed counts as fixed: its arm and GAME HELPS are undecided, the other runs are scored). Every unit is
measured once; a marker beside the runs ties them to this one log. Verdicts TRANSFERS and GAME HELPS.
DEV development seeds per ES seed, different between ES seeds, shared by G, F and the start inside one. Per development:
  grown            the net the policy grew, scored as in the ES
  CONTROL_sparse   (finals only) sparse random net with that net's own N, positions, connections per HN and input channels per HN (drawn from
                   the channels its cell may hold); 3 settings, the best on separate choice data (speech: validation clips; closed loop:
                   other start states), then scored on the same data as grown
  CONTROL_yoked    (finals only) same development, but the policy's decisions are permuted over synapses / candidates (trykeep.yoked).
                   Only when the decoded game has try-and-keep on.
Speech groups: ridge on --fit clips, alpha by 300 validation clips, accuracy on the whole TEST pool (chance 1/7). Locomotion: mean return over
EPS episodes (forward / backward pairs; standing still = 0). A game that evolved lifelong = 1 keeps calling its policy while a closed-loop net
is scored (grown only; the controls are frozen): sparse / yoked are then not like for like on running tasks, no claim.
Usage: OMP_NUM_THREADS=1 python scripts/multitask_score.py --runs ES_G_s0.log,...,ES_F_s3.log --log D/SCORE.log [--heldout]   (resumable)"""
import argparse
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
import tryandkeep_speech as S  # noqa: E402
from evo_devo_net.devnet import closed as C  # noqa: E402
from evo_devo_net.devnet import game as G  # noqa: E402
from evo_devo_net.devnet import gamegene as GG  # noqa: E402
from evo_devo_net.devnet import trykeep as TK  # noqa: E402
from evo_devo_net.devnet import xtask as XE  # noqa: E402
from evo_devo_net.genome.es import ep_seed  # noqa: E402
from evo_devo_net.tasks2 import closedloop as CLP  # noqa: E402
from evo_devo_net.tasks2 import loco as LO  # noqa: E402
from evo_devo_net.tasks2 import seqcls as SQ  # noqa: E402
from evo_devo_net.tasks2 import shd as SH  # noqa: E402
from evo_devo_net.tasks2 import xtask as XT  # noqa: E402
from tryandkeep_check import Log  # noqa: E402
from tryandkeep_score import sha, ttest  # noqa: E402

DEV, EPS, ELIG, LIMIT, DEAD, ALPHA = 10, 20, 4, 2.0, 0.1, 0.05
STREAM, STREAM_ELIG = 68_000, 68_500                      # streams used nowhere else
ARMS = ("grown", "CONTROL_sparse", "CONTROL_yoked")
SEEDS = (0, 1, 2, 3)
MEMBERS = "cheetah_fb,cheetah_fb_pos,cheetah_fb_body,walker_fb,gsc_g1,gsc_g2,gsc_g3,gsc_g4"
HELD = ("gsc_g5", "cheetah_fb_newbody", "ant_fb", "hopper_fb")
# the launch command
GAME = dataclasses.replace(S.CFG, task="xtask", xtasks=MEMBERS, xt_rank=1, look=1, offer_range=1, sq_fit=600, sq_val=300)
RUN = dict(iters=60, pairs=4, ga_mu=4, eval_seeds=2, xt_loco_seeds=4, xt_dead=0.1, sigma=0.05, max_learn=2.0, save_parents=1, rs_init=0)


def read_run(path):
    """One finished ES run of the launch command."""
    x = open(path).read().splitlines()
    conf = json.loads([z for z in x if z.startswith("config ")][-1][7:])
    names = {f.name for f in dataclasses.fields(G.Cfg)}
    if isinstance(conf["offer"], dict):                     # the config line logs the offer rule's details under this name
        conf["offer"] = conf["offer"]["M"]
    base = G.Cfg(**{k: tuple(v) if isinstance(v, list) else v for k, v in conf.items() if k in names})
    XT.check_es(base.xtasks, base.xt_rank)
    bad = {k: (v, GAME.dict()[k]) for k, v in base.dict().items() if v != GAME.dict()[k]}
    bad.update({k: (conf.get(k), v) for k, v in {**RUN, **(dict(gg_sigma=0.2) if conf.get("game_gene") else {})}.items() if conf.get(k) != v})
    assert not bad, f"{path}: not the launch command (found, expected): {bad}"
    it = {int(z.split()[1]): z for z in x if re.match(r"it \d+ ", z)}                 # after a resume the last line of an iteration counts
    assert sorted(it) == list(range(conf["iters"])) and any(z.startswith("TEST top parent") for z in x), f"{path}: not finished"
    gs = GG.GeneSpace(base) if conf.get("game_gene") else None
    assert gs is None or conf["game_gene"]["P_genome"] == gs.P, "genome size of another gene registry"
    last = path.replace(".log", "_parents") + f"/it{conf['iters'] - 1}.npy"
    assert np.array_equal(np.load(last)[0], np.load(path.replace(".log", "_theta.npy"))), f"{path}: last top parent and _theta.npy differ"
    return dict(name=os.path.basename(path)[:-4], arm="G" if gs else "F", seed=conf["seed"], path=path, base=base, gs=gs, it=it,
                iters=conf["iters"], start=conf["init_theta_src"], ops=it[conf["iters"] - 1].split("cum ES flops ")[1].split(" | ")[0])


def play(genome, base, gs):
    """(theta, Cfg, spec, active P) of the game this genome is played in."""
    if gs is None:
        sp = G.spec_for(base)
        return sp.map_theta(genome) if genome.size != sp.P else genome, base, sp, sp.P
    g = gs.lift(genome)
    return (*gs.resolve(g, base), gs.p_active(g)["total"])


def grow(th, sp, c, t, sd):
    """(net, step after development, env arguments): the development of the ES episode with this seed."""
    net = G.Net(c, sd)
    net.rec = [] if c.offer_tk else None
    if t in XT.SEQCLS:
        M = SQ.module(t)
        net.develop(th, sp, M.dev_stream(c.T_d, G.data_seeds(sd)[0]), starts=TK.clip_starts(net, M))
        return net, c.T_d, {}
    kw = dict(body=LO.draw_body(t, sd), ep_len=c.loco_len) if t in LO.TASKS else {}
    return net, C.live(net, CLP.make(t, G.data_seeds(sd)[0], **kw), c.T_d, None, CLP.TASKS[t]["n_out"], th, sp)[3], kw


def score(net, t, sd, kw, fit, choice=False, policy=None):
    """(score, choice score). choice: closed loop also plays separate start states. policy (theta, spec, step): lifelong scoring."""
    net.frozen_flag = policy is None                                            # any write asserts
    rs = G.data_seeds(sd)[1]
    if t in XT.SEQCLS:
        e = SH.evaluate_ds(SQ.module(t), G.shd_query(net)[0], rs, True, n_fit=fit, n_val=SQ.SQ_VAL)
        return e["acc_test"], e["acc_val"]
    n = CLP.TASKS[t]["n_out"]
    one = lambda s, p=(None, None, 0): float(np.mean(C.live(net, CLP.make(t, s, **kw), 0, EPS, n, *p)[0]))  # noqa: E731
    return one(rs, policy) if policy else one(rs), one(rs ^ 1) if choice else None


def unit(p, t, s, k, fit, controls=True):
    """Development k of ES seed s."""
    th, cfg, sp, _ = p
    c, sd = XE.member_cfg(cfg, t), ep_seed(STREAM, s, k)
    if t in XT.SEQCLS:
        c = dataclasses.replace(c, task=t)
    net, step, kw = grow(th, sp, c, t, sd)
    life = bool(c.lifelong) and t not in XT.SEQCLS
    n = net.cnt
    fwd = n["fwd"]
    out = dict(theta=sha(th), fit=fit, N=net.N, E=net.edges(), E_in=int((net.wu != 0).sum()), lifelong=life,
               learn_fwd_dev=(n["obs"] + n["pol"]) / fwd, dev_ops=fwd + n["obs"] + n["pol"])
    base = copy.deepcopy(net)
    out["grown"] = score(net, t, sd, kw, fit, policy=(th, sp, step) if life else None)[0]
    if life:
        out["learn_fwd_dev_with_scoring"] = (n["obs"] + n["pol"]) / fwd
    if not controls:
        return out
    sel = []
    for z in R.CFGS:
        r = R.randomise(copy.deepcopy(base), z, 300 + 100 * s + k, own_mask=True)
        assert (r.N, r.edges(), int((r.wu != 0).sum())) == (out["N"], out["E"], out["E_in"])
        sel.append(score(r, t, sd, kw, fit, choice=True))
    b = int(np.argmax([x[1] for x in sel]))
    out.update(CONTROL_sparse=sel[b][0], sparse_setting=b, sparse_all=[x[0] for x in sel])
    if c.offer_tk:
        y = TK.yoked(c, sd, base.rec, k)
        assert y.N == out["N"]
        out.update(CONTROL_yoked=score(y, t, sd, kw, fit)[0], yoked_short=y.yk["short"], yoked_made=y.yk["made"])
    return out


def parent(run, src):
    """Genome src = [iteration, place] of the parents that run saved."""
    return np.load(run["path"].replace(".log", "_parents") + f"/it{src[0]}.npy")[src[1]]


def fix_final(log, run):
    """The run's final genome by the rule; logged once as DATA final_<run>. Returns that record (source None: the run failed)."""
    def ratios(g):
        th, c, sp, _ = play(g, run["base"], run["gs"])
        rs = [XE.episode_xtask(th, sp, c, ep_seed(STREAM_ELIG, run["seed"], k)) for k in range(ELIG)]
        by = {t: sum(r["learn_by_task"][t][0] for r in rs) / sum(r["learn_by_task"][t][1] for r in rs) for t in XT.members(run["base"].xtasks, True)}
        return dict(theta=sha(g), ratio=by, eligible=bool(max(by.values()) < LIMIT))

    def find():
        seen = set()
        for it in range(run["iters"] - 1, -1, -1):
            for j in range(len(np.load(run["path"].replace(".log", "_parents") + f"/it{it}.npy"))):
                g = parent(run, (it, j))
                if sha(g) in seen:
                    continue
                seen.add(sha(g))
                u = log.unit(f"elig_{run['name']}_it{it}_p{j}", lambda: ratios(g))
                assert u["theta"] == sha(g), "the log holds another run of this name"
                if u["eligible"]:
                    return dict(source=[it, j], theta=sha(g), ratio=u["ratio"])
        return dict(source=None, theta="", ratio={})
    return log.unit(f"final_{run['name']}", find)


def load_final(run, f):
    g = parent(run, f["source"])
    assert sha(g) == f["theta"], f"{run['name']}: the saved parents changed after the final was fixed"
    return g


# ---------------------------------------------------------------- the rule
def W(a, b, t):
    """Share of paired developments with a above b, ties 1/2; running returns within +/- DEAD count as 0 first."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if t in LO.TASKS:
        a, b = (np.where(np.abs(x) <= DEAD, 0.0, x) for x in (a, b))
    return float(np.mean((a > b) + 0.5 * (a == b)))


def over_runs(w):
    """(mean W, one-sided p of W - 0.5 > 0 over ES runs)."""
    d, p = ttest(w, np.full(len(w), 0.5))
    return d + 0.5, p


def holm(ps):
    """Which of the tests pass at ALPHA (Holm's steps)."""
    ok, go = [False] * len(ps), True
    for i, k in enumerate(np.argsort(ps, kind="stable")):
        go = go and ps[k] <= ALPHA / (len(ps) - i)
        ok[k] = bool(go)
    return ok


def mean_verdict(label, w, ts, win, across, block=""):
    """LEARNED / WIRING. w[t]: W per run. Pass = mean over all members; `across` needs the running half and the speech half too."""
    half = {"8 members": ts, "running": [t for t in ts if t in LO.TASKS], "speech": [t for t in ts if t not in LO.TASKS]}
    r = {n: over_runs(np.mean([w[t] for t in x], 0)) for n, x in half.items() if x}
    ok = {n: m > 0.5 and p <= ALPHA for n, (m, p) in r.items()}
    v = block or (across if all(ok.values()) and len(ok) == 3 else win if ok["8 members"] else "undecided")
    return f"VERDICT {label}: " + " | ".join(f"{n} mean W {m:.3f} p {p:.4f}" for n, (m, p) in r.items()) + f" -> {v}"


def transfers(arm, ts, ws, wr, life):
    """ws / wr[t]: W(final, start) / W(final, sparse) per run; life: the arm has a lifelong final."""
    rows, ps = [], []
    for t in ts:
        a, b = over_runs(ws[t]), over_runs(wr[t])
        no = life and t in LO.TASKS
        ps.append(1.0 if no or min(a[0], b[0]) <= 0.5 else max(a[1], b[1]))              # both must pass, so the larger p counts
        rows.append((t, a, b, no))
    return [f"VERDICT TRANSFERS {arm} {t} ({'near' if t in ('gsc_g5', 'cheetah_fb_newbody') else 'far'}): W(final, start) {a[0]:.3f} p {a[1]:.4f} | "
            f"W(final, sparse random) {b[0]:.3f} p {b[1]:.4f} | Holm over {len(ts)} tasks -> "
            + ("not like for like (lifelong = 1), no claim" if no else "transfers" if ok else "undecided") for (t, a, b, no), ok in zip(rows, holm(ps))]


def game_helps(w):
    """w: per ES seed, mean over the held-out tasks of W(G final, F final)."""
    m, p = over_runs(w)
    q = over_runs(1 - np.asarray(w))[1]
    return (f"VERDICT GAME HELPS (at the same evaluations, not the same cost): mean W(G, F) over held-out tasks {m:.3f}, per ES seed "
            f"{' '.join('%.3f' % x for x in w)}, p {p:.4f} (worse: p {q:.4f}) -> " + ("helps" if p <= ALPHA else "worse" if q <= ALPHA else "undecided"))


def total_ratio(us, key="learn_fwd_dev"):
    """learn / fwd_dev summed over the developments us (a unit logs fwd + learn as dev_ops)."""
    fwd = np.array([u["dev_ops"] / (1 + u["learn_fwd_dev"]) for u in us])
    return float((fwd * [u.get(key, u["learn_fwd_dev"]) for u in us]).sum() / fwd.sum())


def cost_note(by):
    """by[t]: a final's units. Tasks where learn/fwd_dev reaches LIMIT; lifelong: also with the policy calls made while it is scored."""
    tx, key = "", "learn_fwd_dev_with_scoring"
    over = {k: [f"{t} {total_ratio(u, k):.2f}" for t, u in by.items() if total_ratio(u, k) >= LIMIT] for k in ("learn_fwd_dev", key)}
    life = {t: total_ratio(u, key) for t, u in by.items() if u[0]["lifelong"]}
    if over["learn_fwd_dev"]:
        tx += f" | OVER THE HARD LIMIT ({LIMIT}): {', '.join(over['learn_fwd_dev'])}"
    if life:
        tx += " | lifelong, learn/fwd_dev with the calls while scored: " + ", ".join(f"{t} {x:.2f}" for t, x in life.items())
        if over[key]:
            tx += f" | with them OVER THE HARD LIMIT ({LIMIT}): {', '.join(over[key])}"
    return tx


# ---------------------------------------------------------------- what the ES logs say
def es_lines(run):
    """Per iteration, running members: share of the logged raw values (every candidate; each value = mean over its developments, so a single
    development is not visible) outside +/- DEAD; and the top parent's raw score of every member."""
    out, top, ts = [], {}, XT.members(run["base"].xtasks, True)
    for it in range(run["iters"]):
        z = run["it"][it]
        raw = dict(re.findall(r"(\w+) \[([^\]]*)\]", z.split("| raw per candidate ")[1].split(" | ")[0]))
        v = np.array([float(x) for t in ts if t in LO.TASKS for x in raw[t].split()])
        out.append(float((np.abs(v) > DEAD).mean()) if len(v) else float("nan"))
        for t, x in re.findall(r"(\w+) raw (\S+) N", z.split("| top ")[1].split(" | ")[0]):
            top.setdefault(t, []).append(float(x))
    assert set(top) == set(ts)
    return ([f"ES {run['name']}: ops {run['ops']}", f"ES {run['name']}: share of running raw values outside +/-{DEAD} per iteration: "
             + " ".join("%.2f" % x for x in out)]
            + [f"ES {run['name']}: top parent raw {t}: " + " ".join("%.4g" % x for x in top[t]) for t in ts])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", required=True)
    p.add_argument("--log", required=True)
    p.add_argument("--fit", type=int, default=SQ.SQ_FIT)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--members-only", action="store_true", help="the default")
    g.add_argument("--heldout", action="store_true")
    a = p.parse_args()
    runs = sorted((read_run(f) for f in a.runs.split(",")), key=lambda r: (r["arm"] != "G", r["seed"]))
    got = [(r["arm"], r["seed"]) for r in runs]
    want = [(x, s) for x in "GF" for s in SEEDS]
    assert len(set(got)) == len(got) and set(got) <= set(want) and len({r["name"] for r in runs}) == len(runs), got
    assert len({r["start"] for r in runs}) == 1, "the runs have different start genomes"
    old = Log(a.log).d if os.path.exists(a.log) else {}
    if a.heldout:                                           # nothing is written before all of this holds
        assert got == want, f"--heldout needs all {len(want)} runs, got {got}"
        no = [r["name"] for r in runs if f"final_{r['name']}" not in old]
        assert not no, f"--heldout: finals not fixed in {a.log} (run --members-only first): {no}"
        for r in runs:
            if old[f"final_{r['name']}"]["source"]:         # None: the run failed, which is fixed too
                load_final(r, old[f"final_{r['name']}"])
        mark, me = os.path.join(os.path.dirname(os.path.abspath(runs[0]["path"])), "HELDOUT_SCORED_IN"), os.path.abspath(a.log)
        if os.path.exists(mark):
            assert open(mark).read().strip() == me, f"held-out tasks were already scored in {open(mark).read().strip()}"
        else:
            open(mark, "w").write(me + "\n")
    log = Log(a.log)
    log.say(f"multitask_score {'HELD OUT' if a.heldout else 'MEMBERS'} runs {a.runs} | {DEV} developments per ES seed, {EPS} episodes, speech fit {a.fit}")
    for r in runs:
        r["final"] = fix_final(log, r)
        f = r["final"]
        r["who"] = play(load_final(r, f), r["base"], r["gs"]) if f["source"] else None
        log.say(f"FINAL {r['name']} (arm {r['arm']}, seed {r['seed']}): " + (
            f"iteration {f['source'][0]} parent {f['source'][1]} theta {f['theta']} | worst member learn/fwd_dev {max(f['ratio'].values()):.3f} | active P "
            f"{r['who'][3]} | game [{GG.short(r['who'][1])}] lifelong {r['who'][1].lifelong}" if f["source"] else
            f"RUN FAILED, no saved parent under {LIMIT} learn/fwd_dev on every member"))
    if not a.heldout:
        for r in runs:
            for z in es_lines(r):
                log.say(z)
    start = play(np.load(runs[0]["start"]), runs[0]["base"], None)
    live, ts = [r for r in runs if r["who"]], list(HELD) if a.heldout else XT.members(runs[0]["base"].xtasks, True)
    U = {}
    for t in ts:
        for s in sorted({r["seed"] for r in live}):
            U["start", s, t] = [log.unit(f"start_s{s}_{t}_k{k}", lambda: unit(start, t, s, k, a.fit, False)) for k in range(DEV)]
            assert all(u["theta"] == sha(start[0]) and u["fit"] == a.fit for u in U["start", s, t]), f"{a.log}: units of another start genome or --fit"
        for r in live:
            v = U[r["arm"], r["seed"], t] = [log.unit(f"{r['name']}_{t}_k{k}", lambda: unit(r["who"], t, r["seed"], k, a.fit)) for k in range(DEV)]
            assert all(u["theta"] == sha(r["who"][0]) and u["fit"] == a.fit for u in v), f"{a.log}: units of another genome or --fit"
    get = lambda who, s, t, z="grown": np.array([u.get(z, np.nan) for u in U[who, s, t]], float)  # noqa: E731
    log.say("ARMS (N, grid and ops may differ because the game evolves)")
    for r in live:
        c, P = r["who"][1], r["who"][3]
        z, q = ([np.mean(get(r["arm"], r["seed"], t, k)) for t in ts] for k in ("N", "learn_fwd_dev"))
        log.say(f"  {r['name']}: N mean {np.mean(z):.0f} (per task {min(z):.0f} to {max(z):.0f}) | grid {c.H}x{c.W} | active P {P} | N/P {np.mean(z) / P:.2f} | "
                f"ES ops total {r['ops'].split('total ')[1]} | ops of one development + its learning "
                f"{np.mean([np.mean(get(r['arm'], r['seed'], t, 'dev_ops')) for t in ts]):.4g} | learn/fwd_dev mean {np.mean(q):.3f} worst task {max(q):.3f}"
                + (" | LIFELONG: controls not like for like on running tasks" if c.lifelong else "")
                + cost_note({t: U[r["arm"], r["seed"], t] for t in ts}))
    for t in ts:
        log.say(f"TASK {t}{' HELD OUT' if a.heldout else ''}: raw mean over developments (sd), W against it")
        for r in live:
            k, f = (r["arm"], r["seed"], t), get(r["arm"], r["seed"], t)
            tx = [f"start {get('start', r['seed'], t).mean():+.4f} W {W(f, get('start', r['seed'], t), t):.2f}"]
            for z in ARMS[1:]:
                y = get(*k, z)
                tx.append(f"{z} {y.mean():+.4f} W {W(f, y, t):.2f}" if np.isfinite(y).all() else f"{z}: none, try-and-keep is off")
            log.say(f"  {r['name']}: final {f.mean():+.4f} ({f.std(ddof=1):.4f}) | " + " | ".join(tx) + (
                " | sparse / yoked not like for like" if U[k][0]["lifelong"] else ""))
    ready = []
    for arm in "GF":
        rs = [r for r in live if r["arm"] == arm]
        if len(rs) < len(SEEDS):
            bad = [r["name"] for r in runs if r["arm"] == arm and not r["who"]]
            log.say(f"VERDICT arm {arm}: undecided, {len(rs)} of {len(SEEDS)} finals" + (f", failed: {' '.join(bad)}" if bad else ""))
            continue
        ready.append(arm)
        ws = {t: [W(get(arm, r["seed"], t), get("start", r["seed"], t), t) for r in rs] for t in ts}
        life, off = any(r["who"][1].lifelong for r in rs), [r["name"] for r in rs if not r["who"][1].offer_tk]
        if a.heldout:
            for z in transfers(arm, ts, ws, {t: [W(get(arm, r["seed"], t), get(arm, r["seed"], t, ARMS[1]), t) for r in rs] for t in ts}, life):
                log.say(z)
            continue
        log.say(mean_verdict(f"LEARNED {arm}", ws, ts, "learned", "learned across tasks"))
        for t in ts:
            log.say("  {} {} (reported, not claimed): mean W(final, start) {:.3f} p {:.4f}".format(arm, t, *over_runs(ws[t])))
        if off:
            log.say(f"VERDICT WIRING {arm}: untested, no try-and-keep in {' '.join(off)}")
        else:
            log.say(mean_verdict(f"WIRING {arm}", {t: [W(get(arm, r["seed"], t), get(arm, r["seed"], t, ARMS[2]), t) for r in rs] for t in ts}, ts,
                                 "the grown wiring matters", "the grown wiring matters, across tasks",
                                 "not like for like (lifelong = 1), no claim" if life else ""))
    if a.heldout:
        log.say(game_helps([np.mean([W(get("G", s, t), get("F", s, t), t) for t in ts]) for s in SEEDS]) if len(ready) == 2 else
                "VERDICT GAME HELPS: undecided, a run failed")
        for arm in "GF":
            rs = [r for r in live if r["arm"] == arm]
            log.say(f"  {arm}: ES ops " + " ".join(r["ops"].split("total ")[1] for r in rs) + " | N "
                    + " ".join("%.0f" % np.mean([get(arm, r["seed"], t, "N").mean() for t in ts]) for r in rs) + " | learn/fwd_dev "
                    + " ".join("%.3f" % np.mean([get(arm, r["seed"], t, "learn_fwd_dev").mean() for t in ts]) for r in rs))
            for r in rs:
                n = cost_note({t: U[arm, r["seed"], t] for t in ts})
                if n:
                    log.say(f"  {r['name']}{n}")
    log.say(f"DONE multitask_score {'HELD OUT' if a.heldout else 'MEMBERS'}. All claims hold from this start genome; one ridge readout per speech group; N >> P is not met")


if __name__ == "__main__":
    main()
