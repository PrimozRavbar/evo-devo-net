"""Multi-task ES, final measurement (docs/multitask_es.md). NO verdict here: the rule is written separately. TEST clips are read here only.
For the start genome (in the runs' start game) and the final genome of every run (<log>_theta.npy, in the game it decodes to): DEV fresh
developments on every ES member and on every held-out task. Development k uses the same seed for every genome, arm and task.
  grown            the net the policy grew, scored as in the ES
  CONTROL_sparse   sparse random net with that net's own N, positions, connections per HN and input channels per HN (drawn from the channels
                   its cell may hold); 3 settings, the best on separate choice data (speech: validation clips; closed loop: other start
                   states), then scored on the same data as grown
  CONTROL_yoked    same development, but the policy's decisions are permuted over synapses / candidates (trykeep.yoked). Only when the
                   decoded game has try-and-keep on.
Raw scores. Speech groups: ridge on --fit clips, alpha by 300 validation clips, accuracy on the whole TEST pool (chance 1/7).
Locomotion: mean return over EPS episodes (forward / backward pairs; standing still = 0). A game that evolved lifelong = 1 keeps calling
its policy while a closed-loop net is scored (grown only; the controls are frozen); its learn cost then includes those calls.
Usage: OMP_NUM_THREADS=1 python scripts/multitask_score.py --runs A.log,B.log --start S.npy --log D/SCORE.log   (resumable)"""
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

DEV, EPS, STREAM = 10, 20, 68_000                         # stream used nowhere else
ARMS = ("grown", "CONTROL_sparse", "CONTROL_yoked")


def read_run(path):
    """(name, base Cfg, GeneSpace or None, final genome, total ES flops as text). The run must be complete."""
    x = open(path).read().splitlines()
    conf = json.loads([z for z in x if z.startswith("config ")][-1][7:])
    names = {f.name for f in dataclasses.fields(G.Cfg)}
    if isinstance(conf["offer"], dict):                     # the config line logs the offer rule's details under this name
        conf["offer"] = conf["offer"]["M"]
    base = G.Cfg(**{k: tuple(v) if isinstance(v, list) else v for k, v in conf.items() if k in names})
    assert base.task == "xtask", path
    XT.check_es(base.xtasks, base.xt_rank)
    it = [z for z in x if re.match(r"it \d+ ", z)]
    assert it and int(it[-1].split()[1]) == conf["iters"] - 1 and any(z.startswith("TEST top parent") for z in x), f"{path}: not finished"
    gs = GG.GeneSpace(base) if conf.get("game_gene") else None
    assert gs is None or conf["game_gene"]["P_genome"] == gs.P, "genome size of another gene registry"
    return os.path.basename(path)[:-4], base, gs, np.load(path.replace(".log", "_theta.npy")), it[-1].split("cum ES flops ")[1].split(" | ")[0]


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


def unit(p, t, k, fit):
    th, cfg, sp, _ = p
    c, sd = XE.member_cfg(cfg, t), ep_seed(STREAM, 0, k)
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
    sel = []
    for s in R.CFGS:
        r = R.randomise(copy.deepcopy(base), s, 300 + k, own_mask=True)
        assert (r.N, r.edges(), int((r.wu != 0).sum())) == (out["N"], out["E"], out["E_in"])
        sel.append(score(r, t, sd, kw, fit, choice=True))
    b = int(np.argmax([x[1] for x in sel]))
    out.update(CONTROL_sparse=sel[b][0], sparse_setting=b, sparse_all=[x[0] for x in sel])
    if c.offer_tk:
        y = TK.yoked(c, sd, base.rec, k)
        assert y.N == out["N"]
        out.update(CONTROL_yoked=score(y, t, sd, kw, fit)[0], yoked_short=y.yk["short"], yoked_made=y.yk["made"])
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", required=True)
    p.add_argument("--start", required=True)
    p.add_argument("--log", required=True)
    p.add_argument("--fit", type=int, default=SQ.SQ_FIT)
    a = p.parse_args()
    log, runs = Log(a.log), [read_run(f) for f in a.runs.split(",")]
    keep = lambda b: {k: v for k, v in b.dict().items() if k != "xt_rank"}  # noqa: E731
    assert all(keep(r[1]) == keep(runs[0][1]) for r in runs), "the runs must share the start game, the members and the grid"
    assert len({r[0] for r in runs}) == len(runs)
    base = runs[0][1]
    who = {"start": play(np.load(a.start), base, None), **{n: play(g, b, gs) for n, b, gs, g, _ in runs}}
    ts = XT.members(base.xtasks, True)
    ts, held = ts + [t for t in XT.HELD_OUT if t not in ts], set(XT.HELD_OUT)
    log.say(f"multitask_score runs {a.runs} start {a.start} | {DEV} developments, {EPS} episodes, speech fit {a.fit} | held out: {' '.join(XT.HELD_OUT)}")
    for n, _, gs, _, fl in runs:
        log.say(f"RUN {n}: game gene {'on' if gs else 'off'} | ES cost, flops: {fl}")
    for n, (_, c, _, P) in who.items():
        log.say(f"GENOME {n}: active P {P} | game [{GG.short(c)}] lifelong {c.lifelong}")
    U = {}
    for t in ts:
        for n, q in who.items():
            U[n, t] = [log.unit(f"{n}_{t}_k{k}", lambda: unit(q, t, k, a.fit)) for k in range(DEV)]
            assert all(u["theta"] == sha(q[0]) and u["fit"] == a.fit for u in U[n, t]), f"{a.log} holds units of another genome or --fit: use a new --log"
    get = lambda n, t, z: np.array([u.get(z, np.nan) for u in U[n, t]], float)  # noqa: E731
    f = lambda x: f"{x.mean():+.4f} (sd {x.std(ddof=1):.4f})"  # noqa: E731
    d = lambda x, y: "{:+.4f} p {:.4f}".format(*ttest(x, y))  # noqa: E731
    es_ops = {"start": "0 (no ES)", **{r[0]: r[4].split("total ")[1] for r in runs}}
    log.say("ARMS (N, grid and ops may differ because the game evolves)")
    for n, (_, c, _, P) in who.items():
        z = [np.mean(get(n, t, "N")) for t in ts]
        log.say(f"  {n}: N mean {np.mean(z):.0f} (per task {min(z):.0f} to {max(z):.0f}) | grid {c.H}x{c.W} | active P {P} | N/P {np.mean(z) / P:.2f} | "
                f"ES ops total {es_ops[n]} | ops of one development + its learning {np.mean([np.mean(get(n, t, 'dev_ops')) for t in ts]):.4g}"
                + (" | LIFELONG: controls not like for like on closed-loop tasks" if c.lifelong else ""))
    for t in ts:
        log.say(f"TASK {t}{' HELD OUT' if t in held else ''} (paired over developments, one-sided p; not a verdict)")
        for n in who:
            g, s, y = (get(n, t, z) for z in ARMS)
            m = lambda z: np.mean(get(n, t, z))  # noqa: E731
            life = U[n, t][0]["lifelong"]
            log.say(f"  {n}: grown {f(g)}" + ("" if n == "start" else f" | - start {d(g, get('start', t, 'grown'))}")
                    + f" | CONTROL sparse random {f(s)}, grown - it {d(g, s)}"
                    + (f" | CONTROL yoked {f(y)}, grown - it {d(g, y)}, short repairs {sum(u['yoked_short'] for u in U[n, t])}/"
                       f"{sum(u['yoked_made'] for u in U[n, t])}" if np.isfinite(y).all() else " | CONTROL yoked: none, try-and-keep is off")
                    + f" | N {m('N'):.0f} E {m('E'):.0f} E_in {m('E_in'):.0f} | learn/fwd_dev {m('learn_fwd_dev'):.3f} max "
                    f"{get(n, t, 'learn_fwd_dev').max():.3f}" + (f" LIFELONG, {m('learn_fwd_dev_with_scoring'):.3f} with the calls while scored, controls not like for like" if life else ""))
    log.say("DONE multitask_score")


if __name__ == "__main__":
    main()
