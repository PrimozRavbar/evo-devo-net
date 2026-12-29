"""CONTROL measurement, no learning, no ES, no TEST: what one genome costs and how much random policies differ on each member task of
--task xtask (game: try-and-keep, look and range on, 16x16). Per task: one development + frozen scoring exactly as in the ES.
  start : the evolved start genome (gsc_best, never trained on these tasks), 2 episode seeds: seconds, learn/fwd_dev, raw score
  random: 24 random policies x the same 2 seeds: score spread, repeat correlation between the two seeds (each seed is a new
          development and new start states, what the ES re-scoring sees), share of policies whose mean of 2 is above 0
Raw scores: locomotion = mean return over forward / backward pairs; speech = val accuracy (chance 1/7 for a word group).
Usage: OMP_NUM_THREADS=1 python scripts/task_check.py --tasks cheetah_fb,walker_fb --log runs/loco/CHECK.log [--policies 24]"""
import argparse
import dataclasses
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tryandkeep_speech as S  # noqa: E402
from evo_devo_net.devnet import closed as C  # noqa: E402
from evo_devo_net.devnet import game as G  # noqa: E402
from evo_devo_net.devnet import xtask as XE  # noqa: E402
from evo_devo_net.genome.es import centred_ranks, ep_seed  # noqa: E402
from evo_devo_net.tasks2 import closedloop as CLP  # noqa: E402
from evo_devo_net.tasks2 import loco as LO  # noqa: E402
from evo_devo_net.tasks2 import xtask as XT  # noqa: E402

STREAM = 67_000


def rank(x):
    """Spearman, ties averaged."""
    return float(np.corrcoef(*[centred_ranks(v) for v in x.T])[0, 1])


def random_policy(i):
    """The random policies of tryandkeep_speech.theta for the old outputs, the same kind of draw for the look / range outputs (their
    biases 0). S.theta cannot be called on the longer layout: it writes the accept bias at a fixed position."""
    on, S.CFG = S.CFG, dataclasses.replace(S.CFG, look=0, offer_range=0)
    try:
        old, _, sc = S.theta(i)
    finally:
        S.CFG = on
    sp, rng = G.spec_for(on), np.random.default_rng([4849, i])
    th = np.concatenate([sc * rng.standard_normal(s).ravel() / np.sqrt(s[0]) if len(s) == 2 else np.zeros(s) for s in sp.shapes])
    at = np.rint(sp.map_theta(np.arange(1.0, old.size + 1)) - sp.map_theta(np.zeros(old.size))).astype(int)      # position + 1 of each old number
    assert sorted(at[at > 0]) == list(range(1, old.size + 1)) and th.size == sp.P
    th[at > 0] = old[at[at > 0] - 1]
    return th


def same_net(th, sp, c, sd, want):
    """The net of closed.episode_closed grown again (its score must be the same), then scored on new start states."""
    n_out, (ds, rs) = CLP.TASKS[c.task]["n_out"], G.data_seeds(sd)
    kw = dict(body=LO.draw_body(c.task, sd), ep_len=c.loco_len)
    net = G.Net(c, sd)
    C.live(net, CLP.make(c.task, ds, **kw), c.T_d, None, n_out, th, sp)
    net.frozen_flag = True
    x = [float(np.mean(C.live(net, CLP.make(c.task, s, **kw), 0, c.n_val, n_out)[0])) for s in (rs, rs ^ 1)]
    assert x[0] == want
    return x[1]


def play(th, t, k, again=False):
    c = XE.member_cfg(dataclasses.replace(S.CFG, sq_fit=S.SEL_FIT, sq_val=S.SEL_VAL), t)
    sp, sd, t0 = G.spec_for(c), ep_seed(STREAM, 0, k), time.process_time()
    th = sp.map_theta(th)
    o = G.episode_seqcls(th, sp, c, sd) if t in XT.SEQCLS else C.episode_closed(th, sp, c, sd)
    s = time.process_time() - t0
    more = dict(raw_new_starts=same_net(th, sp, c, sd, o["ret_val"])) if again and t in LO.TASKS else {}
    return dict(raw=o[f"acc_val_{t}"] if t in XT.SEQCLS else o["ret_val"], ratio=o["learn"] / o["fwd_dev"], learn=o["learn"],
                fwd_dev=o["fwd_dev"], clip=o.get("clip_fwd", o.get("fwd_score")), readout=o["readout"], N=o["N"], E=o["E"],
                s=s, **more)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tasks", required=True)
    p.add_argument("--log", required=True)
    p.add_argument("--policies", type=int, default=24)
    p.add_argument("--start", default="runs/trykeep/gsc_best_theta.npy")
    a = p.parse_args()
    S.CFG = dataclasses.replace(S.CFG, look=1, offer_range=1)
    log, ts = S.K.Log(a.log), a.tasks.split(",")
    log.say(f"task_check tasks {a.tasks} policies {a.policies} start {a.start} cpu seconds, 1 process")
    tot = []
    for t in ts:
        u = [log.unit(f"{t}_start_{k}", lambda: play(np.load(a.start), t, k)) for k in (0, 1)]
        tot.append(np.mean([[x[z] for z in ("s", "learn", "fwd_dev", "clip", "readout")] for x in u], 0))
        log.say(f"START {t}: {tot[-1][0]:.1f} s per genome | learn/fwd_dev {' '.join('%.3f' % x['ratio'] for x in u)} | raw "
                f"{' '.join('%+.4f' % x['raw'] for x in u)} | N {u[0]['N']} E {u[0]['E']}")
        if a.policies:
            r = [[log.unit(f"{t}_p{i}_{k}", lambda: play(random_policy(i), t, k, True)) for k in (0, 1)] for i in range(a.policies)]
            x, q = np.array([[v["raw"] for v in y] for y in r]), np.array([[v["ratio"] for v in y] for y in r])
            w = np.array([[(v["raw"], v["raw_new_starts"]) for v in y] for y in r]).reshape(-1, 2) if t in LO.TASKS else None
            same = "" if w is None else f", same net on new starts {np.corrcoef(w.T)[0, 1]:+.2f} rank {rank(w):+.2f}"
            log.say(f"RANDOM {t}: {a.policies} policies raw sd {x[:, 0].std():.4f} / {x[:, 1].std():.4f} median {np.median(x):+.4f} min "
                    f"{x.min():+.4f} max {x.max():+.4f} | exactly 0: {(x == 0).mean():.2f} | repeat corr (new development and starts) {np.corrcoef(x.T)[0, 1]:+.2f} rank {rank(x):+.2f}{same} | mean of 2 above 0: "
                    f"{(x.mean(1) > 0).mean():.2f} | learn/fwd_dev median {np.median(q):.3f} max {q.max():.3f} | >= 2: "
                    f"{(q >= 2).any(1).mean():.2f} | s median {np.median([v['s'] for y in r for v in y]):.1f}")
    z = np.sum(tot, 0)
    log.say(f"ALL {len(ts)} tasks together, start genome, one evaluation: {z[0]:.1f} s | learn/fwd_dev {z[1] / z[2]:.3f} | flops: development "
            f"forward {z[2]:.3g} learn {z[1]:.3g} scoring forward {z[3]:.3g} readout {z[4]:.3g}")


if __name__ == "__main__":
    main()
