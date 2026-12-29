"""--task xtask: one genome, one cross-task ES fitness over seqcls and closed-loop members (tasks2/xtask.py).

Each evaluated member gets its OWN development from the seed net with the same decoded game and policy
(the per-member Cfg differs only in the task and the fixed I/O layout rules of tasks2/xtask: in_C, motor
seeds, closed-loop input-column clamp, scored episodes). Members are scored exactly as their single-task
episodes: seqcls via game.episode_seqcls (one member; dev net + ridge, frozen scoring asserts), closed loop
via closed.episode_closed (motor HNs = actions; frozen unless the lifelong gene is on). Fitness = mean over
the evaluated members of s_t = (score_t - RAND_t) / (BP_t - RAND_t). Counts (fwd, fwd_dev, obs, pol,
learn, readout, calls, ...) are summed over members; the normalisation arithmetic (3 flops per member + 1)
is added to readout. Per-member keys: s_<t>, raw_<t>, N_<t>, E_<t> (+ test_<t>, s_test_<t>, step0_<t>)."""
import dataclasses

import numpy as np

from evo_devo_net.genome.es import centred_ranks
from evo_devo_net.tasks2 import chaos as CH
from evo_devo_net.tasks2 import closedloop as CLP
from evo_devo_net.tasks2 import loco as LO
from evo_devo_net.tasks2 import xtask as XT

from . import chaos_game as CG
from . import closed as CL
from . import game as G
from . import look as LK
from . import reach as RG

SUM_KEYS = ("fwd", "fwd_dev", "obs", "pol", "learn", "readout", "calls", "obs_syn", "pol_syn", "n_syn",
            "gate_evals", "gate_fires", "gate_fl", "hn_steps", "fail")


def member_cfg(cfg, t):
    io = dict(task=t, in_C=XT.IN_C[t])
    if t in XT.SEQCLS:
        io.update(task="seqcls", tasks=t)
    elif t not in CH.TASKS:
        io.update(n_seed_out=max(XT.N_SEED_OUT, CLP.TASKS[t]["n_out"]), out_cols=1, n_val=XT.NVAL[t],
                  in_cols=max(1, min(cfg.in_cols, cfg.W - 2)))
    return dataclasses.replace(cfg, **io)


def member_episode(theta, spec, cfg, t, ep_seed, test=False):
    """(raw score, normalised score, out dict, raw test, step0 raw) of one member."""
    c = member_cfg(cfg, t)
    if t in XT.SEQCLS:
        o = G.episode_seqcls(theta, spec, c, ep_seed, test=test)
        raw = o[f"acc_val_{t}"]
        rt = o.get(f"acc_test_{t}")
        s0 = o.get(f"step0_acc_test_{t}")
        o["N"], o["E"] = o[f"N_{t}"], o[f"E_{t}"]
    else:
        o = (CG.episode_chaos if t in CH.TASKS else CL.episode_closed)(theta, spec, c, ep_seed, test=test)
        raw = o["ret_val"]
        rt = o.get("ret_test")
        s0 = o.get("step0_ret_test")
    return raw, XT.norm(t, raw), o, rt, s0


def rank_scores(res, n_cand, dead=0.0):
    """--xt-rank 1. res: the results of n_cand candidates x K evaluations, in (candidate, evaluation) order; every candidate plays the same
    members in evaluation k. Per evaluation and member the candidates are ranked by raw score (centred ranks in [-0.5, 0.5], ties
    averaged). A candidate's score = mean over members of its mean rank over the evaluations of that member: each member counts once,
    however many evaluations it has. dead (--xt-dead): a locomotion return within +/- dead counts as 0 (the logged raw scores do not
    change)."""
    K, by = len(res) // n_cand, {}
    for k in range(K):
        rs = res[k::K]
        assert all(r["members"] == rs[0]["members"] for r in rs)
        for t in rs[0]["members"]:
            raw = np.array([r[f"raw_{t}"] for r in rs], float)
            assert np.isfinite(raw).all()
            if t in LO.TASKS:
                raw = np.where(np.abs(raw) <= dead, 0.0, raw)
            by.setdefault(t, []).append(centred_ranks(raw))
    return np.mean([np.mean(v, 0) for v in by.values()], 0)


def plan(xtasks, seeds, loco_seeds):
    """Members of each evaluation of an iteration: locomotion in the first loco_seeds ones, every other member in the first seeds ones."""
    ts = XT.members(xtasks, True)
    p = [tuple(t for t in ts if k < (loco_seeds if t in LO.TASKS else seeds)) for k in range(max(seeds, loco_seeds))]
    return [x for x in p if x]


def rank_flops(n_cand, n_ranks):
    """Sorting n_cand raw scores, averaging ties, centring, summing: once per member and seed."""
    return n_ranks * n_cand * (np.ceil(np.log2(n_cand)) + 5)


def raw_str(res, n_cand):
    """Log: every candidate's raw score per member, mean over seeds, in candidate order (parents first)."""
    K = len(res) // n_cand
    ts = sorted({t for r in res for t in r["members"]})
    return " | raw per candidate " + " ".join(
        f"{t} [" + " ".join("%.4g" % np.mean([r[f"raw_{t}"] for r in res[j * K:(j + 1) * K] if f"raw_{t}" in r] or [np.nan])
                            for j in range(n_cand)) + "]" for t in ts)


def members_of(cfg, ep_seed, test=False, only=None):
    ts = XT.members(cfg.xtasks, cfg.xt_rank) if test else XT.subset(cfg.xtasks, cfg.xt_k, ep_seed, cfg.xt_rank)
    return ts if only is None else list(only)


def episode_xtask(theta, spec, cfg, ep_seed, test=False, only=None):
    """only: the members to play (--xt-loco-seeds, see plan), else all / the --xt-k subset."""
    assert (cfg.sq_fit, cfg.sq_val) == (600, 300), "xtask: seqcls members need the REFS protocol 600 / 300"
    ts = members_of(cfg, ep_seed, test, only)
    return merge(ts, (member_episode(theta, spec, cfg, t, ep_seed, test) for t in ts), cfg.offer_tk, test)


def merge(ts, parts, offer_tk, test=False):
    """One evaluation from its members' episodes (parts: member_episode results, in the order of ts)."""
    out, sv, st, by, clip = {}, [], [], {}, 0.0
    for j, (t, (raw, s, o, rt, s0)) in enumerate(zip(ts, parts)):
        out.update({f"raw_{t}": raw, f"s_{t}": s, f"N_{t}": o["N"], f"E_{t}": o["E"],
                    f"ld_{t}": o["learn"] / o.get("fwd_plain", o["fwd_dev"])})
        sv.append(s)
        by[t] = (o["learn"], o.get("fwd_plain", o["fwd_dev"]))
        clip += o["clip_fwd"] if "clip_fwd" in o else o["fwd_score"]
        if test:
            out.update({f"test_{t}": rt, f"s_test_{t}": XT.norm(t, rt, test=True), f"step0_{t}": s0,
                        f"s_step0_{t}": XT.norm(t, s0, test=True)})
            st.append(XT.norm(t, rt, test=True))
        if j == 0:
            out.update({k: v for k, v in o.items() if k not in ("score", "acc_val", "acc_test")})
            Ns, Es = [o["N"]], [o["E"]]
        else:
            for k in SUM_KEYS + (tuple(z for z in o if z.startswith("offer_")) if offer_tk else ()):
                if k in o:
                    out[k] = out.get(k, 0) + o[k]
            for k, m in (("look", LK.merge), ("reach", RG.merge)):
                if o.get(k) is not None:
                    out[k] = m([out[k], o[k]])
            Ns.append(o["N"])
            Es.append(o["E"])
    out["readout"] = out.get("readout", 0.0) + 3 * len(ts) + 1
    out.update(N=int(round(np.mean(Ns))), E=int(round(np.mean(Es))), members=ts, learn_by_task=by, clip_fwd=clip,
               score=float(np.mean(sv)), s_val=float(np.mean(sv)))
    if test:
        out.update(s_test=float(np.mean(st)), s_step0_test=float(np.mean([out[f"s_step0_{t}"] for t in ts])))
    return out
