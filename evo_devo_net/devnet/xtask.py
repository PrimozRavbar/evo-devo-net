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

from evo_devo_net.tasks2 import closedloop as CLP
from evo_devo_net.tasks2 import xtask as XT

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
    else:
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
        o = CL.episode_closed(theta, spec, c, ep_seed, test=test)
        raw = o["ret_val"]
        rt = o.get("ret_test")
        s0 = o.get("step0_ret_test")
    return raw, XT.norm(t, raw), o, rt, s0


def episode_xtask(theta, spec, cfg, ep_seed, test=False):
    assert (cfg.sq_fit, cfg.sq_val) == (600, 300), "xtask: seqcls members need the REFS protocol 600 / 300"
    ts = XT.members(cfg.xtasks) if test else XT.subset(cfg.xtasks, cfg.xt_k, ep_seed)
    out, sv, st, by, clip = {}, [], [], {}, 0.0
    for j, t in enumerate(ts):
        raw, s, o, rt, s0 = member_episode(theta, spec, cfg, t, ep_seed, test)
        out.update({f"raw_{t}": raw, f"s_{t}": s, f"N_{t}": o["N"], f"E_{t}": o["E"],
                    f"ld_{t}": o["learn"] / o["fwd_dev"]})
        sv.append(s)
        by[t] = (o["learn"], o["fwd_dev"])
        clip += o["clip_fwd"] if "clip_fwd" in o else o["fwd_score"]
        if test:
            out.update({f"test_{t}": rt, f"s_test_{t}": XT.norm(t, rt, test=True), f"step0_{t}": s0,
                        f"s_step0_{t}": XT.norm(t, s0, test=True)})
            st.append(XT.norm(t, rt, test=True))
        if j == 0:
            out.update({k: v for k, v in o.items() if k not in ("score", "acc_val", "acc_test")})
            Ns, Es = [o["N"]], [o["E"]]
        else:
            for k in SUM_KEYS + (tuple(z for z in o if z.startswith("offer_")) if cfg.offer_tk else ()):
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
