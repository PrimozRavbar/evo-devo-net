"""ES on the shared policy of game G1 (evo_devo_net/devnet). elite_ga as in the genome runs:
rs-init (best min over 2 seeds of R random genomes), then (mu+lambda) antithetic children,
parents re-scored each generation on that generation's shared data seeds.
Example: python train_devnet.py --iters 15 --rs-init 32 --pairs 16 --ga-mu 4 --sigma 0.05 \
  --eval-seeds 2 --seed 0 --log runs/devnet/g1_s0.log
--task iclreg (in-context regression, tasks2/icl.py): fitness -NMSE val; TEST line: nmse_test,
nmse_val, step0 nmse_test, N, E, P, N/P, learn/fwd_dev breakdown.
--task dyck (bounded Dyck, tasks2/dyck.py): fitness val accuracy; TEST line: acc_test, acc_val,
step0 acc_test, same breakdown.
--task parity (delayed n-bit parity, tasks2/parity.py): as dyck.
--task charlm (tiny Shakespeare next char, tasks2/charlm.py): fitness val accuracy (ridge on states);
it lines also log bpc_val, input-group coverage and the input-active fraction; TEST line: acc_test,
bpc_test, step0 acc_test, same breakdown, CONTROL refs. Use with --in-vec --in-layout group --in-C 5.
--task smnist | psmnist | sfmnist | multi (--tasks smnist,psmnist,sfmnist; tasks2/smnist.py): 784 pixel
steps, din 1; fitness val accuracy of a ridge on [final, mean] state (2000 fit / 1000 val); multi =
one separate development per member with the same genome, fitness = mean member val accuracy.
TEST: ridge fit on 20000, full 10k test, per-member acc_test and step0. Use --in-vec (layout full).
--task suite (--suite iclreg,dyck,parity): one development per evaluation on the interleaved member
streams; fitness = mean normalised s over the members (tasks2/suite_ref.py); it lines log per-task
val loss and s of the top parent; TEST scores every member on its fixed test seed.
--task forage (food/poison foraging, tasks2/forage.py): fitness = mean closed-loop val trial score;
TEST line: score_test, r2_val (fit R^2), teacher/blind references, step0 score_test, same breakdown.
--scale-fit "16,32": every evaluation develops and scores the SAME theta on each listed grid (same
perturbation, same eval seeds); fitness = mean over sizes of the per-size fitness. Per size s (base
grid = --H, --W): H = W = s, in_cols = round(in_cols * s / H), T_d = round(T_d * (s / H)**2) (area
scaling: same development steps per cell, so N can fill the bigger grid; K, WIN unchanged, so calls
per HN are unchanged). Every it line ends with per-size top-parent val and N; the top_parent/top
fields before it are the size-mean fitness and the first size's top parent; learn/fwd_dev sums
learn and dev-forward over all sizes. The final TEST line appends TEST at every size.
--fit-refine S (task charlm, regime A, USER-approved): per evaluation develop (numpy, no grad), export
to torch, BPTT-refine recurrent (fixed mask) + input weights + biases + linear readout for S Adam steps
(--refine-seq, --refine-batch, --refine-lr; fixed, no schedule), fitness = val accuracy after
refinement (tasks2/charlm_refine.py; refined weights discarded, never fed back; seeds from the
episode seed, identical for every candidate of an iteration). --fit-refine-mix w: fitness =
(1 - w) refined val + w ridge val (w = 0: ridge skipped). --refine-sizes "16": only these scale-fit
sizes are evaluated for fitness (default all); the final TEST runs every size (refined + ridge).
it lines add: refine_val / ridge_val of the top parent, (a) learn_dev/fwd_dev, (b) refine_fl per
eval (S (3 F batch seq + 10 params)) + eval fwd, (c) cum ES cost = sum over evals of development
(fwd_dev + learn_dev) + refinement (train + val fwd) FLOPs + ES update.
--init-theta PATH: warm start (genome inheritance) from parents[0] of a *_ckpt.npz or a *_theta.npy;
P must match. rs-init is skipped when given; a resume checkpoint of this log takes precedence."""
import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from evo_devo_net.devnet import closed as CL_GAME
from evo_devo_net.devnet import game as G
from evo_devo_net.tasks2 import closedloop as CLP
from evo_devo_net.devnet import gamegene as GGM
from evo_devo_net.genome.es import EliteGA, ep_seed, rs_pick

_C = {}


def size_cfgs(cfg, scale_fit):
    """One Cfg per --scale-fit size (base cfg when empty); see module doc for the scaling."""
    if not scale_fit:
        return [cfg]
    out = []
    for sz in [int(x) for x in scale_fit.split(",") if x.strip()]:
        f = sz / cfg.H
        out.append(G.Cfg(**{**cfg.dict(), "H": sz, "W": sz, "in_cols": max(1, int(round(cfg.in_cols * f))),
                            "T_d": int(round(cfg.T_d * f * f))}))
    assert out, scale_fit
    return out


def load_init_theta(path, P, spec=None):
    """parents[0] of a *_ckpt.npz, or a *_theta.npy; P must match. With spec (--mi): a theta of
    the same game without --mi (size spec.P_base) is mapped by spec.map_theta (declared: every old
    param keeps its index, the --mi params are appended with spec.mi_init()); any other P refused."""
    th = np.load(path)["parents"][0] if path.endswith(".npz") else np.load(path)
    th = np.asarray(th, np.float64).ravel()
    if spec is not None and (spec.mi or spec.offer or spec.tc) and th.size == spec.P_base:
        return spec.map_theta(th)
    if spec is not None and th.size in spec.older:
        return spec.map_theta(th)
    if th.size != P:
        raise ValueError(f"--init-theta {path}: P {th.size} != spec P {P}")
    return th


def refine_cfg(a, cfgs):
    """--fit-refine settings: S, mix, seq, batch, lr, sizes = set of scale-fit size indices."""
    if a.fit_refine and cfgs[0].task != "charlm":
        raise ValueError("--fit-refine: task charlm only")
    want = [int(x) for x in a.refine_sizes.split(",") if x.strip()]
    sizes = {i for i, c in enumerate(cfgs) if not want or c.H in want}
    if want and len(sizes) != len(want):
        raise ValueError(f"--refine-sizes {a.refine_sizes} not all in the scale-fit sizes")
    return dict(S=int(a.fit_refine), mix=float(a.fit_refine_mix), seq=a.refine_seq, batch=a.refine_batch,
                lr=a.refine_lr, sizes=sizes)


def test_score(cfg, r):
    """(name, value) of the task's main TEST score."""
    k = {"iclreg": "nmse_test", "dyck": "acc_test", "parity": "acc_test", "forage": "score_test",
         "suite": "s_test", "mg": "vpt_inst_test", "charlm": "acc_test", "smnist": "acc_test", "psmnist": "acc_test",
         "sfmnist": "acc_test", "multi": "acc_test", "shd": "acc_test", "seqcls": "acc_test", "xtask": "s_test",
         **{t: "ret_test" for t in CLP.TASKS}}.get(cfg.task, "acc_test" if cfg.task.startswith("pop")
                                                       else "nrmse_test")
    return k, r[k]


def charlm_conf():
    from evo_devo_net.tasks2 import charlm as CL
    return {"charlm_vocab_perm_seed": CL.VOCAB_PERM_SEED, "charlm_vocab_perm": CL.data()[4].tolist(),
            "charlm_split": f"fit {CL.N_FIT} val {CL.N_VAL} test {CL.N_TEST} wash {CL.WASH}",
            "charlm_refs": CL.REFS,
            "charlm_note": "in-layout full (not used): genome stalls at din 65, N 18-20 (16x16) / 50-58 (32x32)"}


def mi_conf(spec):
    """Declared --mi init values (log config line)."""
    from evo_devo_net.devnet.policy import MI_G_MAX, MI_TAG_B0
    return {"mi_init": {"P_base": spec.P_base, "n_mi": spec.n_mi, "tag_wire_logit_bias": MI_TAG_B0,
                        "tag_flip_logit_bias": MI_TAG_B0, "zg_bias": 0.0, "all_mi_weights": 0.0,
                        "g_init_every_HN": 0.0, "g_range": [-MI_G_MAX, MI_G_MAX],
                        "g_path": "SET_BIAS sets g = 2 tanh(z_g) (appended HN-head output)",
                        "tag_wire": "op-head tag-B prob, one CRN uniform per new synapse (TAG_KEY)",
                        "tag_flip": "syn head at EDIT_SYN, per synapse (TFLIP_KEY); CUT/DIE -> A",
                        "forward": "pre = (a + b + g a b) [* gates] + bias; a, b = A/B-tagged drive sums"}}


def tc_conf(spec):
    """Declared --twocomp init values and rules (log config line)."""
    from evo_devo_net.devnet.policy import TC_R0, TC_R_DEC, TC_TAG_B0
    return {"twocomp_init": {"P_base": spec.P_base, "n_appended": spec.n_mi, "all_tc_weights": 0.0,
                             "tag_wire_logit_bias": TC_TAG_B0, "tag_flip_logit_bias": TC_TAG_B0,
                             "tag_prob": "max(0, tanh(z)) -> exactly 0 at init (no c-tag possible)",
                             "zr_bias": 0.0, "r_map": f"r = {TC_R0} * 10**({TC_R_DEC} tanh(z_r)), range [0.005, 0.5]",
                             "r_init_every_HN": TC_R0, "r_path": "SET_BIAS sets r from z_r (appended HN-head output)",
                             "c_update": "c += r (x - c) after x, every step (3 flops/HN fwd); c = 0 at newborn / episode start",
                             "tag_wire": "op-head c-tag prob, one CRN uniform per new synapse (TC_TAG_KEY)",
                             "tag_flip": "syn head at EDIT_SYN, per recurrent synapse (TC_FLIP_KEY); CUT/DIE -> x",
                             "forward": "presynaptic read = c_src on c-tagged synapses (drive and gate), else x_src; "
                                        "+1 flop per c-tagged synapse", "readout": "x only",
                             "warm_start": "old params keep their index; appended = tc_init (identical start)"}}


def offer_conf(spec):
    """Declared --offer constants and warm-start mapping (log config line)."""
    from evo_devo_net.devnet.policy import OFFER_ACC_B0, OFFER_INIT_SEED
    return {"offer": {"M": G.OFFER_M, "split_local_long_input": list(G.OFFER_SPLIT), "lam": G.OFFER_LAM,
                      "tries_per_cand": G.OFFER_TRIES, "feat": spec.offer_feat, "P_base": spec.P_base,
                      "n_appended": spec.n_mi, "init": f"Vo, Vout ~ N(0,1)/sqrt(fan_in) seed {OFFER_INIT_SEED}, "
                      f"accept bias {OFFER_ACC_B0}, weight bias 0", "outside_input_region": "6 local + 2 long",
                      "WIRE": "played as NOOP", "dopamine_feature": 0.0,
                      "warm_start": "declared non-identical continuation: old params keep their index"}}


def _init(cfgs, rcfg=None, gg=0):
    if not isinstance(cfgs, (list, tuple)):
        cfgs = [cfgs]
    _C["cfgs"] = list(cfgs)
    _C["refine"] = rcfg or {}
    _C["specs"] = [G.spec_for(c) for c in cfgs]
    _C["gg"] = GGM.GeneSpace(cfgs[0]) if gg else None     # --game-gene


def _work(job):
    th, s, test = job[:3]
    si = job[3] if len(job) > 3 else 0
    _C["cfg"], _C["spec"] = _C["cfgs"][si], _C["specs"][si]
    if _C.get("gg") is not None:                     # --game-gene: decode q -> game, extract theta
        th, _C["cfg"], _C["spec"] = _C["gg"].resolve(th, _C["cfgs"][si])
    if _C["cfg"].task == "mg":
        return G.episode_mg(th, _C["spec"], _C["cfg"], s, test=test)
    if _C["cfg"].task == "iclreg":
        return G.episode_icl(th, _C["spec"], _C["cfg"], s, test=test)
    if _C["cfg"].task == "dyck":
        return G.episode_dyck(th, _C["spec"], _C["cfg"], s, test=test)
    if _C["cfg"].task == "charlm":
        rc = _C.get("refine") or {}
        if rc.get("S", 0) > 0 and (test or si in rc["sizes"]):
            from evo_devo_net.tasks2 import charlm_refine as CR
            post = CR.make_post(rc["S"], s, rc["mix"], rc["seq"], rc["batch"], rc["lr"], test)
            return G.episode_charlm(th, _C["spec"], _C["cfg"], s, test=test, post=post,
                                    ridge=test or rc["mix"] > 0)
        return G.episode_charlm(th, _C["spec"], _C["cfg"], s, test=test)
    if _C["cfg"].task in ("smnist", "psmnist", "sfmnist", "multi"):
        return G.episode_smnist(th, _C["spec"], _C["cfg"], s, test=test)
    if _C["cfg"].task == "shd":
        return G.episode_shd(th, _C["spec"], _C["cfg"], s, test=test)
    if _C["cfg"].task == "xtask":
        from evo_devo_net.devnet import xtask as XTG
        s, only = s if isinstance(s, tuple) else (s, None)               # (seed, members): --xt-loco-seeds
        if len(job) > 4:                                                 # one member only, see run()
            return XTG.member_episode(th, _C["spec"], _C["cfg"], job[4], s, test), _C["cfg"].offer_tk
        return XTG.episode_xtask(th, _C["spec"], _C["cfg"], s, test=test, only=only)
    if _C["cfg"].task == "seqcls":
        return G.episode_seqcls(th, _C["spec"], _C["cfg"], s, test=test)
    if _C["cfg"].task == "parity":
        return G.episode_parity(th, _C["spec"], _C["cfg"], s, test=test)
    if CLP.is_closed(_C["cfg"].task):
        return CL_GAME.episode_closed(th, _C["spec"], _C["cfg"], s, test=test)
    if _C["cfg"].task == "forage":
        return G.episode_forage(th, _C["spec"], _C["cfg"], s, test=test)
    if _C["cfg"].task == "suite":
        return G.episode_suite(th, _C["spec"], _C["cfg"], s, test=test)
    if _C["cfg"].task.startswith("pop"):
        return G.episode_pop(th, _C["spec"], _C["cfg"], s, test=test)
    return G.episode(th, _C["spec"], _C["cfg"], s, test=test, mc=test)


def run_skip(pool, jobs, xcfg, limit):
    """--skip-costly 1: one evaluation per genome. Every genome plays its first member; the others start only if learn/fwd_dev stays below
    the limit (--max-learn, worst member). A genome at or over it is ineligible whatever the rest gives. The top parent (job 0) plays all."""
    from concurrent.futures import FIRST_COMPLETED, wait
    from evo_devo_net.devnet import xtask as XTG
    ts = XTG.members_of(xcfg, jobs[0][1], jobs[0][2])
    got, owner, over = [{} for _ in jobs], {}, set()

    def start(j, members):
        for t in members:
            owner[pool.submit(_work, (*jobs[j][:3], jobs[j][3] if len(jobs[j]) > 3 else 0, t))] = (j, t)
    for j in range(len(jobs)):
        start(j, ts if j == 0 else ts[:1])
    left = set(owner)
    while left:
        done, left = wait(left, return_when=FIRST_COMPLETED)
        for f in done:
            j, t = owner[f]
            if f.cancelled():
                continue
            got[j][t] = f.result()
            o = got[j][t][0][2]
            if j and o["learn"] / o.get("fwd_plain", o["fwd_dev"]) >= limit:
                over.add(j)
                [g.cancel() for g in left if owner[g][0] == j]
            elif j and t == ts[0]:
                n = set(owner)
                start(j, ts[1:])
                left |= set(owner) - n
    assert all(len(g) == len(ts) or j in over for j, g in enumerate(got))
    return [XTG.merge([t for t in ts if t in g], [g[t][0] for t in ts if t in g], next(iter(g.values()))[1], j[2]) for j, g in zip(jobs, got)]


def eligible_ranks(res, limit, dead=0.0):
    """--skip-costly: rank scores among the genomes below the limit only; the others get the lowest score. One eligible genome: 0."""
    from evo_devo_net.devnet import xtask as XTG
    ok = [j for j, x in enumerate(res) if GGM.worst_ratio([x]) < limit]
    sc = np.full(len(res), -0.5)
    if ok:
        sc[ok] = XTG.rank_scores([res[j] for j in ok], len(ok), dead) if len(ok) > 1 else 0.0
    return sc


def run(pool, jobs, xcfg=None, limit=0.0):
    """xcfg (--task xtask): every member of an evaluation is its own job, so one slow genome keeps all workers busy; same results.
    limit > 0 (--skip-costly 1): run_skip."""
    if limit > 0:
        return run_skip(pool, jobs, xcfg, limit)
    if pool and xcfg is not None:
        from evo_devo_net.devnet import xtask as XTG
        ts = [XTG.members_of(xcfg, *((j[1][0], j[2], j[1][1]) if isinstance(j[1], tuple) else (j[1], j[2]))) for j in jobs]
        r = iter(pool.map(_work, [(*j[:3], j[3] if len(j) > 3 else 0, t) for j, tt in zip(jobs, ts) for t in tt], chunksize=1))
        out = []
        for j, tt in zip(jobs, ts):
            p = [next(r) for _ in tt]
            out.append(XTG.merge(tt, [x for x, _ in p], p[0][1], j[2]))
        return out
    return list(pool.map(_work, jobs)) if pool else [_work(j) for j in jobs]


def main():
    p = argparse.ArgumentParser()
    for k, v in G.Cfg().dict().items():
        names = ["--" + k.replace("_", "-")] + (["--win"] if k == "WIN" else [])
        p.add_argument(*names, dest=k, type=type(v), default=v)
    p.add_argument("--iters", type=int, default=15)
    p.add_argument("--rs-init", type=int, default=32)
    p.add_argument("--init-scale", type=float, default=1.0)
    p.add_argument("--pairs", type=int, default=16)
    p.add_argument("--ga-mu", type=int, default=4)
    p.add_argument("--sigma", type=float, default=0.05)
    p.add_argument("--eval-seeds", type=int, default=2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--log", default="")
    p.add_argument("--resume", type=int, default=1)
    p.add_argument("--save-parents", dest="save_parents", type=int, default=0,
                   help="1: after every iteration write the parents, best first, to <log>_parents/it<k>.npy (log only)")
    p.add_argument("--scale-fit", dest="scale_fit", default="", help='e.g. "16,32" (see doc)')
    p.add_argument("--init-theta", dest="init_theta", default="", help="*_ckpt.npz or *_theta.npy")
    p.add_argument("--init-parents", dest="init_parents", default="",
                   help="*.npz with 'parents' (ga_mu, P): iteration 0 uses exactly these parents (no --init-theta, no rs-init)")
    p.add_argument("--fit-refine", dest="fit_refine", type=int, default=0, help="BPTT steps (charlm, see doc)")
    p.add_argument("--fit-refine-mix", dest="fit_refine_mix", type=float, default=0.0)
    p.add_argument("--refine-sizes", dest="refine_sizes", default="", help='e.g. "16" (default: all)')
    p.add_argument("--refine-seq", dest="refine_seq", type=int, default=100)
    p.add_argument("--refine-batch", dest="refine_batch", type=int, default=32)
    p.add_argument("--refine-lr", dest="refine_lr", type=float, default=2e-3)
    p.add_argument("--game-gene", dest="game_gene", type=int, default=0, help="1: evolve the game (gamegene.py)")
    p.add_argument("--skip-costly", dest="skip_costly", type=int, default=0, help="1: a genome at or over --max-learn on one member does "
                   "not play the others, and only the genomes below the limit are ranked")
    p.add_argument("--xt-dead", dest="xt_dead", type=float, default=0.0, help="--xt-rank: a locomotion return within +/- this counts "
                   "as 0 in the ranks (the logged raw scores do not change)")
    p.add_argument("--xt-loco-seeds", dest="xt_loco_seeds", type=int, default=0, help="--xt-rank: developments per candidate and "
                   "iteration on each locomotion member; 0: --eval-seeds, which the other members always use")
    p.add_argument("--max-learn", dest="max_learn", type=float, default=-1.0, help="a genome with learn/fwd_dev >= this on any task "
                   "ranks below every eligible one; 0: off; default 2.0 for --game-gene on a try-and-keep base, else off")
    p.add_argument("--gg-sigma", dest="gg_sigma", type=float, default=0.3, help="ES sigma of the game gene q")
    p.add_argument("--gf-sigma", dest="gf_sigma", type=float, default=0.0, help="ES sigma of the evolved game functions (0: --sigma)")
    a = p.parse_args()
    cfg = G.Cfg(**{k: getattr(a, k) for k in G.Cfg().dict()})
    if cfg.task == "seqcls" and not os.environ.get("SEQCLS_ANY_PROTOCOL"):   # fitness refs need the same protocol
        from evo_devo_net.tasks2 import seqcls as SQ
        assert (cfg.sq_fit, cfg.sq_val) == (SQ.SQ_FIT, SQ.SQ_VAL), "seqcls: --sq-fit/--sq-val must match REFS protocol"
    if cfg.task == "seqcls":
        from evo_devo_net.tasks2 import seqcls as SQ
        SQ.check_es(cfg.tasks)
    if cfg.task == "xtask":
        from evo_devo_net.tasks2 import xtask as XT
        XT.check_es(cfg.xtasks, cfg.xt_rank)
    assert not cfg.xt_rank or cfg.task == "xtask" and not a.scale_fit and not (a.rs_init and not a.init_theta), \
        "--xt-rank: --task xtask, one grid, no --rs-init (ranks exist only inside an iteration)"
    from evo_devo_net.tasks2 import loco as LO
    assert cfg.task not in LO.HELD_OUT, f"{cfg.task} is held out: never in an ES score"
    assert cfg.xt_rank or not (a.xt_dead or a.xt_loco_seeds), "--xt-dead / --xt-loco-seeds need --xt-rank 1"
    assert a.xt_dead >= 0 and a.xt_loco_seeds >= 0 and not (a.xt_loco_seeds and cfg.xt_k), "--xt-loco-seeds does not go with --xt-k"
    assert cfg.task != "xtask" or not cfg.xt_k or a.eval_seeds == 1, "--xt-k needs --eval-seeds 1 (one subset per it)"
    cfgs = size_cfgs(cfg, a.scale_fit)
    cfg = cfgs[0]
    spec = G.spec_for(cfg)
    gg = GGM.GeneSpace(cfg) if a.game_gene else None
    tkg = gg is not None and gg.tk is not None
    a.max_learn = (2.0 if tkg else 0.0) if a.max_learn < 0 else a.max_learn
    assert gg is None or not a.rs_init or a.init_theta, "--game-gene: no --rs-init (use --init-theta or --rs-init 0)"
    assert not (gg and a.fit_refine), "--game-gene with --fit-refine: not supported (evolved neuron export)"
    if a.init_parents:
        assert not a.init_theta and gg is None, "--init-parents: not with --init-theta / --game-gene"
        init_ps = np.asarray(np.load(a.init_parents)["parents"], np.float64)
        if init_ps.ndim == 2 and init_ps.shape[1] in spec.older:
            init_ps = np.array([spec.map_theta(x) for x in init_ps])
        assert init_ps.shape == (a.ga_mu, spec.P), f"--init-parents {a.init_parents}: {init_ps.shape} != ({a.ga_mu}, {spec.P})"
    sig = gg.sigma_vec(a.sigma, a.gg_sigma, a.gf_sigma if a.gf_sigma > 0 else None) if gg else a.sigma
    assert all(G.spec_for(c).P == spec.P for c in cfgs)
    S = len(cfgs)
    rcfg = refine_cfg(a, cfgs)
    fit_idx = sorted(rcfg["sizes"]) if rcfg["S"] else list(range(S))
    if a.log:
        os.makedirs(os.path.dirname(a.log) or ".", exist_ok=True)
    fh = open(a.log, "a") if a.log else None

    stest = []

    def log(s):
        if s.startswith("TEST top parent") and stest:
            s += " | " + " | ".join(stest)
        print(s, flush=True)
        if fh:
            fh.write(s + "\n")
            fh.flush()

    log("config " + json.dumps({**vars(a), "P": spec.P, "cap": cfg.H * cfg.W, "obs_dim": G.obs_dim_for(cfg),
                                "game": ("AMG" if cfg.task == "mg" else "ICL-" + ("G1syn" if cfg.syn_head else "G1")
                                         if cfg.task == "iclreg" else "DYCK-" + ("G1syn" if cfg.syn_head else "G1")
                                         if cfg.task == "dyck" else ("PARITY-" if cfg.task == "parity" else "FORAGE-" if cfg.task == "forage" else "SUITE[" + cfg.suite + "]-"
                                         if cfg.task == "suite" else "") + ("G1syn" if cfg.syn_head else "G1"))
                                + ("+gate" if cfg.gate else "")
                                + ("+stf" if cfg.stf else "") + ("+gatesyn" if cfg.gate_syn else "")
                                + ("+birthorder" if cfg.birth_order else "")
                                + ("+invec" if cfg.in_vec else "") + ("+ingate" if cfg.in_gate else "")
                                + ("+mi" if cfg.mi else "") + ("+offer" if cfg.offer else "")
                                + ("+twocomp" if cfg.twocomp else ""), "es": "elite_ga",
                                **(tc_conf(spec) if cfg.twocomp else {}),
                                **(mi_conf(spec) if cfg.mi else {}),
                                **(offer_conf(spec) if cfg.offer else {}),
                                "scale_fit_grids": [dict(H=c.H, W=c.W, in_cols=c.in_cols, T_d=c.T_d) for c in cfgs]
                                if a.scale_fit else None,
                                "game_gene": GGM.conf(gg, a) if gg else None,
                                "seqcls_refs": {k: getattr(__import__("evo_devo_net.tasks2.seqcls", fromlist=["REFS"]), k)
                                                for k in ("REFS", "REFS_TEST", "SQ_FIT", "SQ_VAL")}
                                if cfg.task == "seqcls" else None,
                                "xtask": __import__("evo_devo_net.tasks2.xtask", fromlist=["conf"]).conf()
                                if cfg.task == "xtask" else None,
                                "init_theta_src": a.init_theta or None,
                                "fit_refine": dict(rcfg, sizes=[cfgs[i].H for i in fit_idx], clip=1.0,
                                                   fitness="val acc after BPTT refinement (mix w ridge val)",
                                                   seeds="from episode seed: same for all candidates of an it")
                                if rcfg["S"] else None,
                                **(charlm_conf() if cfg.task == "charlm" else {})}))
    # an executor, not multiprocessing.Pool: when the system kills a worker the run stops with an error (keep_alive.sh resumes it), no silent hang
    assert not a.skip_costly or (cfg.xt_rank and a.max_learn > 0 and a.eval_seeds == 1 and not a.xt_loco_seeds and len(fit_idx) == 1
                                 and a.workers > 1), "--skip-costly: --xt-rank 1, --max-learn, one evaluation per genome, workers > 1"
    pool = ProcessPoolExecutor(a.workers, initializer=_init, initargs=(cfgs, rcfg, a.game_gene)) if a.workers > 1 else None
    if pool is None:
        _init(cfgs, rcfg, a.game_gene)
    SF = len(fit_idx)

    def evaluate(ths, seeds):
        """results in (theta, fitness size, seed) order and scores (n_theta, SF, n_seeds)."""
        res = run(pool, [(th, s, False, si) for th in ths for si in fit_idx for s in seeds], cfg if cfg.task == "xtask" else None,
                  a.max_learn if a.skip_costly else 0.0)
        return res, np.array([r["score"] for r in res]).reshape(len(ths), SF, len(seeds))

    def sf_str(res, per):
        """per-size val score and N of the top parent (candidate 0)."""
        if SF == 1:
            return ""
        Kn = per.shape[2]
        return " | scale-fit top " + " ".join(
            f"size {cfgs[si].H} val {per[0, j].mean():+.4f} N "
            f"{np.mean([r['N'] for r in res[j * Kn:(j + 1) * Kn]]):.0f}" for j, si in enumerate(fit_idx))

    def rf_str(res, top):
        """--fit-refine: top parent refined / ridge val and the three cost numbers."""
        if not rcfg["S"]:
            return ""
        rfl = np.mean([r["refine_fl"] for r in res])
        rev = np.mean([r["refine_eval_fl"] for r in res])
        ld = sum(r["learn"] for r in res) / sum(r["fwd_dev"] for r in res)
        return (f" | refine S {rcfg['S']} top refine_val {np.mean([r['refine_val'] for r in top]):.4f} "
                f"refine_bpc_val {np.mean([r['refine_bpc_val'] for r in top]):.3f} ridge_val "
                f"{np.mean([r['ridge_val'] for r in top]):.4f} | cost (a) learn_dev/fwd_dev {ld:.3f} "
                f"(b) refine_fl/eval {rfl:.4g} (+eval fwd {rev:.3g}; dev_fl/eval "
                f"{np.mean([r['fwd_dev'] + r['learn'] for r in res]):.4g}) (c) cum ES cost "
                f"{cum['fwd_dev'] + cum['learn'] + cum['refine']:.4g} flops")
    cum = dict(fwd=0.0, learn=0.0, readout=0.0, eps=0, fwd_dev=0.0, refine=0.0)

    def gstr(rs):
        """gate stats (pop): full calls/HN/step, fire rate, gate share of learn."""
        ss = ""
        if cfg.mi:
            r0 = rs[0]
            ss += (f" | mi E_B {r0['mi_E_B']} Ein_B {r0['mi_Ein_B']} g_nz {r0['mi_g_nz']} |g| "
                   f"{r0['mi_g_absmean']:.3f} wired_B {r0['mi_wired_B']} flips {r0['mi_flips']} "
                   f"gset {r0['mi_gset']}")
        if cfg.twocomp:
            r0 = rs[0]
            ss += (f" | tc E_c {r0['tc_E_c']} r mean {r0['tc_r_mean']:.4f} [{r0['tc_r_min']:.4f}, "
                   f"{r0['tc_r_max']:.4f}] wired_c {r0['tc_wired_c']} flips {r0['tc_flips']} rset "
                   f"{r0['tc_rset']} fwd_tc/fwd_dev {r0['fwd_tc'] / r0['fwd_dev']:.4f}")
        al, rs = rs, [r for r in rs if "offer_fl" in r]                 # --game-gene: some decoded games have no offers
        if cfg.offer and rs:
            o = {k: sum(r[k] for r in rs) for k in ("offer_calls", "offer_cands", "offer_cand_in", "offer_tries",
                                                   "offer_acc", "offer_made", "offer_made_in",
                                                   "offer_refused", "offer_wire_noop", "offer_fl")}
            ss += (f" | offer calls {o['offer_calls']} cands {o['offer_cands']} (in {o['offer_cand_in']}) "
                   f"tries {o['offer_tries']} acc {o['offer_acc']} made {o['offer_made']} made_in "
                   f"{o['offer_made_in']} refused {o['offer_refused']} wire_noop {o['offer_wire_noop']} "
                   f"offer_fl/fwd_dev {o['offer_fl'] / sum(r['fwd_dev'] for r in rs):.4f}")
        for key in ("look", "reach"):                               # by result: a decoded game may have it or not
            if any(key in r for r in rs):
                mod = __import__(f"evo_devo_net.devnet.{key}", fromlist=["log_str"])
                ss += mod.log_str([r[key] for r in rs if key in r])
        rs = al
        if cfg.sel_stab:
            ss += (f" | sel-stab wire made {sum(r.get('wire_made', 0) for r in rs)} tries "
                  f"{sum(r.get('wire_try', 0) for r in rs)} far(>R) {sum(r.get('wire_far', 0) for r in rs)} "
                  f"wire_fl/fwd_dev {sum(r.get('wire_fl', 0) for r in rs) / sum(r['fwd_dev'] for r in rs):.4f}")
        if not cfg.gate:
            return ss
        rs = [r for r in rs if "gate_evals" in r]        # --game-gene: decoded games may have gate 0
        if not rs:
            return ss
        ev = sum(r["gate_evals"] for r in rs)
        return ss + (f" | gate calls/HN/step {sum(r['calls'] for r in rs) / max(sum(r['hn_steps'] for r in rs), 1):.5f}"
                f" fire {sum(r['gate_fires'] for r in rs) / max(ev, 1):.3f} evals/HN/step "
                f"{ev / max(sum(r['hn_steps'] for r in rs), 1):.5f} gate_fl/fwd_dev "
                f"{sum(r['gate_fl'] for r in rs) / sum(r['fwd_dev'] for r in rs):.3f}")

    def pstr(rs):
        """--offer-tk, closed loop (log only): motors with a path from the input, top parent's nets and all candidates."""
        if not any("paths" in r for r in rs[:K]):
            return ""
        rs = [r if "paths" in r else {"paths": dict(reached="-", motors="-", ch_per_motor=float("nan"))} for r in rs]
        one = [f"{r['paths']['reached']}/{r['paths']['motors']}" for r in rs]
        return (f" | motors reached from input: top {' '.join(one[:K])} pop {' '.join(one[K:])} | top ch/motor "
                f"{np.mean([r['paths']['ch_per_motor'] for r in rs[:K]]):.1f}")

    def account(res, es_fl):
        for r in res:
            cum["fwd"] += r["fwd"]
            cum["learn"] += r["learn"]
            cum["readout"] += r["readout"]
            cum["fwd_dev"] += r["fwd_dev"]
            cum["refine"] += r.get("refine_fl", 0.0) + r.get("refine_eval_fl", 0.0)
        cum["learn"] += es_fl
        cum["eps"] += len(res)

    t0 = time.time()
    ck = a.log.replace(".log", "_ckpt.npz") if a.log else ""
    start = 0
    if a.resume and ck and os.path.exists(ck):
        z = np.load(ck)
        es = EliteGA(z["parents"][0], sig, a.ga_mu, 2 * a.pairs, a.seed, gg.active if tkg else None)
        es.parents = [x.copy() for x in z["parents"]]
        start = int(z["it"]) + 1
        cum.update({k: float(z["cum_" + k]) for k in cum if "cum_" + k in z})
        cum["eps"] = int(cum["eps"])
        log(f"resume from {ck} at it {start}")
    elif a.init_parents:
        theta = init_ps[0]
        log(f"init-parents: iteration 0 uses the {len(init_ps)} parents of {a.init_parents}; rs-init skipped")
    elif a.init_theta:
        theta = GGM.load_genome(a.init_theta, gg) if gg else load_init_theta(a.init_theta, spec.P, spec)
        log(f"init-theta: ES starts from {a.init_theta} (parents[0]); rs-init skipped"
            + (f"; --offer theta map: P_base {spec.P_base} -> P {spec.P} (declared non-identical continuation, "
               f"{spec.n_mi} offer params appended = offer_init)" if spec.offer and not cfg.offer_tk else "")
            + (f"; --offer-tk: theta of P {len(theta)} used unchanged" if cfg.offer_tk and not cfg.look and not cfg.offer_range else "")
            + (f"; --look: P {spec.P}, a theta of P {spec.P - spec.n_look} keeps its params and gets look_init() appended"
               if cfg.look else "")
            + ("; --offer-range: a theta of an older game keeps its params, the new output starts at 0 (the fixed draw)"
               if cfg.offer_range else "")
            + (f"; --mi theta map: P_base {spec.P_base} -> P {spec.P} (old params keep their index, "
               f"{spec.n_mi} --mi params appended = mi_init)" if spec.mi else "")
            + (f"; --twocomp theta map: P_base {spec.P_base} -> P {spec.P} (old params keep their index, "
               f"{spec.n_mi} --twocomp params appended = tc_init)" if spec.tc else ""))
    elif a.rs_init:
        ths = [a.init_scale * spec.init(a.seed * 1000 + j) for j in range(a.rs_init)]
        sh = [ep_seed(a.seed, 10 ** 6, 1000 + k) for k in range(2)]
        res, per = evaluate(ths, sh)
        sc = per.mean(1)
        b = rs_pick(sc)
        theta = ths[b]
        account(res, 0)
        log(f"rs_init best min {sc[b].min():.4f} mean {sc[b].mean():.4f} (genome {b} of "
            f"{a.rs_init}) all-best {sc.max():.4f} median {np.median(sc):.4f} "
            f"| {time.time() - t0:.0f}s")
    else:
        theta = (gg.fresh(a.init_scale, a.seed * 1000) if gg
                 else a.init_scale * spec.init(a.seed * 1000))
    if not start:
        es = EliteGA(theta, sig, a.ga_mu, 2 * a.pairs, a.seed, gg.active if tkg else None)
        if a.init_parents:
            es.parents = [x.copy() for x in init_ps]
    K, only = a.eval_seeds, None
    if a.xt_loco_seeds:
        from evo_devo_net.devnet import xtask as XTG
        only = XTG.plan(cfg.xtasks, a.eval_seeds, a.xt_loco_seeds)
        K = len(only)
        log("evaluations per candidate and iteration: " + " | ".join(",".join(x) for x in only))
    for it in range(start, a.iters):
        if ck and it > start:
            np.savez(ck + ".tmp.npz", parents=np.array(es.parents), it=it - 1,
                     **{"cum_" + k: v for k, v in cum.items()})
            os.replace(ck + ".tmp.npz", ck)
        t1 = time.time()
        sh = [ep_seed(a.seed, it, 1000 + k) for k in range(K)]
        sh = list(zip(sh, only)) if only else sh
        cands = es.ask(it)
        res, per = evaluate(cands, sh)
        sc = per.mean(2).mean(1)                              # mean over sizes of per-size fitness
        if cfg.xt_rank:
            from evo_devo_net.devnet import xtask as XTG
            if a.skip_costly:
                sc = eligible_ranks(res, a.max_learn, a.xt_dead)
            else:
                sc = XTG.rank_scores(res, len(cands), a.xt_dead)
        top = res[:K]                                         # last generation's top parent (first size)
        sfs = sf_str(res, per)
        n_c = len(res) // len(cands)                          # developments per genome (sizes x seeds)
        ratios = [GGM.worst_ratio(res[j * n_c:(j + 1) * n_c]) for j in range(len(cands))] if a.max_learn > 0 else []
        es.tell(GGM.eligible_scores(sc, ratios, a.max_learn))
        if a.save_parents:
            d = a.log.replace(".log", "_parents")
            os.makedirs(d, exist_ok=True)
            np.save(f"{d}/it{it}.npy", np.array(es.parents))
        es_fl = es.flops() + (XTG.rank_flops(len(cands), sum(len(r["members"]) for r in top)) if cfg.xt_rank else 0)
        account(res, es_fl)
        sfs = rf_str(res, top) + sfs + (GGM.it_str(gg, es, cands, res, cfgs, fit_idx, K) if gg else "")

        if a.max_learn > 0:
            nk = len(cands) - 2 * a.pairs
            bad = [x >= a.max_learn for x in ratios]
            sfs += (f" | ineligible (learn/fwd_dev >= {a.max_learn:g} on a task) {sum(bad)}/{len(bad)} genomes, parents {sum(bad[:nk])}/{nk}"
                    f" | worst-task learn/fwd_dev min {min(ratios):.3f} median {np.median(ratios):.3f} max {max(ratios):.3f}")
        if cfg.task == "xtask" or cfg.task == "seqcls" and "," in cfg.tasks:
            t3 = [sum(r[z] for r in res) / len(cands) for z in ("fwd_dev", "learn", "clip_fwd", "readout")]
            sfs += (f" | cost per genome, all tasks and seeds: development forward {t3[0]:.3g} learn {t3[1]:.3g} clip forward {t3[2]:.3g} "
                    f"readout {t3[3]:.3g} flops")

        if cfg.task == "xtask":
            sfs += (XTG.raw_str(res, len(cands)) if cfg.xt_rank else "") + (
                f" | cum ES flops fwd {cum['fwd']:.6g} learn {cum['learn']:.6g} readout {cum['readout']:.6g} total "
                f"{cum['fwd'] + cum['learn'] + cum['readout']:.6g}")

        def logit(line):
            log(line + sfs)
        fwd_ep = np.mean([r["fwd"] for r in res])
        learn_ep = np.mean([r["learn"] for r in res]) + es_fl / len(res)
        fdev_ep = np.mean([r["fwd_dev"] for r in res])
        if cfg.task == "mg":
            logit(f"it {it} top_parent vpt_inst_val {sc[0]:.1f} best {sc.max():.1f} median "
                f"{np.median(sc):.1f} | top N {np.mean([r['N'] for r in top]):.0f} E "
                f"{np.mean([r['E'] for r in top]):.0f} n_in {np.mean([r['n_in'] for r in top]):.0f} "
                f"leak {np.mean([r['leak_mean'] for r in top]):.2f} ops {top[0]['ops']} fail "
                f"{top[0]['fail']} syn_ops {top[0]['syn_ops']} d_ops {top[0]['d_ops']} d_hist "
                f"{top[0]['d_hist']} | pop N mean {np.mean([r['N'] for r in res]):.0f} max "
                f"{max(r['N'] for r in res)} | learn/fwd_dev ep {learn_ep / fdev_ep:.3f} cum "
                f"{cum['learn'] / cum['fwd_dev']:.3f} learn/fwd ep {learn_ep / fwd_ep:.3f} "
                f"ridge/fwd cum {cum['readout'] / cum['fwd']:.2f}{gstr(res)} | eps {cum['eps']} | "
                f"{time.time() - t1:.0f}s")
            continue
        if cfg.task == "iclreg":
            logit(f"it {it} top_parent nmse_val {-sc[0]:.4f} best {-sc.max():.4f} median "
                f"{-np.median(sc):.4f} | top N {np.mean([r['N'] for r in top]):.0f} E "
                f"{np.mean([r['E'] for r in top]):.0f} n_in {np.mean([r['n_in'] for r in top]):.0f} "
                f"leak {np.mean([r['leak_mean'] for r in top]):.2f} ops {top[0]['ops']} fail "
                f"{top[0]['fail']} syn_ops {top[0]['syn_ops']} | pop N mean "
                f"{np.mean([r['N'] for r in res]):.0f} max {max(r['N'] for r in res)} | "
                f"learn/fwd_dev ep {learn_ep / fdev_ep:.3f} cum {cum['learn'] / cum['fwd_dev']:.3f} "
                f"learn/fwd ep {learn_ep / fwd_ep:.3f} readout/fwd cum "
                f"{cum['readout'] / cum['fwd']:.2f}{gstr(res)} | eps {cum['eps']} | "
                f"{time.time() - t1:.0f}s")
            continue
        if CLP.is_closed(cfg.task):
            logit(f"it {it} top_parent ret_val {sc[0]:+.4f} best {sc.max():+.4f} median {np.median(sc):+.4f} "
                f"| top dev_ret {np.mean([r['dev_ret'] for r in top]):+.4f} n_motor "
                f"{np.mean([r['n_motor'] for r in top]):.0f} | top N {np.mean([r['N'] for r in top]):.0f} E "
                f"{np.mean([r['E'] for r in top]):.0f} n_in {np.mean([r['n_in'] for r in top]):.0f} "
                f"leak {np.mean([r['leak_mean'] for r in top]):.2f} ops {top[0]['ops']} fail "
                f"{top[0]['fail']} syn_ops {top[0]['syn_ops']} | pop N mean "
                f"{np.mean([r['N'] for r in res]):.0f} max {max(r['N'] for r in res)} | "
                f"learn/fwd_dev ep {learn_ep / fdev_ep:.3f} cum {cum['learn'] / cum['fwd_dev']:.3f} "
                f"learn/fwd ep {learn_ep / fwd_ep:.3f} readout/fwd cum "
                f"{cum['readout'] / cum['fwd']:.2f}{gstr(res)}{pstr(res)} | eps {cum['eps']} | "
                f"{time.time() - t1:.0f}s")
            continue
        if cfg.task == "xtask":
            from evo_devo_net.tasks2 import xtask as XT
            ms = top[0]["members"]
            tm = lambda z: np.mean([r[z] for r in top if z in r])  # noqa: E731
            tp = " ".join(f"{t} raw {tm('raw_' + t):+.4f} {'' if cfg.xt_rank else 's %+.3f ' % tm('s_' + t)}N {tm('N_' + t):.0f} "
                          f"learn/fwd_dev {tm('ld_' + t):.3f}" for t in ms)
            logit(f"it {it} top_parent {'rank_score' if cfg.xt_rank else 's_val'} {sc[0]:+.4f} best {sc.max():+.4f} median "
                f"{np.median(sc):+.4f} | members {','.join(ms)} | top {tp} | top N {np.mean([r['N'] for r in top]):.0f} E "
                f"{np.mean([r['E'] for r in top]):.0f} | pop N mean {np.mean([r['N'] for r in res]):.0f} max "
                f"{max(r['N'] for r in res)} | learn/fwd_dev ep {learn_ep / fdev_ep:.3f} cum "
                f"{cum['learn'] / cum['fwd_dev']:.3f} learn/fwd ep {learn_ep / fwd_ep:.3f} readout/fwd cum "
                f"{cum['readout'] / cum['fwd']:.2f}{gstr(res)} | eps {cum['eps']} | {time.time() - t1:.0f}s")
            continue
        if cfg.task == "forage":
            logit(f"it {it} top_parent score_val {sc[0]:+.4f} best {sc.max():+.4f} median {np.median(sc):+.4f} "
                f"| top r2_val {np.mean([r['r2_val'] for r in top]):.4f} r2_cl_val "
                f"{np.mean([r['r2_cl_val'] for r in top]):.4f} teacher_val {np.mean([r['teacher_val'] for r in top]):+.4f} "
                f"| top N {np.mean([r['N'] for r in top]):.0f} E "
                f"{np.mean([r['E'] for r in top]):.0f} n_in {np.mean([r['n_in'] for r in top]):.0f} "
                f"leak {np.mean([r['leak_mean'] for r in top]):.2f} ops {top[0]['ops']} fail "
                f"{top[0]['fail']} syn_ops {top[0]['syn_ops']} | pop N mean "
                f"{np.mean([r['N'] for r in res]):.0f} max {max(r['N'] for r in res)} | "
                f"learn/fwd_dev ep {learn_ep / fdev_ep:.3f} cum {cum['learn'] / cum['fwd_dev']:.3f} "
                f"learn/fwd ep {learn_ep / fwd_ep:.3f} readout/fwd cum "
                f"{cum['readout'] / cum['fwd']:.2f}{gstr(res)} | eps {cum['eps']} | "
                f"{time.time() - t1:.0f}s")
            continue
        if cfg.task == "suite":
            tp = " ".join(f"{t} L {np.mean([r['per'][t]['L_val'] for r in top]):.4f} s "
                          f"{np.mean([r['per'][t]['s_val'] for r in top]):+.3f}" for t in G.suite_tasks(cfg))
            logit(f"it {it} top_parent s_val {sc[0]:+.4f} best {sc.max():+.4f} median {np.median(sc):+.4f} "
                f"| top {tp} | top N {np.mean([r['N'] for r in top]):.0f} E "
                f"{np.mean([r['E'] for r in top]):.0f} n_in {np.mean([r['n_in'] for r in top]):.0f} "
                f"leak {np.mean([r['leak_mean'] for r in top]):.2f} ops {top[0]['ops']} fail "
                f"{top[0]['fail']} syn_ops {top[0]['syn_ops']} | pop N mean "
                f"{np.mean([r['N'] for r in res]):.0f} max {max(r['N'] for r in res)} | "
                f"learn/fwd_dev ep {learn_ep / fdev_ep:.3f} cum {cum['learn'] / cum['fwd_dev']:.3f} "
                f"learn/fwd ep {learn_ep / fwd_ep:.3f} readout/fwd cum "
                f"{cum['readout'] / cum['fwd']:.2f}{gstr(res)} | eps {cum['eps']} | "
                f"{time.time() - t1:.0f}s")
            continue
        if cfg.task.startswith("pop") or cfg.task in ("dyck", "parity", "charlm") + ("smnist", "psmnist", "sfmnist", "multi", "shd", "seqcls"):
            cl = ""
            if cfg.task == "seqcls":
                from evo_devo_net.tasks2 import seqcls as SQ
                cl = "| top " + " ".join(f"{t} acc_val {np.mean([r['acc_val_' + t] for r in top]):.4f} norm "
                                         f"{np.mean([r['norm_' + t] for r in top]):+.3f} N "
                                         f"{np.mean([r['N_' + t] for r in top]):.0f}"
                                         for t in SQ.members(cfg.tasks)) + " (acc_val = mean norm) "
            cl += (f"| top bpc_val {np.mean([r['bpc_val'] for r in top]):.3f} coverage "
                  f"{np.mean([r.get('coverage', 0) for r in top]):.1f} in_active "
                  f"{np.mean([r['in_active'] for r in top]):.3f} " if cfg.task == "charlm" else "")
            logit(f"it {it} top_parent acc_val {sc[0]:.4f} best {sc.max():.4f} median "
                f"{np.median(sc):.4f} {cl}| top N {np.mean([r['N'] for r in top]):.0f} E "
                f"{np.mean([r['E'] for r in top]):.0f} n_in {np.mean([r['n_in'] for r in top]):.0f} "
                f"leak {np.mean([r['leak_mean'] for r in top]):.2f} ops {top[0]['ops']} fail "
                f"{top[0]['fail']} syn_ops {top[0]['syn_ops']} | pop N mean "
                f"{np.mean([r['N'] for r in res]):.0f} max {max(r['N'] for r in res)} | "
                f"learn/fwd_dev ep {learn_ep / fdev_ep:.3f} cum {cum['learn'] / cum['fwd_dev']:.3f} "
                f"learn/fwd ep {learn_ep / fwd_ep:.3f} readout/fwd cum "
                f"{cum['readout'] / cum['fwd']:.2f}{gstr(res)} | eps {cum['eps']} | "
                f"{time.time() - t1:.0f}s")
            continue
        logit(f"it {it} top_parent nrmse_val {-sc[0]:.4f} best {-sc.max():.4f} median "
            f"{-np.median(sc):.4f} | top N {np.mean([r['N'] for r in top]):.0f} E "
            f"{np.mean([r['E'] for r in top]):.0f} n_in {np.mean([r['n_in'] for r in top]):.0f} "
            f"leak {np.mean([r['leak_mean'] for r in top]):.2f} ops {top[0]['ops']} fail "
            f"{top[0]['fail']} | pop N mean {np.mean([r['N'] for r in res]):.0f} max "
            f"{max(r['N'] for r in res)} | learn/fwd ep {learn_ep / fwd_ep:.3f} cum "
            f"{cum['learn'] / cum['fwd']:.3f} learn/fwd_dev ep {learn_ep / fdev_ep:.3f} cum "
            f"{cum['learn'] / cum['fwd_dev']:.3f} readout/fwd cum {cum['readout'] / cum['fwd']:.2f} "
            f"syn_ops {top[0]['syn_ops']}{gstr(res)} "
            f"| eps {cum['eps']} | {time.time() - t1:.0f}s")
    th = es.parents[0]
    rts = run(pool, [(th, 0, True, si) for si in range(S)])
    r = rts[0]
    if gg:                                            # --game-gene: decoded game of the TEST genome
        stest.append(GGM.test_str(gg, th, cfgs, rts))
    if rcfg["S"]:
        stest.append("refine TEST (S %d, fixed seeds) " % rcfg["S"] + " ".join(
            f"size {c.H}: refine_acc_test {x['refine_acc_test']:.4f} refine_bpc_test "
            f"{x['refine_bpc_test']:.3f} refine_val {x['refine_val']:.4f} ridge acc_test {x['acc_test']:.4f} "
            f"N {x['N']} refine_fl {x['refine_fl']:.4g}" for c, x in zip(cfgs, rts))
            + f" | cum ES cost {cum['fwd_dev'] + cum['learn'] + cum['refine']:.4g} flops")
    if S > 1:
        stest.append("scale-fit TEST " + " ".join(
            f"size {c.H}: {test_score(c, x)[0]} {test_score(c, x)[1]:.4f} N {x['N']} E {x['E']} T_d {c.T_d}"
            for c, x in zip(cfgs, rts)) + f" | learn/fwd_dev summed over sizes "
            f"{sum(x['learn'] for x in rts) / sum(x['fwd_dev'] for x in rts):.3f}")
    if cfg.task == "mg":
        ph, ps = r["pol"] - r["pol_syn"], r["pol_syn"]
        log(f"TEST top parent (fixed dev segment, 20 test windows, horizon 4000): vpt_inst_test "
            f"{r['vpt_inst_test']:.1f} sd_windows {r['vpt_inst_test_sd']:.1f} vpt_test(run) "
            f"{r['vpt_test']:.1f} vpt_inst_val {r['vpt_inst_val']:.1f} alpha {r['alpha']:.0e} | "
            f"step0 (seed net, readout only) vpt_inst_test {r['step0_vpt_inst_test']:.1f} N0 "
            f"{r['step0_N']} | N {r['N']} E {r['E']} P {spec.P} N/P {r['N'] / spec.P:.2f} d_hist "
            f"{r['d_hist']} | learn/fwd_dev {r['learn'] / r['fwd_dev']:.3f} (obs_hn "
            f"{(r['obs'] - r['obs_syn']) / r['fwd_dev']:.3f} pol_hn {ph / r['fwd_dev']:.3f} "
            f"syn_feat {r['obs_syn'] / r['fwd_dev']:.3f} syn_mod {ps / r['fwd_dev']:.3f}; fwd_dev "
            f"{r['fwd_dev']:.3g} calls {r['calls']} n_syn {r['n_syn']} syn_ops {r['syn_ops']} d_ops "
            f"{r['d_ops']}) ridge_flops {r['readout']:.3g} fwd_step {r['fwd_step']}{gstr([r])} "
            f"| total {time.time() - t0:.0f}s")
        if a.log:
            np.save(a.log.replace(".log", "_theta.npy"), th)
        if pool:
            pool.shutdown()
        return
    if cfg.task == "iclreg":
        from evo_devo_net.tasks2 import icl as I
        ph, ps = r["pol"] - r["pol_syn"], r["pol_syn"]
        log(f"TEST top parent (dev seed {G.ICL_DEV_TEST_SEED}, fixed episodes seed {I.ICL_SEED}, d "
            f"{cfg.icl_d} k {cfg.icl_k}, fit/val/test {I.N_FIT}/{I.N_VAL}/{I.N_TEST}): nmse_test "
            f"{r['nmse_test']:.4f} nmse_val {r['nmse_val']:.4f} alpha {r['alpha']:.0e} | step0 (seed "
            f"net, readout only) nmse_test {r['step0_nmse_test']:.4f} N0 {r['step0_N']} | N {r['N']} "
            f"E {r['E']} " + (f"E_in {r['E_in']} " if cfg.in_vec else "")
            + (f"E_in_gate {r['E_in_gate']} in_flips {r['in_flips']} " if cfg.in_gate else "") + f"P {spec.P} N/P "
            f"{r['N'] / spec.P:.2f} | learn/fwd_dev "
            f"{r['learn'] / r['fwd_dev']:.3f} (obs_hn {(r['obs'] - r['obs_syn']) / r['fwd_dev']:.3f} "
            f"pol_hn {ph / r['fwd_dev']:.3f} syn_feat {r['obs_syn'] / r['fwd_dev']:.3f} syn_mod "
            f"{ps / r['fwd_dev']:.3f}; fwd_dev {r['fwd_dev']:.3g} calls {r['calls']} n_syn "
            f"{r['n_syn']} syn_ops {r['syn_ops']}) learn/fwd(dev+readout) {r['learn'] / r['fwd']:.3f} "
            f"readout_flops {r['readout']:.3g} readout/fwd {r['readout'] / r['fwd']:.2f} fwd_step "
            f"{r['fwd_step']}{gstr([r])} | depth_strong(|w|>=0.5) {r['depth_strong']} lineage_max "
            f"{r['lineage_max']} "
            + (f"| gate-syn: gating synapses {r['n_gate_syn']} of E {r['E']} (wired as gating "
               f"{r['n_gate_wired']}) " if cfg.gate_syn else "")
            + f"| total {time.time() - t0:.0f}s")
        if a.log:
            np.save(a.log.replace(".log", "_theta.npy"), th)
        if pool:
            pool.shutdown()
        return
    if CLP.is_closed(cfg.task):
        log(f"TEST top parent (closed loop {cfg.task}, dev env seed {CL_GAME.CLOSED_DEV_TEST_SEED}, scored env "
            f"seed {CL_GAME.CLOSED_TEST_SEED}, {CL_GAME.N_TEST} episodes, lifelong {cfg.lifelong}, no trained "
            f"head): ret_test {r['ret_test']:+.4f} (sd {r['ret_test_sd']:.3f}) dev_ret {r['dev_ret']:+.4f} "
            f"dev_eps {r['dev_eps']} | step0 (seed net, frozen) ret_test {r['step0_ret_test']:+.4f} N0 "
            f"{r['step0_N']} | N {r['N']} E {r['E']} n_motor {r['n_motor']} "
            + (f"E_in {r['E_in']} " if cfg.in_vec else "") + f"P {spec.P} N/P {r['N'] / spec.P:.2f} | "
            f"learn/fwd_dev {r['learn'] / r['fwd_dev']:.3f} learn/fwd {r['learn'] / r['fwd']:.3f} fwd_dev "
            f"{r['fwd_dev']:.3g} fwd {r['fwd']:.3g} calls {r['calls']} ops {r['ops']} syn_ops {r['syn_ops']} "
            f"readout/fwd {r['readout'] / r['fwd']:.3f} fwd_step {r['fwd_step']:.0f}{gstr([r])} "
            f"| total {time.time() - t0:.0f}s")
        if a.log:
            np.save(a.log.replace(".log", "_theta.npy"), th)
        if pool:
            pool.shutdown()
        return
    if cfg.task == "xtask":
        from evo_devo_net.tasks2 import xtask as XT
        per = " ".join(f"{t}: test {r['test_' + t]:+.4f} s_test {r['s_test_' + t]:+.3f} step0 {r['step0_' + t]:+.4f} "
                       f"s_step0 {r['s_step0_' + t]:+.3f} val {r['raw_' + t]:+.4f} N {r['N_' + t]} E {r['E_' + t]} "
                       f"learn/fwd_dev {r['ld_' + t]:.3f} refs RAND/RANDNET/BP {(XT.REFS_TEST[t] or (None,) * 2)[0]}/{XT.RANDNET.get(t)}/"
                       f"{(XT.REFS_TEST[t] or (None,) * 2)[1]}" for t in XT.members(cfg.xtasks, cfg.xt_rank))
        log(f"TEST top parent HEADLINE xtask (seqcls: dev net + ridge, closed loop: motor HNs = actions, no "
            f"trained head; fixed TEST seeds per member): {per} | mean s_test {r['s_test']:+.4f} mean s_step0 "
            f"{r['s_step0_test']:+.4f} mean s_val {r['s_val']:+.4f} | P {spec.P} N/P {r['N'] / spec.P:.2f} | "
            f"learn/fwd_dev {r['learn'] / r['fwd_dev']:.3f} learn/fwd {r['learn'] / r['fwd']:.3f} fwd_dev "
            f"{r['fwd_dev']:.3g} fwd {r['fwd']:.3g} readout/fwd {r['readout'] / r['fwd']:.2f}{gstr([r])} "
            f"| total {time.time() - t0:.0f}s")
        if a.log:
            np.save(a.log.replace(".log", "_theta.npy"), th)
        if pool:
            pool.shutdown()
        return
    if cfg.task == "forage":
        from evo_devo_net.tasks2 import forage as FO
        ph, ps = r["pol"] - r["pol_syn"], r["pol_syn"]
        log(f"TEST top parent (dev seed {G.FORAGE_DEV_TEST_SEED}, fixed trials seed {FO.FORAGE_SEED}, fit/valx/"
            f"val/test trials {FO.N_FIT}/{FO.N_VALX}/{FO.N_VAL}/{FO.N_TEST}, T {FO.T_TRIAL}): score_test "
            f"{r['score_test']:+.4f} (sd {r['score_test_sd']:.3f}) score_val {r['score_val']:+.4f} r2_val "
            f"{r['r2_val']:.4f} r2_cl_test {r['r2_cl_test']:.4f} alpha {r['alpha']:.0e} | teacher_test "
            f"{r['teacher_test']:+.4f} blind_test {r['blind_test']:+.4f} | step0 (seed net, readout only) "
            f"score_test {r['step0_score_test']:+.4f} r2_val {r['step0_r2_val']:.4f} N0 {r['step0_N']} | N "
            f"{r['N']} E {r['E']} " + (f"E_in {r['E_in']} " if cfg.in_vec else "")
            + (f"E_in_gate {r['E_in_gate']} in_flips {r['in_flips']} " if cfg.in_gate else "") + f"P {spec.P} N/P "
            f"{r['N'] / spec.P:.2f} | learn/fwd_dev "
            f"{r['learn'] / r['fwd_dev']:.3f} (obs_hn {(r['obs'] - r['obs_syn']) / r['fwd_dev']:.3f} "
            f"pol_hn {ph / r['fwd_dev']:.3f} syn_feat {r['obs_syn'] / r['fwd_dev']:.3f} syn_mod "
            f"{ps / r['fwd_dev']:.3f}; fwd_dev {r['fwd_dev']:.3g} calls {r['calls']} n_syn "
            f"{r['n_syn']} syn_ops {r['syn_ops']}) learn/fwd(dev+readout) {r['learn'] / r['fwd']:.3f} "
            f"readout_flops {r['readout']:.3g} readout/fwd {r['readout'] / r['fwd']:.2f} fwd_step "
            f"{r['fwd_step']}{gstr([r])} | depth_strong(|w|>=0.5) {r['depth_strong']} lineage_max "
            f"{r['lineage_max']} | total {time.time() - t0:.0f}s")
        if a.log:
            np.save(a.log.replace(".log", "_theta.npy"), th)
        if pool:
            pool.shutdown()
        return
    if cfg.task == "suite":
        ph, ps = r["pol"] - r["pol_syn"], r["pol_syn"]
        tp = " ".join(f"{t} L_test {r['per'][t]['L_test']:.4f} s_test {r['per'][t]['s_test']:+.3f} "
                      f"(L_rand(N) {r['per'][t]['L_rand']:.4f} L_ref {r['per'][t]['L_gru']:.4f} L_val "
                      f"{r['per'][t]['L_val']:.4f} alpha {r['per'][t]['alpha']:.0e}; step0 L_test "
                      f"{r['step0_per'][t][0]:.4f} s {r['step0_per'][t][1]:+.3f})" for t in G.suite_tasks(cfg))
        log(f"TEST top parent (suite {cfg.suite}, dev seed {G.SUITE_DEV_TEST_SEED}, each task's fixed test "
            f"seed): s_test {r['s_test']:+.4f} s_val {r['s_val']:+.4f} step0 s_test {r['step0_s_test']:+.4f} "
            f"N0 {r['step0_N']} | {tp} | N {r['N']} E {r['E']} "
            + (f"E_in {r['E_in']} " if cfg.in_vec else "")
            + (f"E_in_gate {r['E_in_gate']} in_flips {r['in_flips']} " if cfg.in_gate else "") + f"P {spec.P} N/P "
            f"{r['N'] / spec.P:.2f} | learn/fwd_dev "
            f"{r['learn'] / r['fwd_dev']:.3f} (obs_hn {(r['obs'] - r['obs_syn']) / r['fwd_dev']:.3f} "
            f"pol_hn {ph / r['fwd_dev']:.3f} syn_feat {r['obs_syn'] / r['fwd_dev']:.3f} syn_mod "
            f"{ps / r['fwd_dev']:.3f}; fwd_dev {r['fwd_dev']:.3g} calls {r['calls']} n_syn "
            f"{r['n_syn']} syn_ops {r['syn_ops']}) learn/fwd(dev+readout) {r['learn'] / r['fwd']:.3f} "
            f"readout_flops {r['readout']:.3g} readout/fwd {r['readout'] / r['fwd']:.2f} fwd_step "
            f"{r['fwd_step']}{gstr([r])} | depth_strong(|w|>=0.5) {r['depth_strong']} lineage_max "
            f"{r['lineage_max']} | total {time.time() - t0:.0f}s")
        if a.log:
            np.save(a.log.replace(".log", "_theta.npy"), th)
        if pool:
            pool.shutdown()
        return
    if cfg.task == "charlm":
        from evo_devo_net.tasks2 import charlm as CL
        ph, ps = r["pol"] - r["pol_syn"], r["pol_syn"]
        log(f"TEST top parent (dev seed {G.CHARLM_DEV_TEST_SEED}, fixed segments seed {CL.CHARLM_SEED}, "
            f"fit/val/test {CL.N_FIT}/{CL.N_VAL}/{CL.N_TEST}): acc_test {r['acc_test']:.4f} bpc_test "
            f"{r['bpc_test']:.3f} acc_val {r['acc_val']:.4f} alpha {r['alpha']:.0e} temp {r['temp']} | step0 "
            f"(seed net, readout only) acc_test {r['step0_acc_test']:.4f} N0 {r['step0_N']} | N {r['N']} "
            f"E {r['E']} E_in {r.get('E_in', 0)} coverage {r.get('coverage', 0)} in_active "
            f"{r['in_active']:.3f} P {spec.P} N/P {r['N'] / spec.P:.2f} | learn/fwd_dev "
            f"{r['learn'] / r['fwd_dev']:.3f} (obs_hn {(r['obs'] - r['obs_syn']) / r['fwd_dev']:.3f} "
            f"pol_hn {ph / r['fwd_dev']:.3f} syn_feat {r['obs_syn'] / r['fwd_dev']:.3f} syn_mod "
            f"{ps / r['fwd_dev']:.3f}; fwd_dev {r['fwd_dev']:.3g}) readout_flops {r['readout']:.3g} "
            f"readout/fwd {r['readout'] / r['fwd']:.2f} fwd_step {r['fwd_step']}{gstr([r])} | {CL.REFS} "
            f"| total {time.time() - t0:.0f}s")
        if a.log:
            np.save(a.log.replace(".log", "_theta.npy"), th)
        if pool:
            pool.shutdown()
        return
    if cfg.task == "seqcls":
        from evo_devo_net.tasks2 import seqcls as SQ
        ph, ps = r["pol"] - r["pol_syn"], r["pol_syn"]
        per = " ".join(f"{t}: acc_test {r['acc_test_' + t]:.4f} acc_val {r['acc_val_' + t]:.4f} step0 acc_test "
                       f"{r['step0_acc_test_' + t]:.4f} N {r['N_' + t]} E {r['E_' + t]} test refs RAND/BP "
                       f"{SQ.REFS_TEST[t][0]}/{SQ.REFS_TEST[t][1]}" for t in SQ.members(cfg.tasks))
        log(f"TEST top parent HEADLINE dev net + linear ridge only (no post-dev training; dev seed "
            f"{G.SHD_DEV_TEST_SEED}, features [final, mean] state): {per} | mean norm test "
            f"{r['acc_test']:.4f} mean norm val {r['acc_val']:.4f} | P {spec.P} N/P {r['N'] / spec.P:.2f} | "
            f"learn/fwd_dev {r['learn'] / r['fwd_dev']:.3f} (obs_hn {(r['obs'] - r['obs_syn']) / r['fwd_dev']:.3f} "
            f"pol_hn {ph / r['fwd_dev']:.3f} syn_feat {r['obs_syn'] / r['fwd_dev']:.3f} syn_mod "
            f"{ps / r['fwd_dev']:.3f}; fwd_dev {r['fwd_dev']:.3g}) readout/fwd {r['readout'] / r['fwd']:.2f} "
            f"fwd_step {r['fwd_step']}{gstr([r])} | total {time.time() - t0:.0f}s")
        if a.log:
            np.save(a.log.replace(".log", "_theta.npy"), th)
        if pool:
            pool.shutdown()
        return
    if cfg.task == "shd":
        from evo_devo_net.tasks2 import shd as SHM
        ph, ps = r["pol"] - r["pol_syn"], r["pol_syn"]
        log(f"TEST top parent (dev seed {G.SHD_DEV_TEST_SEED}, fit pool {len(SHM.pools()[0])}, val pool "
            f"{len(SHM.pools()[1])} speakers {SHM.VAL_SPEAKERS}, full test file, features [final, mean] "
            f"state, T {SHM.T_BINS} x {SHM.DT * 1000:.0f} ms): acc_test {r['acc_test']:.4f} acc_val "
            f"{r['acc_val']:.4f} | step0 (seed net, readout only) acc_test {r['step0_acc_test']:.4f} N0 "
            f"{r['step0_N']} | N {r['N']} E {r['E']} E_in {r.get('E_in', 0)} P {spec.P} N/P "
            f"{r['N'] / spec.P:.2f} | learn/fwd_dev {r['learn'] / r['fwd_dev']:.3f} (obs_hn "
            f"{(r['obs'] - r['obs_syn']) / r['fwd_dev']:.3f} pol_hn {ph / r['fwd_dev']:.3f} syn_feat "
            f"{r['obs_syn'] / r['fwd_dev']:.3f} syn_mod {ps / r['fwd_dev']:.3f}; fwd_dev {r['fwd_dev']:.3g}) "
            f"readout_flops {r['readout']:.3g} readout/fwd {r['readout'] / r['fwd']:.2f} fwd_step "
            f"{r['fwd_step']}{gstr([r])} | CONTROL refs test (runs/shd_ctl): random ESN N256 0.640 (grid2 best-by-val 0.617), "
            f"N1024 0.697; GRU H128 fm BPTT 15 min best-by-val 0.806 | total {time.time() - t0:.0f}s")
        if a.log:
            np.save(a.log.replace(".log", "_theta.npy"), th)
        if pool:
            pool.shutdown()
        return
    if cfg.task in ("smnist", "psmnist", "sfmnist", "multi"):
        from evo_devo_net.tasks2 import smnist as SMN
        ph, ps = r["pol"] - r["pol_syn"], r["pol_syn"]
        mem = [t for t in cfg.tasks.split(",") if t] if cfg.task == "multi" else [cfg.task]
        per = " ".join(f"{t} acc_test {r['acc_test_' + t]:.4f} acc_val {r['acc_val_' + t]:.4f} step0 "
                       f"{r['step0_acc_test_' + t]:.4f} N {r['N_' + t]}" for t in mem)
        log(f"TEST top parent (dev seed {G.SMNIST_DEV_TEST_SEED}, readout seed {SMN.SMNIST_SEED}, fit/val "
            f"{SMN.N_FIT_TEST}/{SMN.N_VAL_TEST}, full 10k test, features [final, mean] state, psmnist perm "
            f"seed {SMN.PERM_SEED}): acc_test {r['acc_test']:.4f} acc_val {r['acc_val']:.4f} | step0 (seed "
            f"net, readout only) acc_test {r['step0_acc_test']:.4f} N0 {r['step0_N']} | {per} | N {r['N']} E "
            f"{r['E']} P {spec.P} N/P {r['N'] / spec.P:.2f} | learn/fwd_dev {r['learn'] / r['fwd_dev']:.3f} "
            f"(obs_hn {(r['obs'] - r['obs_syn']) / r['fwd_dev']:.3f} pol_hn {ph / r['fwd_dev']:.3f} syn_feat "
            f"{r['obs_syn'] / r['fwd_dev']:.3f} syn_mod {ps / r['fwd_dev']:.3f}; fwd_dev {r['fwd_dev']:.3g}) "
            f"readout_flops {r['readout']:.3g} readout/fwd {r['readout'] / r['fwd']:.2f} fwd_step "
            f"{r['fwd_step']}{gstr([r])} | total {time.time() - t0:.0f}s")
        if a.log:
            np.save(a.log.replace(".log", "_theta.npy"), th)
        if pool:
            pool.shutdown()
        return
    if cfg.task in ("dyck", "parity"):
        from evo_devo_net.tasks2 import dyck as D
        from evo_devo_net.tasks2 import parity as Q
        ph, ps = r["pol"] - r["pol_syn"], r["pol_syn"]
        desc = (f"dev seed {G.DYCK_DEV_TEST_SEED}, fixed episodes seed {D.DYCK_SEED}, k {cfg.dyck_k} m "
                f"{cfg.dyck_m} T {cfg.dyck_T}" if cfg.task == "dyck" else
                f"dev seed {G.PARITY_DEV_TEST_SEED}, fixed episodes seed {Q.PARITY_SEED}, parity n "
                f"{cfg.par_n} tau {cfg.par_tau} T {cfg.par_T}")
        log(f"TEST top parent ({desc}, fit/val/test {D.N_FIT}/{D.N_VAL}/{D.N_TEST}): "
            f"acc_test {r['acc_test']:.4f} acc_val {r['acc_val']:.4f} majority_test "
            f"{r['majority_test']:.4f} alpha {r['alpha']:.0e} | step0 (seed net, readout only) acc_test "
            f"{r['step0_acc_test']:.4f} N0 {r['step0_N']} | N {r['N']} E {r['E']} "
            + (f"E_in {r['E_in']} " if cfg.in_vec else "")
            + (f"E_in_gate {r['E_in_gate']} in_flips {r['in_flips']} " if cfg.in_gate else "") + f"P {spec.P} N/P "
            f"{r['N'] / spec.P:.2f} | learn/fwd_dev "
            f"{r['learn'] / r['fwd_dev']:.3f} (obs_hn {(r['obs'] - r['obs_syn']) / r['fwd_dev']:.3f} "
            f"pol_hn {ph / r['fwd_dev']:.3f} syn_feat {r['obs_syn'] / r['fwd_dev']:.3f} syn_mod "
            f"{ps / r['fwd_dev']:.3f}; fwd_dev {r['fwd_dev']:.3g} calls {r['calls']} n_syn "
            f"{r['n_syn']} syn_ops {r['syn_ops']}) learn/fwd(dev+readout) {r['learn'] / r['fwd']:.3f} "
            f"readout_flops {r['readout']:.3g} readout/fwd {r['readout'] / r['fwd']:.2f} fwd_step "
            f"{r['fwd_step']}{gstr([r])} | depth_strong(|w|>=0.5) {r['depth_strong']} lineage_max "
            f"{r['lineage_max']} "
            + (f"| gate-syn: gating synapses {r['n_gate_syn']} of E {r['E']} (wired as gating "
               f"{r['n_gate_wired']}) " if cfg.gate_syn else "")
            + f"| total {time.time() - t0:.0f}s")
        if a.log:
            np.save(a.log.replace(".log", "_theta.npy"), th)
        if pool:
            pool.shutdown()
        return
    if cfg.task.startswith("pop"):
        ph, ps = r["pol"] - r["pol_syn"], r["pol_syn"]
        log(f"TEST top parent (dev seed {G.POP_DEV_TEST_SEED}, fixed test episodes, L {cfg.auto_L if cfg.auto_L_test else 52}): acc_test "
            f"{r['acc_test']:.4f} reward_test {r['reward_test']:+.4f} acc_val {r['acc_val']:.4f} "
            f"majority_test {r['majority_test']:.4f} alpha {r['alpha']:.0e} | step0 (seed net, "
            f"readout only) acc_test {r['step0_acc_test']:.4f} reward_test "
            f"{r['step0_reward_test']:+.4f} N0 {r['step0_N']} | N {r['N']} E {r['E']} P {spec.P} "
            f"N/P {r['N'] / spec.P:.2f} | learn/fwd_dev {r['learn'] / r['fwd_dev']:.3f} (obs_hn "
            f"{(r['obs'] - r['obs_syn']) / r['fwd_dev']:.3f} pol_hn {ph / r['fwd_dev']:.3f} "
            f"syn_feat {r['obs_syn'] / r['fwd_dev']:.3f} syn_mod {ps / r['fwd_dev']:.3f}; fwd_dev "
            f"{r['fwd_dev']:.3g} calls {r['calls']} n_syn {r['n_syn']} syn_ops {r['syn_ops']}) "
            f"learn/fwd(dev+readout) {r['learn'] / r['fwd']:.3f} readout_flops {r['readout']:.3g} "
            f"readout/fwd {r['readout'] / r['fwd']:.2f} fwd_step {r['fwd_step']}{gstr([r])} "
            + (f"| stf: fwd {r['fwd']:.3g} fwd_without_u {r['fwd'] - r['fwd_stf']:.3g} learn/fwd_dev_without_u "
               f"{r['learn'] / (r['fwd_dev'] - r['fwd_dev_stf']):.3f} fwd_step_without_u "
               f"{r['fwd_step_nostf']} U_mean {r['U_mean']:.3f} tau_mean {r['tau_mean']:.1f} " if cfg.stf else "")
            + f"| depth_strong(|w|>=0.5) {r['depth_strong']} lineage_max {r['lineage_max']} "
            + (f"| gate-syn: gating synapses {r['n_gate_syn']} of E {r['E']} (wired as gating "
               f"{r['n_gate_wired']}) " if cfg.gate_syn else "")
            + f"| total {time.time() - t0:.0f}s")
        if a.log:
            np.save(a.log.replace(".log", "_theta.npy"), th)
        if pool:
            pool.shutdown()
        return
    log(f"TEST top parent (dev seed {G.DEV_TEST_SEED}, NARMA seed fixed): nrmse_test "
        f"{r['nrmse_test']:.4f} nrmse_val {r['nrmse_val']:.4f} step0_test {r['step0_test']:.4f} "
        f"MC {r['mc_test']:.2f} N {r['N']} E {r['E']} P {spec.P} N/P {r['N'] / spec.P:.2f} | "
        f"episode learn/fwd {r['learn'] / r['fwd']:.3f} (obs {r['obs']:.3g} pol {r['pol']:.3g} "
        f"fwd {r['fwd']:.3g} fwd_dev {r['fwd_dev']:.3g}) learn/fwd_dev {r['learn'] / r['fwd_dev']:.3f} "
        f"(obs_hn {r['obs'] - r['obs_syn']:.3g} pol_hn {r['pol'] - r['pol_syn']:.3g} syn_feat "
        f"{r['obs_syn']:.3g} syn_mod {r['pol_syn']:.3g} n_syn {r['n_syn']} per-syn feat {r['obs_syn'] / max(r['n_syn'], 1):.0f} mod "
        f"{(r['pol_syn'] - spec.syn_hn_flops * (r['ops'][8] if cfg.gate else r['calls'])) / max(r['n_syn'], 1):.0f} syn_ops "
        f"{r['syn_ops']} calls {r['calls']}) "
        f"readout/fwd {r['readout'] / r['fwd']:.2f}{gstr([r])}"
        f" | total {time.time() - t0:.0f}s")
    if a.log:
        np.save(a.log.replace(".log", "_theta.npy"), th)
    if pool:
        pool.shutdown()


if __name__ == "__main__":
    main()
