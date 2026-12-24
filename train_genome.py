"""Genome game trained by OpenAI-ES (the only learner). See evo_devo_net/genome.

  python train_genome.py --iters 100 --pairs 16 --workers 4 --log runs/genome_s0.log --ckpt checkpoints/genome_s0.npz
  python train_genome.py --control-timing 65536      # CONTROL: forced ~64k-HN net, timing only
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import time

import numpy as np

import evo_devo_net.genome.body as bodymod
import evo_devo_net.genome.net as netmod
from evo_devo_net.genome.policy import AMT_NOISE
from evo_devo_net.genome.episode import GameConfig, run_episode
from evo_devo_net.genome.es import (ELITE_TOL, Adam, EliteGA, SepCMA, elite_step, ep_seed, es_grad, es_update_flops, noise,
                                    rs_pick, top_mu_grad, top_mu_weights)
from evo_devo_net.genome.net import HAVE_NUMBA, NOOP, OP_NAMES, QUIESCE, Net, force_fill_CONTROL

_CFG = None
_FWD1 = [0]                                                                # cumulative 1-tick-equivalent forward ops (--ticks; not resumed)
_NETC = [0, 0, 0, 0, 0, 0]                                                 # cumulative learn, net forward, pol, obs, es, other (rs-init incl.; not resumed)
SLEEP_C_DEC = 2e-3


def _init(cfg):
    global _CFG
    _CFG = cfg


def _work(job):
    theta, es = job
    return run_episode(theta, _CFG, es)


def parse():
    p = argparse.ArgumentParser()
    d = GameConfig()
    for k, v in d.dict().items():
        names = ["--" + k.replace("_", "-")] + (["--fi", "--fanin-cap"] if k == "FI" else []) + (["--tg"] if k == "T_g" else [])   # aliases: --fi, --tg
        p.add_argument(*names, dest=k, type=type(v), default=v)
    p.add_argument("--iters", type=int, default=100)
    p.add_argument("--pairs", type=int, default=16)
    p.add_argument("--sigma", type=float, default=0.02)
    p.add_argument("--init-scale", type=float, default=1.0, help="ES search start: initial policy = init_scale * default init")
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--log", type=str, default="")
    p.add_argument("--ckpt", type=str, default="")
    p.add_argument("--save-every", type=int, default=10)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--top-mu", type=int, default=0, help="M > 0: gradient from the top M perturbed scores, log-rank weights")
    p.add_argument("--rs-init", type=int, default=0, help="R > 0: start at the best (min over 2 seeds, det2) of R random genomes")
    p.add_argument("--es", choices=["openai", "cma", "elite_ga"], default="openai")
    p.add_argument("--eval-seeds", type=int, default=0,
                   help="K >= 1: every candidate scored as the mean over K episode seeds shared by the whole generation; "
                        "0: legacy (openai: one seed per pair; cma/elite_ga: 1 shared seed)")
    p.add_argument("--ga-mu", type=int, default=4)
    p.add_argument("--elite", type=int, default=0, help="1: revert the update if the new centre scores < old centre - tol on the same seed")
    p.add_argument("--eval-clean", type=int, default=0,
                   help="1: also log clean_centre = the centre/top parent on the same seeds with syn_fail = hn_fail = dr = push = 0 (episodes counted)")
    p.add_argument("--control-timing", type=int, default=0, help="CONTROL: time one episode at a forced net of ~N HNs")
    p.add_argument("--control-fanin", type=int, default=16)
    a = p.parse_args()
    cfg = GameConfig(**{k: getattr(a, k) for k in d.dict()})
    if cfg.run_seed < 0:
        cfg.run_seed = a.seed
    if cfg.pop_noise > 0:
        cfg.pop = 1
    if cfg.env == "minatar":                                               # grid from the sensor spacing; declared fixed axon fee
        from evo_devo_net.genome.minatar_game import C_AXON, grid_shape
        cfg.H, cfg.W = grid_shape(cfg.px_stride)
        if cfg.c_axon == GameConfig.c_axon:
            cfg.c_axon = C_AXON
    if cfg.sleep and cfg.c_dec == GameConfig.c_dec:
        cfg.c_dec = SLEEP_C_DEC                                            # fixed decision cost with --sleep 1 (printed in config)
    return a, cfg


def pixel_detail(cfg):
    """Declared fixed rules of the pixel batch-1 flags (config line); empty when all are off."""
    d = {}
    if cfg.op_set != "all" or cfg.wire_R:
        d["arbor_detail"] = (f"op_set {cfg.op_set} (divwire: op logits other than DIVIDE/WIRE masked to -inf before the Gumbel argmax); "
                             f"wire_R {cfg.wire_R or cfg.R} (" + ("receiver" if cfg.wire_recv else "sender") + f"-owned WIRE scan radius for targets/sources; DIVIDE/CUT/obs/dy-dx heads keep R={cfg.R}); "
                             f"fan-in cap {cfg.FI}; sched {cfg.sched}; all fixed, never ramped; scan and count-head ops in learn_fl")
    if cfg.wire_recv:
        d["wire_recv_detail"] = (f"WIRE receiver-owned: deciding hidden/motor HN adds up to n = round((c+1)/2 * {cfg.bundle}) inputs "
                                 f"(count head, fixed cap {cfg.bundle}, also stops at own fan-in cap {cfg.FI}) from live HNs of any role "
                                 f"within R={cfg.R} with fan-out < {cfg.fo()}; " + ("key-ranked (key . (m_j, chem_j)), ties scan order"
                                 if cfg.morph else "sector scan (positive dot with (dy, dx)), row-major") +
                                 "; axon interface receiver-owned: the 3 obs slots show own inputs in_src[(base+s) % in_cnt] (w / w_max, source ema), "
                                 "EDIT_W / CUT act on the chosen input slot; scan and slot ops in learn_fl")
    if cfg.sf_wire:
        from evo_devo_net.genome.net import SF_AXON_FL
        r = cfg.wire_R or cfg.R
        d["sf_wire_detail"] = (f"signed-field WIRE: 3 policy heads (b, c, d) = tanh(h Wsf + bsf) (" + (
                               "sf_init 1: Wsf ~ N(0,1)/sqrt(hidden) like the other output heads, bsf 0, drawn per genome seed (incl. each "
                               "rs-init candidate) from a separate rng stream [seed, 999, 1], other params identical to sf_init 0"
                               if cfg.sf_init else "Wsf, bsf zero-initialised, no rng draw; rs-init / elite_ga start keep them 0") +
                               "; ES perturbs them like all params). Each axon made by a " + (
                               "receiver-owned WIRE (j -> i, j = SOURCE)" if cfg.wire_recv else
                               "sender-owned WIRE (i -> j, j = TARGET; " + ("key-ranked" if cfg.morph else "sector scan") + ")") +
                               f" gets w_j = clip(ws (a + b x_j + c ey/r + d ex/r), +-wm), ws = {cfg.w_max / 3.0:g} "
                               f"(WIRE_SCALE * w_max / W_MAX), wm = {cfg.w_max}, a = amount, x_j = j's current activity (same x as "
                               f"forward), (ey, ex) = j's grid offset from the decider i, r = {r} (scan radius); same rule for every role "
                               f"(no per-sensor/per-role case). The offset carries source identity only through the fixed I/O layout "
                               + ("(io_fold: sensor k at a fixed block cell, so (ey, ex) from a given decider encodes which obs index)"
                                  if cfg.io_fold else "(fixed sensor/motor cells, so (ey, ex) from a given decider encodes which sensor / motor cell)") +
                               f"; computed only for made axons (<= count-head n), {SF_AXON_FL} ops each (read x_j + offset + field + "
                               f"clip) in learn_fl; head flops in pol_fl; b = c = d = 0 -> identical to sf_wire 0")
    if cfg.io_tag:
        from evo_devo_net.genome.iotag import tag_table
        sp_ = cfg.spec()
        d["io_tag_detail"] = dict(tag_table(cfg.env, cfg.io_tag)[2], uses=(
            f"(1) key-ranked WIRE score += kt . tag_j (tag-key head {cfg.io_tag} outputs, init N(0,1)/sqrt(hidden) from rng [seed, 999, 2]); "
            + ("(2) sf-wire field += e . tag_j (e head tanh, " + ("random N(0,1)/sqrt(hidden) from rng [seed, 999, 3]" if cfg.sf_init else "zero init")
               + "); " if cfg.sf_wire else "") + f"(3) own tag appended to the policy obs ({cfg.io_tag} dims, 0 for hidden)"),
            P_with_tag=sp_.P, P_without_tag=GameConfig(**{**cfg.dict(), "io_tag": 0}).spec().P,
            cost="obs copy D+1 per decider, head flops per WIRE call (as executed), 2D per ranked candidate, 2D per made axon (sf), all in learn_fl")
    if cfg.io_fold:
        from evo_devo_net.genome.humanoid import FOLD_COLS, fold_reach
        d["io_fold_detail"] = (f"compact I/O fold (fixed function of obs/action index only): sensor k at block row k // {FOLD_COLS}, col "
                               f"k % {FOLD_COLS} (row-major obs order, columns centred on cx); motor row inserted through the block's "
                               "middle (row 6 of 13): 17 motors centred, 8 seed hidden HNs left and 8 right of them; seed HNs have no axons; "
                               f"sensors within R={cfg.R} of a motor/seed hidden HN: {fold_reach(cfg.H, cfg.W, cfg.R).size}, "
                               f"within wire_R {cfg.wire_R or cfg.R}: {fold_reach(cfg.H, cfg.W, cfg.wire_R or cfg.R).size}")
    if cfg.staged_heads or cfg.icdf_sample:
        d["policy_eval_detail"] = (f"staged_heads {cfg.staged_heads}: hidden + op head (allowed logits only), sample op, then only the "
                                   f"chosen op's argument heads (bit-identical outputs; single-row calls use the full product); "
                                   f"icdf_sample {cfg.icdf_sample}: one uniform per categorical (group's first column), inverse CDF "
                                   f"of the softmax; policy flops counted per call as executed (pol_fl/call in the log)")
    if cfg.contact_dec:
        d["contact_dec_detail"] = (f"when an HN is born (step t), every live non-quiet hidden/motor HN within R={cfg.R} of it gets one ordinary "
                                   "policy decision (all ops) at t + 1, unless it already decides at t + 1; refractory "
                                   f"{netmod.CONTACT_REF} steps per HN from its last triggered call; sensors never triggered; trigger scans "
                                   "in learn_fl (other), the calls counted in pol (and n_dec / c_dec)")
    if cfg.sensor_passive:
        d["sensor_passive_detail"] = "sensor HNs never scheduled (no policy calls, no ops, no bias/state); clamped; never divide/die"
    if cfg.sensor_once:
        d["sensor_once_detail"] = (f"sched birth2 schedule rule: sensor HNs get only their first (birth) policy call, no second call at "
                                   f"+t2={cfg.t2}; hidden/motor HNs keep both calls; with obs_lazy a sensor leaves the EMA-tracked list "
                                   "after its call; role checks in learn_fl")
    if cfg.act_softmax:
        d["act_softmax_detail"] = (f"action ~ softmax({cfg.act_softmax} u), inverse CDF of 1 uniform/step, rng [ep_seed, 12, phase] "
                                   "(pair-shared), growth + scoring; readout ops in fwd_fl")
    if cfg.motor_tile:
        d["motor_tile_detail"] = (f"motor cells y % {cfg.motor_tile} == {cfg.motor_tile - 1}; group (x // 4) % 6; role from landing cell "
                                  "(only DIVIDE fills them); seed: 1 motor per group, motor row nearest H//2, col 4b+1 with b the "
                                  "group's block nearest the centre (ties lower); no premade axons; u_g = mean x of live group-g "
                                  "motors (0 if none); readout ops in fwd_fl")
    if cfg.sensor_code != "pm1":
        d["sensor_code_detail"] = "sensor HN output = screen bit (0/1) instead of 2 bit - 1; forward flop count unchanged (dense)"
    if cfg.dopa_sched:
        from evo_devo_net.genome.episode import XCALL_GAP, XCALL_X
        d["dopa_sched_detail"] = (f"growth only: on a step with game reward != 0 or game over (MinAtar SI has no lives), every live "
                                  f"non-quiet hidden/motor HN with |x| > {XCALL_X} that is not a regular decider this step and had no "
                                  f"extra call in the last {XCALL_GAP} steps of its life gets one extra ordinary policy decision "
                                  "(full op set incl. NOOP, nothing masked/forced, obs incl. dopamine as before, same uniform keys); "
                                  "counted in n_dec/c_dec; scan (N live ops + 3/candidate) and calls (build_obs + policy + apply_ops) in learn_fl")
    if cfg.elig_obs:
        from evo_devo_net.genome.net import ELIG_RATE
        d["elig_obs_detail"] = (f"each live non-quiet hidden/motor HN with a future decision keeps, for the 3 input slots it will observe "
                                f"at that decision (in_src[(base_next + s) % in_cnt]), e1 = ema(x_src x_own) and e2 = ema(x_src x_own (da - da_bar)), "
                                f"rate {ELIG_RATE}; da = dopamine (r - reward ema), da_bar one global ema (rate {ELIG_RATE}); trace reset to 0 when "
                                "its slot's axon changes (source id or birth step); 6 values appended to the policy obs (0 for an empty or "
                                "untracked slot); EDIT_W/CUT unchanged (policy decides); all trace ops in learn_fl; growth steps counted")
    if cfg.rf_wire:
        d["rf_wire_detail"] = (f"op RF_WIRE (last op logit) by a live hidden/motor HN: r = {netmod.RF_RADII}[slot head], R_max {netmod.RF_RMAX} "
                               f"(fixed cap); candidates = live sensors and HNs j != i in the Euclidean disc r with fan-out < {cfg.fo()}, "
                               f"not already inputs; genome head ({netmod.RF_HEAD_P} params in theta: {netmod.RF_IN} -> tanh {netmod.RF_H} -> 2) "
                               "queried once per candidate on (dy, dx)/R_max, class one-hot (sensor channel 0..5 or 6 = HN), own m (4); "
                               f"source activity not an input; w = {cfg.w_max} tanh(o0) (no default weight); keep iff o1 > {netmod.RF_GATE_TH} "
                               f"(fixed threshold); kept added by descending o1 until own fan-in cap {cfg.FI}; one rf-wire per HN life "
                               f"(fixed rule); applied after the other ops of the step; {netmod.RF_CAND_FL} ops per head query "
                               f"(2 x {netmod.RF_MACS} MACs + tanh/input) + scan/selection/writes in learn_fl")
    if cfg.hn_id:
        d["hn_id_detail"] = (f"{cfg.hn_id}-dim identity obs 2u-1, u = hash_uniform(ep_seed, {netmod.HNID_T}, birth index): seed HNs "
                             "0.. in cell order, newborns next in birth order; never from the parent; same map for both pair members; "
                             "computed for deciders at observation time, ops in learn_fl")
    if cfg.lat_sig:
        d["lat_sig_detail"] = (f"obs += {cfg.n_op_logits()} values: per op logit, fraction of neighbour cells within R={cfg.R} whose live HN's "
                               f"last decision took that op at a step in [t-{netmod.LAT_T}, t); reset at birth; built for deciders only, "
                               "ops in learn_fl")
    if cfg.ticks != 1:
        d["ticks_detail"] = (f"{cfg.ticks} forward hops per env step on the same frame, action after the last; decisions and "
                             "step budget in env steps; ratio_cum vs K-tick forward and ratio_cum_1tick vs the first tick only")
    return d


def control_timing(a, cfg):
    """CONTROL (breaks the framework: net filled and wired without agents). Timing only."""
    W = max(cfg.W, int(np.ceil(a.control_timing / cfg.H)))
    cfg = GameConfig(**{**cfg.dict(), "W": W})
    net = cfg.net()
    force_fill_CONTROL(net, a.control_fanin, np.random.default_rng(0))
    spec = cfg.spec()
    theta = spec.init(a.seed)
    b2 = spec.unpack(theta)[3]
    b2[NOOP] = b2[QUIESCE] = 3.0                                          # CONTROL: N stays ~fixed, most HNs QUIESCE after a few decisions
    run_episode(theta, GameConfig(**{**cfg.dict(), "H": 16, "W": 64, "T_g": 2, "T_s": 2, "pools": 0}), 0)   # compile
    t0 = time.time()
    r = run_episode(theta, cfg, 1, net=net)
    dt = time.time() - t0
    print(f"CONTROL timing H={cfg.H} W={cfg.W} N={r['N']} axons={r['axons']} steps={r['steps']} "
          f"wall={dt:.1f}s steps/s={r['steps'] / dt:.1f} growth steps/s={cfg.T_g / r['wall_g']:.1f} "
          f"scoring steps/s={cfg.T_s / r['wall_s']:.1f} fwd_fl/step={r['fwd_fl'] / r['steps']:.0f} "
          f"learn_fl/step={r['learn_fl'] / r['steps']:.0f} decisions/HN={r['n_dec'] / r['N']:.2f} ratio={r['learn_fl'] / r['fwd_fl']:.3f}", flush=True)


def _work_cfg(job):
    cfg, theta, es = job
    return run_episode(theta, cfg, es)


def rs_init(a, cfg, spec, pool):
    """Random-search start: R genomes init_scale * spec.init(seed * 1000 + j), each with det=2 on the
    same 2 episode seeds; the centre starts at the best min. Returns theta, steps, fwd and learn flops, log line."""
    c2 = GameConfig(**{**cfg.dict(), "det": 2})
    ths = [a.init_scale * spec.init(a.seed * 1000 + j) for j in range(a.rs_init)]
    es2 = [ep_seed(a.seed, 10 ** 6, e) for e in range(2)]
    jobs = [(c2, ths[j], es2[e]) for j in range(a.rs_init) for e in range(2)]
    res = pool.map(_work_cfg, jobs) if pool else [_work_cfg(j) for j in jobs]
    sc = np.array([r["score"] for r in res]).reshape(a.rs_init, 2)
    b = rs_pick(sc)
    _FWD1[0] += sum(r.get("fwd1_fl", r["fwd_fl"]) for r in res)
    msg = f"rs_init best {sc[b].min():.1f} {sc[b].mean():.1f} (genome {b} of {a.rs_init}, {len(jobs)} episodes) {net_cost(res)}"
    return (ths[b], sum(r["steps"] for r in res), sum(r["fwd_fl"] for r in res),
            sum(r["learn_fl"] for r in res), msg)


def main():
    a, cfg = parse()
    if a.control_timing:
        return control_timing(a, cfg)
    spec = cfg.spec()
    P = spec.P
    logf = open(a.log, "a") if a.log else None

    def log(s):
        print(s, flush=True)
        if logf:
            logf.write(s + "\n")
            logf.flush()

    theta, opt, it0, cum_steps = a.init_scale * spec.init(a.seed), Adam(P, a.lr), 0, 0
    cum_fwd = cum_learn = 0
    if a.resume and a.ckpt and os.path.exists(a.ckpt):
        z = np.load(a.ckpt)
        theta, opt.m, opt.v, opt.t = z["theta"], z["m"], z["v"], int(z["t"])
        it0, cum_steps = int(z["it"]) + 1, int(z["cum_steps"])
        cum_fwd, cum_learn = int(z["cum_fwd"]), int(z["cum_learn"])
        log(f"resumed from {a.ckpt} at iter {it0}")
    log("config " + json.dumps({**cfg.dict(), "P": P, "N_cap": cfg.H * cfg.W, "pairs": a.pairs, "sigma": a.sigma, "init_scale": a.init_scale,
                                "lr": a.lr, "seed": a.seed, "es": a.es, "eval_seeds": a.eval_seeds,
                                "es_detail": {"openai": "antithetic pairs, Adam", "cma": f"sep-CMA, mirrored, lambda {2 * a.pairs}, mu {a.pairs} log weights, CSA, sigma0 {a.sigma}",
                                              "elite_ga": f"(mu+lambda), mu {a.ga_mu}, lambda {2 * a.pairs} antithetic children, fixed sigma {a.sigma}, parents re-scored"}[a.es], "workers": a.workers, "numba": HAVE_NUMBA,
                                "policy_flops_per_decision": spec.flops,
                                "sleep_detail": ("SLEEP(amount): next decision after round(K * 2^(3 (amount + 1))) steps; early wake at t+1 "
                                                 "for sleepers within R of a divide/die, or owning an axon removed by a death; "
                                                 f"bucket queue, all scheduler ops in learn_fl; c_dec {cfg.c_dec} fixed") if cfg.sleep else None,
                                "sched_detail": (f"birth2: each HN calls the policy at its first step (seed t=0, child birth+1) and t2={cfg.t2} "
                                                 "steps later, then never; bucket queue, scheduler ops in learn_fl") if cfg.sched == "birth2" else
                                                (f"birth1: each HN calls the policy once, at its first step (seed t=0, child birth+1); "
                                                 "bucket queue, scheduler ops in learn_fl") if cfg.sched == "birth1" else
                                                (f"birth1e: each HN calls the policy at most once: at its first step (seed t=0, child birth+1) if a live HN "
                                                 f"is within R={cfg.R}, else at the step after a newborn appears within R; never otherwise; trigger driven by "
                                                 "divide events (windows around newborns only), ops in learn_fl") if cfg.sched == "birth1e" else None,
                                "dr_detail": (f"dr {cfg.dr}: per-element log-uniform factors, log-range x dr/{bodymod.DR_REF} of {bodymod.DR_RANGE} "
                                              "(inertia scaled with mass; friction one factor per geom, all columns; gear column 0); "
                                              f"rng [ep_seed, {bodymod.DR_KEY}] (pair/generation share ep seeds); growth + scoring; per-Body MjModel copy + mj_setConst; "
                                              "never observed; draws/writes in rule_fl (learn_fl); clean = standard model") if cfg.dr else None,
                                "push_detail": (f"push {cfg.push}: torso xfrc [Fx,0,0,0,tau_y,0], |Fx|~U{bodymod.PUSH_F}, |tau_y|~U{bodymod.PUSH_TQ}, random signs, "
                                                f"{bodymod.PUSH_FRAMES} frames (1 body step) then zeroed; distinct scoring steps in [{bodymod.PUSH_T0}, T_s-1); "
                                                f"rng [ep_seed, {bodymod.PUSH_KEY}]; ops (16/push + 1/step) in rule_fl (learn_fl)") if cfg.push else None,
                                "fail_detail": (f"scoring-phase gate drawn after growth (policy never sees it): syn_fail {cfg.syn_fail} per live axon, "
                                                f"key hash(ep_seed, {netmod.SYN_FAIL_T}, (src, dst, born_src, born_dst)); hn_fail {cfg.hn_fail} per hidden-role HN, "
                                                f"key hash(ep_seed, {netmod.HN_FAIL_T}, (cell, born)), all its outgoing axons gated; pair/generation share ep seeds; "
                                                "silenced axons still counted in fan-in (norm/mean divisors); stored in_w never written (masked copy); "
                                                f"gate ops ({netmod.FAIL_OPS}/hash + 1/axon) = rule_fl, added to learn_fl") if (cfg.syn_fail or cfg.hn_fail) else None,
                                "cmd_detail": (f"cmd {cfg.cmd}: v* per {bodymod.CMD_SEG}-step segment ~ U[{bodymod.CMD_LO}, {bodymod.CMD_HI}], "
                                               f"rng [ep_seed, {bodymod.CMD_KEY}, 0] growth / [ep_seed, {bodymod.CMD_KEY}, 1] scoring (pair-shared); "
                                               f"r = {bodymod.CMD_BASE} - |v_x - v*| - {bodymod.CTRL_COST}|u|^2; "
                                               + ("18th sensor HN (row 0, col cx+9) clamped to tanh(v*/3); " if cfg.cmd == 1 else "CONTROL command-blind (17 sensors); ")
                                               + "schedule ops in rule_fl (learn_fl)") if cfg.cmd else None,
                                "cripple_detail": (f"cripple: per {bodymod.CRIP_SEG}-step segment one actuator j ~ U{{0..5}} gear x g ~ U{bodymod.CRIP_G} "
                                                   f"(on top of dr), rng [ep_seed, {bodymod.CRIP_KEY}, 0] growth / [ep_seed, {bodymod.CRIP_KEY}, 1] scoring "
                                                   "(pair-shared); per-Body MjModel copy; never observed; reward unchanged; ops in rule_fl (learn_fl)") if cfg.cripple else None,
                                "eval_clean": a.eval_clean,
                                "wire_count_detail": (f"WIRE count head c (separate output, tanh, no noise): n = round((c+1)/2 * {cfg.bundle}); "
                                                      "weight still from amount") if cfg.wc() else None,
                                "BUNDLE": netmod.BUNDLE, "W_MAX": netmod.W_MAX, "B_MAX": netmod.B_MAX,
                                "EDIT_SCALE": netmod.EDIT_SCALE, "WIRE_SCALE": netmod.WIRE_SCALE,
                                "N_SLOTS": netmod.N_SLOTS, "AMT_NOISE": AMT_NOISE, "elite": a.elite,
                                "elite_tol": ELITE_TOL, "top_mu": a.top_mu,
                                "top_mu_weights": [round(x, 4) for x in top_mu_weights(a.top_mu)] if a.top_mu else None,
                                "rs_init": a.rs_init, "rs_pool": f"init_scale * init(seed*1000+j), j<{a.rs_init}, det2, 2 shared ep seeds, best min", "MULTI_K": netmod.MULTI_K, "MULTI_CAP": netmod.MULTI_CAP,
                                "BODY_MAP_SEED": netmod.BODY_MAP_SEED, "body_map": "g_c ~ U[0.5,3], th_c ~ N(0,1) on obs/scale, per column", "multi_fill": "row-major over radius R",
                                "child_init": netmod.CHILD_INIT,
                                "RF_SIGMA": netmod.RF_SIGMA, "RF_C_RANGE": netmod.RF_C_RANGE,
                                "rf_map": "row 0, 17 blocks of rf_span//17 columns centred, c = linspace(RF_C_RANGE) per block column; seed sensors at block centres",
                                "noise": "unit_noise * N(0,1) from hash(ep_seed, cell, t + 1e7), hidden+motor, growth+scoring",
                                "pop_map": "pop: row 0 col c -> sensor (c-cx+8) mod 17, row H-1 col c -> motor (c-cx+3) mod 6 (seed I/O cells unchanged); role from cell at birth; torque_j = clip(mean x over live block-j motor HNs, -1, 1), 0 if none",
                                "pop_noise_detail": "pop_noise * N(0,1): sensors hash(ep_seed, cell, t + 2e7), hidden+motor hash(ep_seed, cell, t + 1e7); growth+scoring; noise and readout ops logged separately (not fwd, not learn)",
                                "MU_SCALE": netmod.MU_SCALE, "tau_max": netmod.JOINT_LIMIT,
                                "mu_blocks": "6 equal column blocks of mu_span//6, centred; seed motors at block centres",
                                "binary_detail": {"hidden": "x = sign(sum w x + b) (norm ignored)", "sign0": netmod.SIGN_ZERO,
                                                  "sensor": "unit c on channel ch=s_blk[c]: sign(obs_n[ch] - theta_c)",
                                                  "theta": f"(2 hash_uniform({netmod.BIN_TH_SEED}, 0, cell) - 1) * {netmod.BIN_TH_SD} sd_ch, sd = fixed std table (body.obs_sd, seeded random-torque run), in obs/scale units",
                                                  "motor": "x = clip(mean over live inputs of w x, -1, 1), 0 if none; torque_j = mean over block j",
                                                  "cost": "sensor 2 ops/unit/step + hidden 1 compare/step in fwd_fl; table one-off"} if cfg.binary else None,
                                "periph_noise_detail": "periph_noise * N(0,1): sensor-role units hash(ep_seed, cell, t + 2e7) before the hop, motor-role units hash(ep_seed, cell, t + 1e7) after it; hidden clean; growth+scoring; torque_j = clip(mean over block j, -1, 1); noise ops in noise_fl (not fwd, not learn)" if cfg.periph_noise else None,
                                "FI_cap": cfg.FI, "FO_cap": cfg.fo(),
                                "FI_geom_max": (2 * cfg.R + 1) ** 2 - 1,
                                "w_max_detail": {"w_max": cfg.w_max, "EDIT_step": netmod.EDIT_SCALE * cfg.w_max / netmod.W_MAX,
                                                 "WIRE_w": f"{netmod.WIRE_SCALE * cfg.w_max / netmod.W_MAX} * amount, clip +-{cfg.w_max}",
                                                 "obs_own_axon_w": f"w / {cfg.w_max}",
                                                 "cap_hit": "WIRE adds nothing to capped targets / capped sender; no auto-cut or reroute"},
                                "morph_consts": {"M_DIM": netmod.M_DIM, "KEY_DIM": netmod.KEY_DIM, "CHEM_R": netmod.CHEM_R,
                                                 "CHEM_DECAY": netmod.CHEM_DECAY, "OBS_MORPH": netmod.OBS_MORPH,
                                                 "pos_scale": "col offset / (sensor_span/2)", "obs_dim": spec.obs_dim,
                                                 "n_ops": spec.n_ops, "n_out": spec.n_out}, **pixel_detail(cfg)}))
    pool = mp.get_context("fork").Pool(a.workers, _init, (cfg,)) if a.workers > 1 else None
    if pool is None:
        _init(cfg)
    if a.rs_init and it0 == 0:
        theta, n_st, f_rs, l_rs, msg = rs_init(a, cfg, spec, pool)
        cum_steps += n_st
        cum_fwd += f_rs
        cum_learn += l_rs
        log(msg)
    assert not a.eval_clean or a.es != "openai", "--eval-clean is implemented for --es cma / elite_ga"
    if a.es != "openai":
        return run_pop_es(a, cfg, spec, theta, pool, log, it0, cum_steps, cum_fwd, cum_learn)
    for it in range(it0, a.iters):
        t0 = time.time()
        K = a.eval_seeds
        if K:                                                              # shared seeds, mean over K
            sh = [ep_seed(a.seed, it, 1000 + k) for k in range(K)]
            eps = np.stack([noise(a.seed, it, k, P) for k in range(a.pairs)])
            ths = [theta + a.sigma * eps[k] for k in range(a.pairs)] + [theta - a.sigma * eps[k] for k in range(a.pairs)]
            sc, res, _ = evaluate(ths, sh, pool)
            seeds = sh
            g = top_mu_grad(eps, sc[: a.pairs], sc[a.pairs:], a.sigma, a.top_mu) if a.top_mu else \
                es_grad(eps, sc[: a.pairs], sc[a.pairs:], a.sigma)
            cres = []

            def centre_eval(th_old, th_new):
                s2, r2, info = evaluate([th_old, th_new], sh, pool)
                cres.extend(info)
                cres_res.extend(r2)
                return s2[0], s2[1]

            cres_res = []
            theta, centre, reverted = elite_step(theta, opt, g, centre_eval, bool(a.elite))
            res = res + cres_res
            npop = 2 * a.pairs * K
            log_it(a, it, t0, res, npop, sc, centre, reverted, cres[0] if reverted else cres[1], P, log,
                   es_update_flops(a.pairs, P), cums := [cum_steps, cum_fwd, cum_learn])
            cum_steps, cum_fwd, cum_learn = cums
            save_ckpt(a, it, theta, opt, cum_steps, cum_fwd, cum_learn)
            continue
        eps = np.stack([noise(a.seed, it, k, P) for k in range(a.pairs)])
        seeds = [ep_seed(a.seed, it, k) for k in range(a.pairs)]
        jobs = [(theta + a.sigma * eps[k], seeds[k]) for k in range(a.pairs)] + \
               [(theta - a.sigma * eps[k], seeds[k]) for k in range(a.pairs)]
        res = pool.map(_work, jobs) if pool else [_work(j) for j in jobs]
        sc = np.array([r["score"] for r in res])
        if a.top_mu:
            g = top_mu_grad(eps, sc[: a.pairs], sc[a.pairs:], a.sigma, a.top_mu)
        else:
            g = es_grad(eps, sc[: a.pairs], sc[a.pairs:], a.sigma)
        # centre: old and new centres scored on the same episode seed (2 episodes, counted)
        cres = []

        def centre_eval(th_old, th_new):
            cj = [(th_old, seeds[0]), (th_new, seeds[0])]
            cres.extend(pool.map(_work, cj) if pool else [_work(j) for j in cj])
            return cres[0]["score"], cres[1]["score"]

        theta, centre, reverted = elite_step(theta, opt, g, centre_eval, bool(a.elite))
        res = res + cres
        ret = np.array([r["ret"] for r in res[: 2 * a.pairs]])
        N = np.array([r["N"] for r in res[: 2 * a.pairs]])
        ax = np.array([r["axons"] for r in res[: 2 * a.pairs]])
        steps = sum(r["steps"] for r in res)
        cum_steps += steps
        ops = sum(r["ops"] for r in res)
        fwd = sum(r["fwd_fl"] for r in res)
        learn = sum(r["learn_fl"] for r in res) + es_update_flops(a.pairs, P)
        cum_fwd += fwd
        cum_learn += learn
        opf = " ".join(f"{n}={c / max(ops.sum(), 1):.2f}" for n, c in zip(OP_NAMES, ops))
        cn = cres[0] if reverted else cres[1]                              # the accepted centre's episode
        log(f"it {it} steps {cum_steps} centre {centre:.1f}{' reverted' if reverted else ''} "
            f"centre_N {cn['N']} centre_mu {cn['n_motor']} centre_axons {cn['axons']} centre_srow {cn['n_srow']} ret mean {ret.mean():.1f} max {ret.max():.1f} min {ret.min():.1f} "
            f"score mean {sc.mean():.1f} N mean {N.mean():.0f} max {N.max()} axons mean {ax.mean():.0f} "
            f"mu mean {np.mean([r['n_motor'] for r in res[: 2 * a.pairs]]):.0f} "
            f"ops [{opf}] wall {time.time() - t0:.1f}s fwd_fl/step {fwd / steps:.0f} "
            f"learn_fl/step {learn / steps:.0f} ratio {learn / max(fwd, 1):.3f} ratio_cum {cum_learn / max(cum_fwd, 1):.3f} "
            f"noise_fl/step {sum(r['noise_fl'] for r in res) / steps:.0f} readout_fl/step {sum(r['ro_fl'] for r in res) / steps:.0f}")
        save_ckpt(a, it, theta, opt, cum_steps, cum_fwd, cum_learn)
    if pool:
        pool.close()


def save_ckpt(a, it, theta, opt, cum_steps, cum_fwd, cum_learn):
    if a.ckpt and ((it + 1) % a.save_every == 0 or it + 1 == a.iters):
        os.makedirs(os.path.dirname(a.ckpt) or ".", exist_ok=True)
        np.savez(a.ckpt, theta=theta, m=opt.m, v=opt.v, t=opt.t, it=it, cum_steps=cum_steps,
                 cum_fwd=cum_fwd, cum_learn=cum_learn)


def evaluate(thetas, seeds, pool):
    """Each theta on every shared seed. Returns mean scores, all episode results, and per-theta info
    (mean score, mean N / axons over its seeds)."""
    jobs = [(th, s) for th in thetas for s in seeds]
    res = pool.map(_work, jobs) if pool else [_work(j) for j in jobs]
    K = len(seeds)
    info = []
    for i in range(len(thetas)):
        rr = res[i * K:(i + 1) * K]
        info.append(dict(score=float(np.mean([r["score"] for r in rr])), N=float(np.mean([r["N"] for r in rr])),
                         axons=float(np.mean([r["axons"] for r in rr])), n_motor=float(np.mean([r["n_motor"] for r in rr])),
                         n_srow=float(np.mean([r["n_srow"] for r in rr])),
                         ret=float(np.mean([r["ret"] for r in rr])), ax_cost=float(np.mean([r["ax_cost"] for r in rr])),
                         dec_cost=float(np.mean([r["dec_cost"] for r in rr])), n_wake=float(np.mean([r["n_wake"] for r in rr])),
                         dpn=float(np.mean([r["n_dec"] / max(r["N"], 1) for r in rr])),
                         xpn=float(np.mean([r.get("n_xcall", 0) / max(r["N"], 1) for r in rr])),
                         cdec=float(np.mean([r.get("n_cdec", 0) for r in rr])),
                         ndec=float(np.mean([r["n_dec"] for r in rr])),
                         xev=float(np.mean([r.get("n_xev", 0) for r in rr])),
                         dpe=float(np.mean([r["n_dec"] / max(r["n_ever"], 1) for r in rr])),
                         fanin=float(np.mean([r["fanin"] for r in rr])),
                         fanout=float(np.mean([r["fanout"] for r in rr])),
                         n_hidden=float(np.mean([r["n_hidden"] for r in rr])), n_wired_s=float(np.mean([r["n_wired_s"] for r in rr])),
                         len_s=float(np.mean([r["len_s"] for r in rr])),
                         n_policy=float(np.mean([r["n_policy"] for r in rr])), act_H=float(np.mean([r["act_H"] for r in rr])),
                         act_Hemp=float(np.mean([r["act_Hemp"] for r in rr]))))
    return np.array([d["score"] for d in info]), res, info


def net_cost(res, es_fl=0):
    """Headline cost: learn_fl / net forward (forward minus sensor encoding and action scaling), this iteration and
    cumulative, with the split policy calls / observation / ES update / other (writes, scheduler, dopamine)."""
    lrn = sum(r["learn_fl"] for r in res) + es_fl
    fn = sum(r["fwd_net_fl"] for r in res)
    p_, o_ = sum(r["pol_fl"] for r in res), sum(r["obs_fl"] for r in res)
    for k, v in enumerate((lrn, fn, p_, o_, es_fl, lrn - es_fl - p_ - o_)):
        _NETC[k] += v
    d = max(_NETC[1], 1)
    return (f"ratio_net {lrn / max(fn, 1):.3f} ratio_net_cum {_NETC[0] / d:.3f} (pol {_NETC[2] / d:.3f} obs {_NETC[3] / d:.3f} "
            f"es {_NETC[4] / d:.3f} other {_NETC[5] / d:.3f}) fwd_net_fl/step {fn / max(sum(r['steps'] for r in res), 1):.0f} "
            f"pol_fl/call {p_ / max(sum(r['n_dec'] for r in res), 1):.0f} ")


def log_it(a, it, t0, res, npop, sc, centre, reverted, cn, P, log, es_fl, cums, extra=""):
    """One log line; updates cums = [steps, fwd, learn] in place (all episodes counted)."""
    pop = res[:npop]
    ret = np.array([r["ret"] for r in pop])
    N = np.array([r["N"] for r in pop])
    ax = np.array([r["axons"] for r in pop])
    steps = sum(r["steps"] for r in res)
    fwd = sum(r["fwd_fl"] for r in res)
    learn = sum(r["learn_fl"] for r in res) + es_fl
    cums[0] += steps
    cums[1] += fwd
    cums[2] += learn
    ops = sum(r["ops"] for r in res)
    opf = " ".join(f"{n}={c / max(ops.sum(), 1):.2f}" for n, c in zip(OP_NAMES, ops))
    if a.sleep:                                                            # score split, decisions per HN, ratio with noise+readout
        while len(cums) < 5:
            cums.append(0)
        cums[3] += sum(r["noise_fl"] for r in res)
        cums[4] += sum(r["ro_fl"] for r in res)
        pdpn = np.mean([r["n_dec"] / max(r["N"], 1) for r in pop])
        extra += (f"centre_ret {cn['ret']:.1f} centre_axcost {cn['ax_cost']:.3f} centre_deccost {cn['dec_cost']:.3f} "
                  f"centre_dec/HN {cn['dpn']:.2f} centre_wakes {cn['n_wake']:.0f} dec/HN mean {pdpn:.2f} "
                  f"ratio_cum_incl_noise_ro {cums[2] / max(cums[1] + cums[3] + cums[4], 1):.3f} ")
    if a.periph_noise and not a.sleep:                                     # ratio with noise ops in the denominator
        while len(cums) < 4:
            cums.append(0)
        cums[3] += sum(r["noise_fl"] for r in res)
        extra += f"ratio_cum_incl_noise {cums[2] / max(cums[1] + cums[3], 1):.3f} "
    if a.dr or a.push or a.cripple:                                                  # dr/push ops (inside learn_fl) + simulator-side wall
        extra += (f"rule_fl/step {sum(r['rule_fl'] for r in res) / steps:.1f} "
                  f"sim_wall_dr_push {sum(r['sim_wall'] for r in res):.3f}s ")
    if a.syn_fail or a.hn_fail:                                            # failure-gate ops (already inside learn_fl)
        extra += (f"rule_fl/step {sum(r['rule_fl'] for r in res) / steps:.0f} "
                  f"ax_fail frac {sum(r['n_ax_fail'] for r in pop) / max(sum(r['axons'] for r in pop), 1):.3f} ")
    if a.sched in ("birth2", "birth1", "birth1e") or a.bundle != netmod.BUNDLE or a.wire_count:   # decisions per HN (ever alive / at end), fan-in
        extra += (f"centre_dec/HN_ever {cn['dpe']:.2f} centre_dec/HN_end {cn['dpn']:.2f} centre_fanin {cn['fanin']:.2f} "
                  f"dec/HN_ever mean {np.mean([r['n_dec'] / max(r['n_ever'], 1) for r in pop]):.2f} "
                  f"dec/HN_ever max {np.max([r['n_dec'] / max(r['n_ever'], 1) for r in pop]):.2f} "
                  f"fanin mean {np.mean([r['fanin'] for r in pop]):.2f} ")
    if a.w_max != GameConfig.w_max or a.fan_out or a.FI != GameConfig.FI:   # quantal synapses: fan-in/out, N, axons
        extra += (f"centre_fanin {cn['fanin']:.2f} centre_fanout {cn['fanout']:.2f} "
                  f"fanin mean {np.mean([r['fanin'] for r in pop]):.2f} fanout mean {np.mean([r['fanout'] for r in pop]):.2f} ")
    if a.dopa_sched:                                                       # extra event calls: per HN, events, op shares
        xo = sum(r["xops"] for r in res)
        xof = " ".join(f"{n}={c / max(xo.sum(), 1):.2f}" for n, c in zip(OP_NAMES, xo))
        extra += (f"centre_xcall/HN {cn['xpn']:.2f} centre_xev {cn['xev']:.0f} "
                  f"xcall/HN mean {np.mean([r['n_xcall'] / max(r['N'], 1) for r in pop]):.2f} "
                  f"xcall frac of dec {sum(r['n_xcall'] for r in res) / max(sum(r['n_dec'] for r in res), 1):.3f} xops [{xof}] ")
    if a.contact_dec or a.io_fold:                                         # decision rate: calls / (end policy HNs x growth steps)
        dr_ = lambda r, k: r[k] / max(r["n_policy"], 1) / max(a.T_g, 1)
        extra += (f"centre_dec {cn['ndec']:.0f} centre_cdec {cn['cdec']:.0f} centre_Npol {cn['n_policy']:.0f} "
                  f"centre_dec/HN/step {cn['ndec'] / max(cn['n_policy'], 1) / max(a.T_g, 1):.4f} "
                  f"centre_cdec/HN/step {cn['cdec'] / max(cn['n_policy'], 1) / max(a.T_g, 1):.4f} "
                  f"dec/HN/step mean {np.mean([dr_(r, 'n_dec') for r in pop]):.4f} cdec/HN/step mean {np.mean([dr_(r, 'n_cdec') for r in pop]):.4f} "
                  f"cdec frac of dec {sum(r['n_cdec'] for r in res) / max(sum(r['n_dec'] for r in res), 1):.3f} ")
    if a.env == "humanoid":                                                # terminating task: scoring length, growth resets
        extra += (f"centre_ret {cn['ret']:.1f} centre_len {cn['len_s']:.0f} centre_hidN {cn['n_hidden']:.0f} "
                  f"len mean {np.mean([r['len_s'] for r in pop]):.0f} grow_resets mean {np.mean([r['n_reset'] for r in pop]):.1f} ")
    if a.env == "minatar":                                                 # pixel genome: hidden N, wired sensors, fan-in, dec/HN, scoring length
        extra += (f"centre_ret {cn['ret']:.1f} centre_hidN {cn['n_hidden']:.0f} centre_wired_s {cn['n_wired_s']:.0f} "
                  f"centre_fanin {cn['fanin']:.2f} centre_dec/HN {cn['dpn']:.2f} centre_len {cn['len_s']:.0f} "
                  f"hidN mean {np.mean([r['n_hidden'] for r in pop]):.0f} wired_s mean {np.mean([r['n_wired_s'] for r in pop]):.0f} "
                  f"wired_s max {np.max([r['n_wired_s'] for r in pop])} ")
        _FWD1[0] += sum(r["fwd1_fl"] for r in res)
        extra += (f"centre_N_policy {cn['n_policy']:.0f} N_policy mean {np.mean([r['n_policy'] for r in pop]):.0f} "
                  f"N_policy max {np.max([r['n_policy'] for r in pop])} centre_actH {cn['act_H']:.3f} centre_actHemp {cn['act_Hemp']:.3f} "
                  f"actHemp mean {np.mean([r['act_Hemp'] for r in pop]):.3f} ")
        if a.ticks != 1:
            extra += (f"fwd_fl/tick {fwd / steps / a.ticks:.0f} fwd1_fl/step {sum(r['fwd1_fl'] for r in res) / steps:.0f} "
                      f"ratio_cum_1tick {cums[2] / max(_FWD1[0], 1):.3f} ")
    net_c = net_cost(res, es_fl)
    log(f"it {it} steps {cums[0]} centre {centre:.1f}{' reverted' if reverted else ''} best {sc.max():.1f} centre_len {cn['len_s']:.0f} {net_c}"
        f"centre_N {cn['N']:.0f} centre_mu {cn['n_motor']:.0f} centre_axons {cn['axons']:.0f} centre_srow {cn['n_srow']:.0f} "
        f"ret mean {ret.mean():.1f} max {ret.max():.1f} min {ret.min():.1f} score mean {sc.mean():.1f} "
        f"N mean {N.mean():.0f} max {N.max()} axons mean {ax.mean():.0f} {extra}ops [{opf}] wall {time.time() - t0:.1f}s "
        f"fwd_fl/step {fwd / steps:.0f} learn_fl/step {learn / steps:.0f} ratio {learn / max(fwd, 1):.3f} "
        f"ratio_cum {cums[2] / max(cums[1], 1):.3f} noise_fl/step {sum(r['noise_fl'] for r in res) / steps:.0f} readout_fl/step {sum(r['ro_fl'] for r in res) / steps:.0f}")


def run_pop_es(a, cfg, spec, theta, pool, log, it0, cum_steps, cum_fwd, cum_learn):
    """sep-CMA-ES or (mu+lambda) elite GA. All candidates of a generation share the same K episode seeds."""
    import pickle
    K = max(a.eval_seeds, 1)
    lam = 2 * a.pairs
    if a.resume and a.ckpt and os.path.exists(a.ckpt + ".pkl"):
        with open(a.ckpt + ".pkl", "rb") as f:
            st = pickle.load(f)
        es, it0, cum_steps, cum_fwd, cum_learn = st["es"], st["it"] + 1, st["cum_steps"], st["cum_fwd"], st["cum_learn"]
        log(f"resumed from {a.ckpt}.pkl at iter {it0}")
    else:
        es = SepCMA(theta, a.sigma, lam, a.seed) if a.es == "cma" else EliteGA(theta, a.sigma, a.ga_mu, lam, a.seed)
    cums = [cum_steps, cum_fwd, cum_learn]
    if a.resume and a.ckpt and os.path.exists(a.ckpt + ".pkl"):
        cums += list(st.get("cum_nr", []))
    for it in range(it0, a.iters):
        t0 = time.time()
        sh = [ep_seed(a.seed, it, 1000 + k) for k in range(K)]
        cands = es.ask(it)
        if a.es == "cma":
            sc, res, info = evaluate(cands, sh, pool)
            es.tell(sc)
            csc, cres, cinfo = evaluate([es.m], sh, pool)                  # the new mean, same seeds (counted)
            centre, cn, extra = csc[0], cinfo[0], f"sigma {es.sigma:.4f} Cmean {es.C.mean():.3f} "
            res = res + cres
            npop = lam * K
        else:
            n_par = len(es.parents)
            sc, res, info = evaluate(cands, sh, pool)                      # parents re-scored on this generation's seeds
            centre, cn = sc[0], info[0]                                    # last generation's top parent, re-scored
            es.tell(sc)
            extra = f"parents {n_par} "
            npop = len(cands) * K
        if a.eval_clean:                                                   # same centre / top parent, same seeds, rule off (counted)
            th_c = es.m if a.es == "cma" else cands[0]
            c0 = GameConfig(**{**cfg.dict(), "syn_fail": 0.0, "hn_fail": 0.0, "dr": 0.0, "push": 0, "cripple": 0})
            jobs = [(c0, th_c, s) for s in sh]
            rc = pool.map(_work_cfg, jobs) if pool else [_work_cfg(j) for j in jobs]
            res = res + rc
            extra += (f"clean_centre {np.mean([r['score'] for r in rc]):.1f} clean_centre_N {np.mean([r['N'] for r in rc]):.0f} "
                      f"clean_centre_fanin {np.mean([r['fanin'] for r in rc]):.2f} ")
        log_it(a, it, t0, res, npop, sc, centre, False, cn, spec.P, log, es.flops(), cums, extra)
        if a.ckpt and ((it + 1) % a.save_every == 0 or it + 1 == a.iters):
            os.makedirs(os.path.dirname(a.ckpt) or ".", exist_ok=True)
            with open(a.ckpt + ".pkl", "wb") as f:
                pickle.dump(dict(es=es, it=it, cum_steps=cums[0], cum_fwd=cums[1], cum_learn=cums[2], cum_nr=cums[3:]), f)
    if pool:
        pool.close()


if __name__ == "__main__":
    main()
