"""Phase 2: train many hyper-neurons (market credit, axon fees) to grow a forager.

Example:
    python train_scale.py --n-agents 512 --iterations 500
"""
from __future__ import annotations

import argparse
import csv
import json
import os

import torch

from evo_devo_net import get_device
from evo_devo_net.scale import ScaleConfig, ScaleMAPPO


def parse() -> ScaleConfig:
    cfg = ScaleConfig()
    e, p = cfg.env, cfg.ppo
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-agents", type=int, default=e.n_agents)
    ap.add_argument("--n-sensors", type=int, default=e.n_sensors)
    ap.add_argument("--sensor-radius", type=float, default=e.sensor_radius)
    ap.add_argument("--sensor-contrast", action="store_true", help="sensors report level minus the ring mean")
    ap.add_argument("--contrast-gain", type=float, default=e.contrast_gain)
    ap.add_argument("--food-sigma", type=float, default=e.food_sigma, help="width of the food patch (its gradient)")
    ap.add_argument("--no-direct", action="store_true", help="no sensor -> motor candidates")
    ap.add_argument("--placement", default=e.placement, help="strips | random | center")
    ap.add_argument("--k-near", type=int, default=e.k_near)
    ap.add_argument("--k-far", type=int, default=e.k_far)
    ap.add_argument("--max-out", type=int, default=e.max_out)
    ap.add_argument("--max-in", type=int, default=e.max_in)
    ap.add_argument("--growth-steps", type=int, default=e.growth_steps)
    ap.add_argument("--value-scale", type=float, default=e.value_scale, help="scale of the weights/biases agents set")
    ap.add_argument("--init-out", type=int, default=e.init_out, help="random outgoing axons per agent at the start")
    ap.add_argument("--init-w", type=float, default=e.init_w)
    ap.add_argument("--w-max", type=float, default=e.w_max)
    ap.add_argument("--wire-cost", type=float, default=e.wire_cost)
    ap.add_argument("--motor-own-dop", action="store_true", help="money=dop: motors keep their own dopamine x noise share")
    ap.add_argument("--motor-noise-out", action="store_true", help="cheetah: motor noise on the torque (clipped), not the drive")
    ap.add_argument("--local-stride", type=int, default=5, help="money=local: sample synapse statistics every N steps")
    ap.add_argument("--local-trace-decay", type=float, default=0.0, help="money=local: decay of local traces (0 = --trace-decay)")
    ap.add_argument("--local-post", choices=["activity", "noise"], default="activity",
                    help="money=local: post signal = own activity deviation or own injected noise")
    ap.add_argument("--edit-head", choices=["mlp", "linear", "latent"], default="mlp",
                    help="linear: per-candidate outputs = cand @ P(trunk); latent: OP_EDIT samples a 5-dim z, axon k moves by clip(f_k . z)")
    ap.add_argument("--ppo-sample", type=int, default=0, help=">0: PPO on at most this many sampled awake decisions")
    ap.add_argument("--ppo-epochs", type=int, default=p.epochs)
    ap.add_argument("--minibatches", type=int, default=p.minibatches)
    ap.add_argument("--wake-dop", type=float, default=e.wake_dop)
    ap.add_argument("--timing", action="store_true", help="log a per-iteration cost breakdown (wall time and op counts)")
    ap.add_argument("--local-trace-reset", action="store_true")
    ap.add_argument("--edit-cost", type=float, default=0.0)
    ap.add_argument("--value-port", action="store_true", help="cheetah: game B, a value-port output HN in the critic")
    ap.add_argument("--value-port-mix", type=float, default=1.0, help="V = mix * V_lin + V_port")
    ap.add_argument("--value-port-scale", type=float, default=1.0, help="V_port = scale * port output")
    ap.add_argument("--value-beta", type=float, default=1.0, help="evidence = z_r + beta * z_v")
    ap.add_argument("--value-ema", type=float, default=0.01, help="EMA rate of delta^2 (value port)")
    ap.add_argument("--corr-samples", type=int, default=32, help="steps sampled per segment for candidate activity correlations")
    ap.add_argument("--eff-noise", action="store_true", help="cheetah: pay dopamine x actual output wobble")
    ap.add_argument("--bias-cost", type=float, default=0.0, help="neurons pay this x |bias| per step")
    ap.add_argument("--act-cost", type=float, default=0.0, help="cheetah: neurons pay this x mean squared activity")
    ap.add_argument("--credit", default=e.credit, help="market | taylor | exact (reference only)")
    ap.add_argument("--market-pass", type=float, default=e.market_pass)
    ap.add_argument("--fee-mode", default=e.fee_mode, help="price | transfer | sink")
    ap.add_argument("--price-max", type=float, default=e.price_max, help="cap on a receiver's posted price per axon")
    ap.add_argument("--axon-fee", type=float, default=p.axon_fee, help="final per-axon fee")
    ap.add_argument("--fee-start", type=int, default=p.fee_start)
    ap.add_argument("--fee-full", type=int, default=p.fee_full)
    ap.add_argument("--actors-per-step", type=int, default=e.actors_per_step,
                    help=">0: only this many agents per env edit per growth step; each is paid the change of G")
    ap.add_argument("--alpha", type=float, default=e.alpha)
    ap.add_argument("--learn-steps", type=int, default=e.learn_steps, help="lifetime learning steps per episode (0: off)")
    ap.add_argument("--learn-lr", type=float, default=e.learn_lr)
    ap.add_argument("--learn-trials", type=int, default=e.learn_trials)
    ap.add_argument("--learn-bias", default=e.learn_bias, help="all | motors | none")
    ap.add_argument("--persist-episodes", type=int, default=0, help="episodes a net lives (keeps wiring and learned weights)")
    ap.add_argument("--path-features", action="store_true", help="observe hops from sensors / to motors")
    ap.add_argument("--learn-l1", type=float, default=e.learn_l1)
    ap.add_argument("--feature-every", type=int, default=e.feature_every, help="refresh observation features every k steps")
    ap.add_argument("--ticks", type=int, default=e.ticks, help="network updates per world step")
    ap.add_argument("--world", default=e.world, help="patch | multi (phase 3) | cheetah (phase 4)")
    ap.add_argument("--motor-noise", type=float, default=e.motor_noise, help="cheetah: motor noise (exploration)")
    ap.add_argument("--w-delta", type=float, default=e.w_delta, help=">0: weight / bias edits are increments of w_delta * value")
    ap.add_argument("--enc-hidden", type=int, default=cfg.model.enc_hidden, help="policy trunk width")
    ap.add_argument("--cand-hidden", type=int, default=cfg.model.cand_hidden, help="policy candidate encoder width")
    ap.add_argument("--wake-bg", type=float, default=e.wake_bg, help=">0: event-driven decisions (random wake rate)")
    ap.add_argument("--wake-z", type=float, default=e.wake_z)
    ap.add_argument("--growth-factor", type=float, default=e.growth_factor, help="cheetah: steady income per motor per step")
    ap.add_argument("--task", choices=["cheetah", "csc"], default=e.task, help="cheetah world: run forward, or Cued-Switching Cheetah")
    ap.add_argument("--csc-variant", choices=["A", "B"], default=e.csc_variant, help="csc: A cue always on, B cue after switches only")
    ap.add_argument("--csc-mean", type=int, default=e.csc_mean, help="csc: mean control steps between task switches")
    ap.add_argument("--csc-min", type=int, default=e.csc_min, help="csc: min control steps between task switches")
    ap.add_argument("--csc-cue-steps", type=int, default=e.csc_cue_steps, help="csc B: cue on this many steps after a switch")
    ap.add_argument("--continuous", action="store_true", help="cheetah: continuous lives (persist-episodes = chunks per life)")
    ap.add_argument("--upkeep", type=float, default=0.0, help="cheetah: life (savings, death, division) with this upkeep")
    ap.add_argument("--alive-frac", type=float, default=0.5)
    ap.add_argument("--bank-init", type=float, default=0.01)
    ap.add_argument("--div-bank", type=float, default=0.02)
    ap.add_argument("--plast-rate", type=float, default=0.0, help="cheetah: OP_PLAST, agents set their own plasticity")
    ap.add_argument("--hidden-noise", type=float, default=0.0, help="cheetah: hidden neurons' own noise (earn dopamine x noise)")
    ap.add_argument("--n-markers", type=int, default=0, help="random per-agent marker dims seen by the policy (0 = none)")
    ap.add_argument("--dop-baseline", choices=["ema", "lms", "td"], default="ema")
    ap.add_argument("--td-gamma", type=float, default=0.95)
    ap.add_argument("--pay-gamma", type=float, default=0.8, help="decay of each neuron's noise trace")
    ap.add_argument("--trace-decay", type=float, default=0.9, help="decay of each axon's contribution trace")
    ap.add_argument("--plast-mode", choices=["div", "sign", "elig"], default="div")
    ap.add_argument("--money", choices=["local"], default="local", help="pass-on market modes removed (backprop-like)")
    ap.add_argument("--eta-init", type=float, default=0.0)
    ap.add_argument("--plast-fixed", action="store_true")
    ap.add_argument("--struct-only", action="store_true", help="cheetah: agents decide wiring only; plasticity sets weights")
    ap.add_argument("--edit-all", action="store_true", help="OP_EDIT: one decision nudges every own axon by its own sampled value")
    ap.add_argument("--earn-rate", type=float, default=e.earn_rate, help="cheetah: per-synapse earnings average rate")
    ap.add_argument("--seg-steps", type=int, default=e.seg_steps, help="cheetah: control steps between growth steps")
    ap.add_argument("--no-turn", action="store_true", help="fixed heading: the body does not turn")
    ap.add_argument("--n-patches", type=int, default=e.n_patches)
    ap.add_argument("--n-odors", type=int, default=e.n_odors)
    ap.add_argument("--cue-dims", type=int, default=e.cue_dims)
    ap.add_argument("--odor-ring", type=int, default=e.odor_ring)
    ap.add_argument("--teacher-hidden", type=int, default=e.teacher_hidden)
    ap.add_argument("--patch-sigma", type=float, default=e.patch_sigma)
    ap.add_argument("--patch-speed", type=float, default=e.patch_speed)
    ap.add_argument("--avoid", action="store_true", help="approach-or-avoid world (one patch, a food/poison cue)")
    ap.add_argument("--learn-norm", default=e.learn_norm, help="weight | network | mixed")
    ap.add_argument("--learn-full-gradient", action="store_true", help="gradient through the closed loop (no body cut)")
    ap.add_argument("--fixed-alpha", action="store_true", help="use --alpha for every env (no learned alpha)")
    ap.add_argument("--alpha-lr", type=float, default=p.alpha_lr)
    ap.add_argument("--no-cut", action="store_true", help="receivers may not cut incoming axons")
    ap.add_argument("--no-prune", action="store_true", help="agents may not prune their own axons (weights reach 0 only by edits)")
    ap.add_argument("--eval-every", type=int, default=e.eval_every)
    ap.add_argument("--no-grad-features", action="store_true")
    ap.add_argument("--grad-features", action="store_true", help="observe dG/dw (backprop through the net: not part of the framework)")
    ap.add_argument("--n-envs", type=int, default=p.n_envs)
    ap.add_argument("--store-agents", type=int, default=p.store_agents)
    ap.add_argument("--no-store-body", action="store_true", help="store random agents only")
    ap.add_argument("--separate-norm", action="store_true", help="normalize the G and own advantages separately")
    ap.add_argument("--iterations", type=int, default=p.iterations)
    ap.add_argument("--lr", type=float, default=p.lr)
    ap.add_argument("--entropy-coef", type=float, default=p.entropy_coef)
    ap.add_argument("--seed", type=int, default=cfg.seed)
    ap.add_argument("--cuda", action="store_true", help="use CUDA if available (default: CPU)")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=cfg.log_every)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--init-from", default=None)
    ap.add_argument("--save-every", type=int, default=0, help="write a full resumable state to <out-dir>/ckpt.pt every K iterations")
    ap.add_argument("--resume", action="store_true", help="continue from <out-dir>/ckpt.pt if it exists (appends to log.csv)")
    ap.add_argument("--game", choices=["none", "twins", "castes", "colonies", "junctions", "clonal", "trophic", "e1", "ledger"], default=e.game,
                    help="cheetah: twins (TWIN, APOPTOSE); castes (SET_ROLE explorer/consolidator); colonies (DIVIDE, POLICE, pooled pay); "
                         "junctions (JUNCTION, POLICE: gap-junction ensembles); clonal (DIVIDE, DIE, CONTEST; frozen weights)")
    ap.add_argument("--slot-pay", type=float, default=e.slot_pay, help="clonal: income per own out axon per step x tanh(L)")
    ap.add_argument("--axon-cost", type=float, default=e.axon_cost, help="clonal: cost per own out axon per step")
    ap.add_argument("--clonal-death", choices=["choose", "neglect"], default=e.clonal_death,
                    help="clonal: choose (op DIE) or neglect (no DIE op; death only by bankruptcy)")
    ap.add_argument("--die-gift", action="store_true", help="clonal: DIE splits own bank equally among live direct neighbours")
    ap.add_argument("--trophic", type=float, default=e.trophic,
                    help="clonal: >0 each live agent hands out T(1+dop) per step to its input axons by relu(w zn); replaces slot pay")
    ap.add_argument("--growth-cone", type=int, default=e.growth_cone, help="clonal: probation axons allowed above max_out")
    ap.add_argument("--clonal-lazy", action="store_true", help="clonal: no per-candidate CONTEST / DIVIDE masks; checked at the op")
    ap.add_argument("--clonal-every", type=int, default=e.clonal_every, help="clonal: income recomputed every k segments")
    ap.add_argument("--trophic-T", type=float, default=e.tr_T, help="trophic: budget T per live non-sensor HN per step")
    ap.add_argument("--trophic-theta", type=float, default=e.tr_theta, help="trophic: claim threshold on sign(w) zhat")
    ap.add_argument("--trophic-release", type=float, default=e.tr_release, help="trophic: stock fraction paid out per claimed segment")
    ap.add_argument("--trophic-bank0", type=float, default=e.tr_bank0, help="trophic: initial bank (units of T)")
    ap.add_argument("--trophic-plus-edit", action="store_true", help="trophic: income + T x the edit x z pay")
    for k in ("K", "W", "D", "M", "S", "C", "init_active", "R"):
        ap.add_argument(f"--e1-{k.replace('_', '-')}", type=int, default=getattr(e, f"e1_{k}"), help=f"e1: {k}")
    for k in ("f", "cw", "s0", "bank0", "T"):
        ap.add_argument(f"--e1-{k}", type=float, default=getattr(e, f"e1_{k}"), help=f"e1: {k}")
    ap.add_argument("--e1-v1-design", action="store_true", help="e1: round-1 design with only B1+B2 fixes (path check)")
    ap.add_argument("--snr-holders", type=int, default=0, help="ENDPLATE pre-check CONTROL: P hidden HNs drive a motor directly (diagnostic only)")
    ap.add_argument("--snr-holder-g", type=float, default=1.0)
    ap.add_argument("--snr-lic-amp", type=float, default=0.0, help="LICENCE pre-check CONTROL (diagnostic only)")
    ap.add_argument("--snr-groups", type=int, default=0, help="SNRDIAG-G CONTROL: hidden noise shared within G groups (diagnostic only)")
    ap.add_argument("--snr-diag", type=int, default=0, help="SNRDIAG CONTROL: frozen net, R segments of all-NOOP, credit SNR (snr_diag.py)")
    ap.add_argument("--e1-random-policy", action="store_true", help="e1 CONTROL: uniform valid ops, no PPO (cost dry run)")
    for k in ("a", "c", "fee", "upkeep", "bank0", "div_bank", "amp", "gain_amp", "gain_max", "cap"):
        ap.add_argument(f"--led-{k.replace('_', '-')}", type=float, default=getattr(e, f"led_{k}"), help=f"ledger: led_{k} (fixed)")
    ap.add_argument("--led-tmax", type=int, default=e.led_tmax, help="ledger: trial timeout (segments)")
    ap.add_argument("--trophic-wake", choices=["full", "lean"], default=e.tr_wake, help="trophic: wake events (lean: no churn wakes)")
    ap.add_argument("--junction-g", type=float, default=e.junction_g, help="junctions: activity mixing per step")
    ap.add_argument("--junction-cost", type=float, default=e.junction_cost, help="junctions: holder pays this per channel per step")
    ap.add_argument("--junction-max", type=int, default=e.junction_max, help="junctions: max partners per agent")
    ap.add_argument("--neuron", choices=["tanh", "osc", "spike"], default=e.neuron,
                    help="osc: a fraction --osc-frac of hidden places are oscillators; spike: stochastic spiking HNs (spike.py)")
    ap.add_argument("--spike-sensor-gain", type=float, default=e.spike_sensor_gain, help="spike: sensor p = sigmoid(gain obs)")
    ap.add_argument("--spike-motor-tau", type=float, default=e.spike_motor_tau, help="spike: motor current filter (steps)")
    ap.add_argument("--spike-wake", type=int, default=e.spike_wake, help="spike, >0: decide after this many own spikes")
    ap.add_argument("--spike-wake-max", type=int, default=e.spike_wake_max, help="spike-wake: max segments between decisions")
    ap.add_argument("--osc-frac", type=float, default=e.osc_frac)
    ap.add_argument("--osc-raw-trace", action="store_true", help="osc: axon post signal = raw phase noise")
    ap.add_argument("--osc-frozen", action="store_true", help="CONTROL: frozen random oscillators (no TUNE / EDIT / SET_W / SET_B)")
    ap.add_argument("--osc-a", type=float, default=e.osc_a)
    ap.add_argument("--osc-r-noise", type=float, default=e.osc_r_noise)
    ap.add_argument("--slow-obs", action="store_true", help="observe own output - slow mean and tonic dopamine")
    ap.add_argument("--slow-rate", type=float, default=e.slow_rate)
    ap.add_argument("--consolidate-choose", action="store_true", help="consolidate: agent picks the tag length from {2, 8, 32}")
    ap.add_argument("--caste-a-max", type=float, default=e.caste_a_max, help="castes: max explorer noise amplitude")
    ap.add_argument("--explorer-cost", type=float, default=e.explorer_cost, help="castes: explorers pay this x a^2 per step")
    ap.add_argument("--police-cost", type=float, default=e.police_cost, help="colonies: cost of one POLICE cut")
    ap.add_argument("--divide-cost", type=float, default=e.divide_cost, help="colonies: cost of one DIVIDE")
    ap.add_argument("--twin-period", type=int, default=e.twin_period, help="twins: control steps per turn")
    ap.add_argument("--twin-window", type=int, default=e.twin_window, help="twins: control steps to the pair's verdict")
    ap.add_argument("--max-agents", type=int, default=0, help=">0: preallocated agent slots; --n-agents of them start alive")
    ap.add_argument("--consolidate", type=int, default=e.consolidate,
                    help="cheetah: >0 synaptic tagging and capture (edits are provisional for this many segments; op CAPTURE)")
    ap.add_argument("--policy-anchor", type=float, default=p.policy_anchor, help=">0: beta * KL(pi_slow || pi), pi_slow = EMA of the policy")
    ap.add_argument("--anchor-tau", type=float, default=p.anchor_tau, help="EMA rate of pi_slow per PPO update")
    ap.add_argument("--target-kl", type=float, default=p.target_kl, help=">0: stop PPO epochs once approx KL(old, new) > this")
    a = ap.parse_args()
    e.consolidate = a.consolidate
    e.junction_g, e.junction_cost, e.junction_max = a.junction_g, a.junction_cost, a.junction_max
    e.neuron, e.osc_frac, e.osc_raw_trace, e.osc_frozen = a.neuron, a.osc_frac, a.osc_raw_trace, a.osc_frozen
    e.osc_a, e.osc_r_noise = a.osc_a, a.osc_r_noise
    e.spike_sensor_gain, e.spike_motor_tau = a.spike_sensor_gain, a.spike_motor_tau
    e.spike_wake, e.spike_wake_max = a.spike_wake, a.spike_wake_max
    e.slow_obs, e.slow_rate, e.consolidate_choose = a.slow_obs, a.slow_rate, a.consolidate_choose
    p.policy_anchor, p.anchor_tau, p.target_kl = a.policy_anchor, a.anchor_tau, a.target_kl
    e.n_agents, e.n_sensors, e.sensor_radius = a.n_agents, a.n_sensors, a.sensor_radius
    e.game, e.twin_period, e.twin_window = a.game, a.twin_period, a.twin_window
    e.slot_pay, e.axon_cost = a.slot_pay, a.axon_cost
    e.clonal_death, e.die_gift, e.trophic, e.growth_cone = a.clonal_death, a.die_gift, a.trophic, a.growth_cone
    e.clonal_lazy, e.clonal_every = a.clonal_lazy, a.clonal_every
    if a.game == "clonal":                                                 # latent factors + target full, own e
        cfg.model.latent_r = 7
    e.tr_T, e.tr_theta, e.tr_release, e.tr_bank0, e.tr_plus_edit = (a.trophic_T, a.trophic_theta, a.trophic_release,
                                                                    a.trophic_bank0, a.trophic_plus_edit)
    e.tr_wake = a.trophic_wake
    for k in ("a", "c", "fee", "upkeep", "bank0", "div_bank", "amp", "gain_amp", "gain_max", "cap", "tmax"):
        setattr(e, f"led_{k}", getattr(a, f"led_{k}"))
    for k in ("K", "W", "D", "M", "S", "C", "init_active", "R", "f", "cw", "s0", "bank0", "T"):
        setattr(e, f"e1_{k}", getattr(a, f"e1_{k}"))
    e.e1_v2 = not a.e1_v1_design
    e.caste_a_max, e.explorer_cost, e.police_cost, e.divide_cost = a.caste_a_max, a.explorer_cost, a.police_cost, a.divide_cost
    if a.max_agents > 0:                                                   # slots preallocated; the rest are places for births
        assert a.max_agents >= a.n_agents, "--max-agents must be >= --n-agents"
        e.n_agents, e.init_alive = a.max_agents, a.n_agents
    e.sensor_contrast, e.contrast_gain, e.food_sigma = a.sensor_contrast, a.contrast_gain, a.food_sigma
    e.init_out, e.init_w, e.value_scale = a.init_out, a.init_w, a.value_scale
    e.no_direct = a.no_direct
    e.placement = a.placement
    e.k_near, e.k_far, e.max_out, e.max_in = a.k_near, a.k_far, a.max_out, a.max_in
    e.growth_steps, e.w_max, e.wire_cost = a.growth_steps, a.w_max, a.wire_cost
    e.credit, e.market_pass, e.fee_mode, e.price_max = a.credit, a.market_pass, a.fee_mode, a.price_max
    e.actors_per_step = a.actors_per_step
    e.persist_episodes = a.persist_episodes
    e.learn_steps, e.learn_lr, e.learn_trials, e.allow_cut = a.learn_steps, a.learn_lr, a.learn_trials, not a.no_cut
    e.allow_prune = not a.no_prune
    e.act_cost = a.act_cost
    e.bias_cost = a.bias_cost
    e.eff_noise = a.eff_noise
    e.local_stride = a.local_stride
    e.corr_samples = a.corr_samples
    e.local_trace_reset, e.edit_cost = a.local_trace_reset, a.edit_cost
    e.value_port, e.value_port_mix, e.value_port_scale = a.value_port, a.value_port_mix, a.value_port_scale
    e.value_beta, e.value_ema = a.value_beta, a.value_ema
    e.local_post = a.local_post
    cfg.model.edit_head = a.edit_head
    p.ppo_sample = a.ppo_sample
    p.epochs, p.minibatches = a.ppo_epochs, a.minibatches
    p.learn_alpha, p.alpha_lr = not a.fixed_alpha, a.alpha_lr                 # (--fixed-alpha was parsed but not applied before)
    e.lazy_cand = a.ppo_sample > 0                                         # candidate features for the deciders only
    e.wake_dop = a.wake_dop
    e.timing = a.timing
    e.local_trace_decay = a.local_trace_decay
    e.motor_noise_out = a.motor_noise_out
    e.motor_own_dop = a.motor_own_dop
    e.learn_cut_body = not a.learn_full_gradient
    e.learn_bias = a.learn_bias
    e.learn_norm = a.learn_norm
    e.avoid = a.avoid
    e.world, e.turn = a.world, not a.no_turn
    e.n_patches, e.n_odors, e.cue_dims, e.odor_ring = a.n_patches, a.n_odors, a.cue_dims, a.odor_ring
    e.teacher_hidden, e.patch_sigma, e.patch_speed = a.teacher_hidden, a.patch_sigma, a.patch_speed
    if e.world == "multi":                                                 # the sensor count follows the world
        e.n_sensors = e.odor_ring * e.n_odors + e.n_odors + e.cue_dims
    cfg.model.enc_hidden, cfg.model.cand_hidden = a.enc_hidden, a.cand_hidden
    e.continuous = a.continuous
    e.plast_rate = a.plast_rate
    e.money = a.money
    e.eta_init, e.plast_fixed, e.struct_only = a.eta_init, a.plast_fixed, a.struct_only
    e.edit_all = a.edit_all
    e.hidden_noise, e.dop_baseline, e.td_gamma = a.hidden_noise, a.dop_baseline, a.td_gamma
    e.n_markers = a.n_markers
    e.pay_gamma, e.trace_decay, e.plast_mode = a.pay_gamma, a.trace_decay, a.plast_mode
    e.upkeep, e.alive_frac, e.bank_init, e.div_bank = a.upkeep, a.alive_frac, a.bank_init, a.div_bank
    e.wake_bg, e.wake_z, e.earn_rate, e.growth_factor = a.wake_bg, a.wake_z, a.earn_rate, a.growth_factor
    e.seg_steps, e.motor_noise, e.w_delta = a.seg_steps, a.motor_noise, a.w_delta
    e.ticks = a.ticks
    e.feature_every = a.feature_every
    e.learn_l1 = a.learn_l1
    e.path_features = a.path_features
    e.alpha, e.eval_every, e.grad_features = a.alpha, a.eval_every, a.grad_features and not a.no_grad_features
    if e.world == "cheetah":                                               # 17 sensors, 6 motors; agents learn online
        e.n_sensors, e.grad_features, e.learn_steps, e.eval_every = 17 + 4 * (a.task == "csc"), False, 0, 1
        e.task, e.csc_variant, e.csc_mean, e.csc_min, e.csc_cue_steps = a.task, a.csc_variant, a.csc_mean, a.csc_min, a.csc_cue_steps
    p.axon_fee, p.fee_start, p.fee_full = a.axon_fee, a.fee_start, a.fee_full
    p.n_envs, p.store_agents, p.iterations, p.lr, p.entropy_coef = a.n_envs, a.store_agents, a.iterations, a.lr, a.entropy_coef
    p.store_body = not a.no_store_body
    p.joint_norm = not a.separate_norm
    cfg.seed, cfg.use_cuda, cfg.log_every, cfg.init_from = a.seed, a.cuda, a.log_every, a.init_from
    cfg.out_dir = a.out_dir or f"runs/scale_n{a.n_agents}_s{a.seed}"
    if a.threads:
        torch.set_num_threads(a.threads)
    cfg._save_every, cfg._resume = a.save_every, a.resume                 # run control, not part of the config
    cfg._e1_random = a.e1_random_policy
    cfg._snr_diag = a.snr_diag
    cfg.env.snr_groups = a.snr_groups
    cfg.env.snr_holders, cfg.env.snr_holder_g = a.snr_holders, a.snr_holder_g
    cfg.env.snr_lic_amp = a.snr_lic_amp
    return cfg


def pad_inputs(old: dict, new: dict, own_dim: int, cand_dim: int) -> dict:
    """Load a checkpoint whose observations had fewer features (appended at the end of own and cand):
    the new input columns start at zero, so the loaded policy acts as before."""
    out = dict(old)
    o = old["trunk.0.weight"].shape[1]
    c = old["cand_in.weight"].shape[1]
    if (o, c) == (own_dim, cand_dim):
        return out
    w = torch.zeros_like(new["trunk.0.weight"]); w[:, :o] = old["trunk.0.weight"]; out["trunk.0.weight"] = w
    w = torch.zeros_like(new["cand_in.weight"]); w[:, :c] = old["cand_in.weight"]; out["cand_in.weight"] = w
    oc, w = old["ctx.0.weight"], torch.zeros_like(new["ctx.0.weight"])  # [mean(own), amax(own), glob]
    w[:, :o], w[:, own_dim:own_dim + o], w[:, 2 * own_dim:] = oc[:, :o], oc[:, o:2 * o], oc[:, 2 * o:]
    out["ctx.0.weight"] = w
    return out


def main():
    cfg = parse()
    if cfg._snr_diag > 0:                                                  # CONTROL diagnostic (no learning)
        from evo_devo_net.scale.snr_diag import run_snr
        run_snr(cfg, cfg._snr_diag)
        return
    if cfg.env.game == "e1":                                               # economy E1: its own env, policy and loop (econ.py)
        from evo_devo_net.scale.econ import run_e1
        run_e1(cfg, random_policy=cfg._e1_random, save_every=cfg._save_every, resume=cfg._resume)
        return
    save_every, n_iter = cfg._save_every, cfg.ppo.iterations
    ck_path = os.path.join(cfg.out_dir, "ckpt.pt")
    if cfg._resume and os.path.exists(ck_path):                            # continue the run exactly where it was saved
        from evo_devo_net.scale.ckpt import load_ckpt
        algo, extra = load_ckpt(ck_path)
        print(f"resumed from {ck_path} at it {algo.iteration}", flush=True)
        log_path = os.path.join(cfg.out_dir, "log.csv")
        fh = open(log_path, "r+", newline="")
        fh.seek(extra["csv_pos"])
        fh.truncate()                                                      # rows written after the checkpoint are redone
        writer = csv.DictWriter(fh, fieldnames=extra["fields"]) if extra["fields"] else None
        _run(cfg, algo, fh, writer, extra["recent"], extra["best"], save_every, ck_path, n_iter - algo.iteration)
        return
    torch.manual_seed(cfg.seed)
    device = get_device(cfg.use_cuda)
    os.makedirs(cfg.out_dir, exist_ok=True)
    with open(os.path.join(cfg.out_dir, "config.json"), "w") as f:
        json.dump(cfg.to_dict(), f, indent=2)
    print(f"device={device}  out={cfg.out_dir}")
    algo = ScaleMAPPO(cfg, device)
    if cfg.init_from:
        ck = torch.load(cfg.init_from, map_location=device)
        algo.model.load_state_dict(pad_inputs(ck["model"], algo.model.state_dict(), algo.env.own_dim, algo.env.cand_dim))
        if "alpha" in ck:
            algo.alpha.load_state_dict(ck["alpha"])
        print("loaded", cfg.init_from)
    log_path = os.path.join(cfg.out_dir, "log.csv")
    _run(cfg, algo, open(log_path, "w", newline=""), None, [], -1e9, save_every, ck_path, n_iter)


def _run(cfg, algo, fh, writer, recent, best, save_every, ck_path, n_iter):
    def save(name, it):
        torch.save({"model": algo.model.state_dict(), "alpha": algo.alpha.state_dict(),
                    "config": cfg.to_dict(), "iter": it},
                   os.path.join(cfg.out_dir, name))

    ext_on = cfg.env.game == "junctions" or cfg.env.neuron in ("osc", "spike") or cfg.env.slow_obs or cfg.env.consolidate_choose

    def cb(rec):
        nonlocal writer, best
        row = {k: v for k, v in rec.items() if k != "ops"}
        row["ops"] = "/".join(f"{x:.2f}" for x in rec["ops"])
        if writer is None:
            writer = csv.DictWriter(fh, fieldnames=list(row))
            writer.writeheader()
        writer.writerow(row)
        fh.flush()
        it = rec["iter"]
        recent.append(rec["G"])
        del recent[:-20]
        if it % cfg.log_every == 0 or it == 1:
            print(f"it {it:4d}  G {rec['G']:+.3f}  ret {rec['ret']:+7.1f}  u {rec['u_rms']:.2f}  found {rec['found']:.3f}  axons {rec['axons']:5.2f}  "
                  f"active {rec['active']:.2f}  alpha {rec['alpha']:.2f}±{rec['alpha_sigma']:.2f}  cuts {rec['cuts']:.1f}  awake {rec['awake']:.2f}  alive {rec['alive']:.2f} eta {rec['eta']:+.2f} b/d {rec['births']}/{rec['deaths']}  credit m/s/h {rec['credit_motor']:+.3f}/{rec['credit_sensor']:+.3f}/"
                  f"{rec['credit_hidden']:+.3f}  fee {rec['fee']:.1e}  ent {rec['entropy']:.2f}  ops {row['ops']}  "
                  f"bm {rec.get('b_motor', 0):.2f} bh {rec.get('b_hidden', 0):.2f} wm {rec.get('w_to_motor', 0):.2f} w {rec.get('w_mean', 0):.3f} zc {rec.get('zcorr', 0):+.3f}  "
                  f"t {rec['t_rollout']:.1f}+{rec['t_update']:.1f}s", flush=True)
            if "t_fwd" in rec:
                print(f"  cost/fwd  wall: hebb {rec['tr_hebb']:.3f} policy {rec['tr_policy']:.3f} ppo {rec['tr_ppo']:.3f} body {rec['tr_body']:.3f} apply {rec['tr_apply']:.3f} other {rec.get('tr_other', 0):.3f} = learn {rec.get('tr_learn', 0):.3f} (fwd {rec['t_fwd']:.2f}s)"
                      f"  ops: hebb {rec['or_hebb']:.4f} (traces {rec['or_hebb_only']:.4f} credit {rec['or_credit']:.4f} corr {rec['or_corr']:.4f})"
                      f" policy {rec['or_policy']:.3f} (edit {rec['or_edit']:.4f} target {rec['or_target']:.4f}) ppo {rec['or_ppo']:.3f} (fwd {rec['fl_fwd']:.2e} flop)  dec {rec['n_dec']} train {rec['n_train']}x{cfg.ppo.epochs}ep/{cfg.ppo.minibatches}mb"
                      f"  flop/dec {rec['fl_policy_dec']:.0f} (net {rec['pf_dec']:.0f})"
                      + (f"  twins ops {rec['or_twins']:.4f} wall {rec['tr_twins']:.3f}" if cfg.env.game == "twins" else "")
                      + (f"  cons ops {rec['or_cons']:.4f} wall {rec['tr_cons']:.3f}" if cfg.env.consolidate > 0 else "")
                      + (f"  anchor ops {rec['or_anchor']:.4f}" if cfg.ppo.policy_anchor > 0 else "")
                      + (f"  game ops {rec['or_games']:.4f} wall {rec['tr_games']:.3f}" if cfg.env.game in ("castes", "colonies") else "")
                      + (f"  ext ops {rec['or_ext']:.4f} wall {rec['tr_ext']:.3f}" if ext_on else "")
                      + (f"  clonal ops {rec['or_clonal']:.4f} wall {rec['tr_clonal']:.3f}" if cfg.env.game == "clonal" else "")
                      + (f"  trophic ops {rec['or_clonal']:.4f} wall {rec['tr_clonal']:.3f}" if cfg.env.game == "trophic" else "")
                      + (f"  ledger ops {rec['or_ledger']:.4f} wall {rec['tr_ledger']:.3f} kill/clone ops {rec['or_kill_clone']:.4f} dop ops {rec['or_dop']:.4f}"
                         f"  ALL non-fwd ops/fwd {rec['or_learn_all']:.4f}" if cfg.env.game == "ledger" else ""), flush=True)
            if cfg.env.value_port:
                print(f"  value port: ev_v {rec['ev_v']:+.3f}  ev_lin {rec['ev_lin']:+.3f}  ev_port {rec['ev_port']:+.3f}  vp_std {rec['vp_std']:.3f}", flush=True)
            if cfg.env.task == "csc":
                print(f"  csc {cfg.env.csc_variant}: ret fwd {rec['ret_fwd']:+7.1f}  bwd {rec['ret_bwd']:+7.1f}  f15 {rec['ret_f15']:+7.1f}"
                      f"  b15 {rec['ret_b15']:+7.1f}  switches {rec['csc_switches']}", flush=True)
            if cfg.env.game == "twins":
                print(f"  twins: pairs {rec['pairs']:.1f}  twin births {rec['tw_births']}  apoptoses {rec['apoptoses']}", flush=True)
            if cfg.env.game == "castes":
                print(f"  castes: explorer frac {rec.get('ex_frac', 0):.3f}  mean amp {rec.get('ex_amp', 0):.3f}", flush=True)
            if cfg.env.game == "colonies":
                print(f"  colonies: n {rec.get('colonies', 0):.1f}  mean size {rec.get('col_size', 0):.2f}  max size {rec.get('col_max', 0):.1f}"
                      f"  police {rec.get('police', 0)}  divides {rec.get('divides', 0)}", flush=True)
            if cfg.env.game == "clonal":
                print(f"  clonal: live/env {rec.get('c_live', 0):.1f}  L {rec.get('c_L', 0):+.5f}  contests {rec.get('contests', 0)}"
                      f"  won {rec.get('c_won', 0)}  lost {rec.get('c_lost', 0)}  divides {rec.get('c_div', 0)}  dies {rec.get('c_die', 0)}", flush=True)
            if cfg.env.game == "trophic":
                print(f"  trophic: live/env {rec.get('t_live', 0):.1f}  divides {rec.get('t_div', 0)}  deaths {rec.get('t_death', 0)}"
                      f"  bank/T {rec.get('t_bank', 0):.1f}  inc/T {rec.get('t_inc', 0):.3f}  stock {rec.get('t_stock', 0):.3f}"
                      f"  claimed {rec.get('t_claim', 0):.3f}  out/HN {rec.get('t_out', 0):.1f}"
                      f"  wakes inc/axon/bank/born/dop/bg {rec.get('t_wake', '')}", flush=True)
            if cfg.env.game == "ledger":
                print(f"  ledger: live/env {rec.get('l_live', 0):.1f}  on {rec.get('l_on', 0):.3f}  bank/T {rec.get('l_bank', 0):.1f}"
                      f"  W_led {rec.get('l_W', 0):+.3f} sd {rec.get('l_Wsd', 0):.3f}  n {rec.get('l_n', 0):.2f}  gain {rec.get('l_gain', 0):.3f}"
                      f"  D sd {rec.get('l_Dsd', 0):.2f}  ops trial/trial_g/keep+/keep-/revert/extend/timeout/divide/death {rec.get('l_ops', '')}"
                      f"  cap drops {rec.get('l_cap', 0)}  wakes {rec.get('l_wake', 0)}", flush=True)
            if cfg.env.game == "junctions":
                print(f"  junctions: mean degree {rec.get('j_deg', 0):.3f}  coupled frac {rec.get('j_frac', 0):.3f}  junctions/env {rec.get('j_n', 0):.1f}"
                      f"  opens {rec.get('j_open', 0)}  closes {rec.get('j_close', 0)}  police {rec.get('police', 0)}", flush=True)
            if cfg.env.neuron == "osc":
                print(f"  {'CONTROL frozen ' if cfg.env.osc_frozen else ''}osc: n/env {rec.get('osc_n', 0):.1f}  nu {rec.get('osc_nu', 0):.3f}"
                      f"  R {rec.get('osc_R', 0):.3f}  kappa {rec.get('osc_kappa', 0):.3f}  tunes {rec.get('tunes', 0)}", flush=True)
            if cfg.env.neuron == "spike":
                print(f"  spike: rho {rec.get('spk_rho', 0):.4f}  theta {rec.get('spk_theta', 0):.3f}  tau {rec.get('spk_tau', 0):.2f}"
                      f"  T {rec.get('spk_T', 0):.3f}  b {rec.get('spk_b', 0):.2f}  r {rec.get('spk_r', 0):.2f}  tunes {rec.get('spk_tunes', 0)}"
                      + (f"  ops fwd/rate_fwd {rec['or_fwd_rate']:.4f}  learn/rate_fwd {rec['or_learn_rate']:.4f}"
                         f"  learn/spk_fwd {rec['or_learn_spk']:.4f}  (rate fwd {rec['fl_fwd_rate']:.2e} flop)" if "or_fwd_rate" in rec else ""),
                      flush=True)
            if cfg.env.slow_obs:
                print(f"  slow: tonic dopamine {rec.get('tonic', 0):+.4f}", flush=True)
            if cfg.env.consolidate_choose:
                print(f"  tag lengths 2/8/32: {rec.get('tag_lens', '')}", flush=True)
            if cfg.env.consolidate > 0:
                print(f"  cons: tagged {rec.get('tagged', 0):.3f}  tags {rec.get('tags', 0)}  captures {rec.get('captures', 0)}  reverts {rec.get('reverts', 0)}", flush=True)
            if cfg.ppo.policy_anchor > 0 or cfg.ppo.target_kl > 0:
                print(f"  kl: approx(old,new) {rec['approx_kl']:.4f}  anchor(slow||pi) {rec.get('anchor_kl', 0):.4f}  epochs {rec['epochs_run']}", flush=True)
        if it % 50 == 0:
            save("model.pt", it)
            if len(recent) == 20 and sum(recent) / 20 > best:
                best = sum(recent) / 20
                save("model_best.pt", it)
        if save_every > 0 and it % save_every == 0:                        # full resumable state (atomic)
            from evo_devo_net.scale.ckpt import save_ckpt
            save_ckpt(ck_path, algo, {"csv_pos": fh.tell(), "fields": list(writer.fieldnames) if writer else None,
                                      "recent": list(recent), "best": best})

    if n_iter > 0:
        algo.train(iterations=n_iter, callback=cb)
    save("model.pt", algo.iteration)
    fh.close()


if __name__ == "__main__":
    main()
