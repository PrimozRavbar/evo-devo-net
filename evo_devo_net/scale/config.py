"""Configuration for phase 2: many hyper-neurons, local candidates, cheap credit."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass
class ScaleEnvConfig:
    n_agents: int = 256
    # body: a ring of level sensors fixed to the body, 9 moves relative to the heading
    n_sensors: int = 8           # sensor k sits at angle 2*pi*k/n_sensors from the heading (k=0 front)
    sensor_radius: float = 0.02  # ring radius; the left-right reading difference grows with it
    ticks: int = 1               # network updates per world step (sensors held): a path of h hops reaches the
                                 # motors within the step if h <= ticks, else a step later (the body has turned)
    world: str = "patch"         # "patch" (one or two patches, as above) or "multi": the phase 3 world (world.py):
                                 # moving patches with mixed odors, worth set by a nonlinear teacher of odor and cue
    motor_noise: float = 0.5     # cheetah: motor activity is tanh(drive + motor_noise * N(0, 1)): exploration
    base_rate: float = 0.1       # cheetah: dopamine = reward - its running average (this rate per control step)
    mean_rate: float = 0.01      # cheetah: rate of each neuron's running mean activity
    trace_decay: float = 0.9     # cheetah: decay per control step of each axon's Hebbian trace
    growth_factor: float = 0.01  # cheetah: steady income per motor per control step (neurotrophin supply)
    earn_rate: float = 0.05      # cheetah: each synapse's running average of its earnings (per segment; observed)
    pay_gamma: float = 0.8       # cheetah: decay per control step of a motor's torque-deviation trace
    continuous: bool = False     # cheetah: the net lives persist_episodes chunks of growth steps without stopping;
                                 # the body restarts every body_steps control steps; MAPPO bootstraps each chunk's end
    body_steps: int = 1000
    task: str = "cheetah"        # cheetah: "cheetah" (run forward) or "csc" (Cued-Switching Cheetah, csc.py; 21 sensors)
    csc_variant: str = "A"       # csc: A cue always on; B cue only csc_cue_steps control steps after a switch
    csc_mean: int = 1000         # csc: mean control steps between switches (geometric, at least csc_min)
    csc_min: int = 300
    csc_cue_steps: int = 20
    upkeep: float = 0.0          # cheetah, >0: life. Hidden agents pay this per control step from savings; broke -> death;
    alive_frac: float = 0.5      # savings > div_bank -> division into a dormant place nearby. Hidden places alive at birth
    bank_init: float = 0.01
    div_bank: float = 0.02
    motor_own_dop: bool = False  # money=dop: motors also keep their share of their own dopamine x noise income
    motor_noise_out: bool = False  # cheetah: motor noise is added to the torque (clipped), not inside the tanh
    local_trace_decay: float = 0.0  # money=local: decay of the local traces (0 = trace_decay)
    local_trace_reset: bool = False  # money=local: zero the local traces at each segment start
    edit_cost: float = 0.0       # money=local: cost per unit |edit| (scaled by w_delta*w_max), charged on own credit
    value_port: bool = False     # cheetah, money=local: a 7th output HN (index S+M, motor noise, drives no body part);
                                 # critic V = value_port_mix * V_lin + value_port_scale * x_port; dopamine = r + g V' - V
    value_port_mix: float = 1.0  # weight of the linear critic V_lin in V (V_lin's own fit is unchanged)
    value_port_scale: float = 1.0  # V_port = value_port_scale * the port's output (tanh, post-noise)
    value_beta: float = 1.0      # agent evidence = z_r + value_beta * z_v (z_v from -(delta^2 - EMA delta^2))
    value_ema: float = 0.01      # rate of the per-env EMA of delta^2
    local_stride: int = 5        # money=local: synapse statistics sampled once every local_stride steps
    local_post: str = "activity" # money=local: post signal = own activity deviation ("activity") or own injected noise ("noise")
    eff_noise: bool = False      # cheetah: dopamine x noise pay uses the output's actual wobble, not the injected noise
    act_cost: float = 0.0        # cheetah: each non-sensor neuron pays act_cost x its mean squared activity (energy)
    allow_prune: bool = True     # False: no PRUNE action (a weight reaches 0 only by edits)
    edit_all: bool = False       # OP_EDIT: one decision nudges every own axon, each by its own sampled value
    plast_rate: float = 0.0      # >0: OP_PLAST: an agent sets its plasticity eta in [-1,1]; each segment its axons move
                                 # w += plast_rate * eta * sign(w) * (the axon's slow earnings average, scaled per env)
    snr_holders: int = 0         # ENDPLATE pre-check CONTROL only: P random hidden HNs drive a random motor directly
    snr_holder_g: float = 1.0    # ... at this gain
    snr_lic_amp: float = 0.0     # LICENCE pre-check CONTROL only: >0 -> the snr_holders get this noise amp, no motor link, other hidden noise 0
    snr_groups: int = 0          # SNRDIAG-G CONTROL only: hidden noise shared within G index-block groups
    hidden_noise: float = 0.0    # cheetah: hidden neurons' own noise; each earns dopamine x its noise trace too
    dop_baseline: str = "ema"    # dopamine = reward - running average ("ema"), - a prediction from the body state ("lms"), or a TD error ("td")
    lms_rate: float = 0.01
    td_gamma: float = 0.95       # "td": dopamine = r + td_gamma V(s') - V(s)
    struct_only: bool = False    # cheetah: agents only make, prune and cut axons and set prices (no weight/bias nudges)
    plast_fixed: bool = False    # plasticity is a fixed local rule (eta = eta_init; OP_PLAST off)
    eta_init: float = 0.0        # each agent's plasticity at birth (it may change it with OP_PLAST)
    plast_mode: str = "div"      # "div": earnings / w (dopamine x pre: node perturbation); "sign": sign(w) x earnings
    plast_wmin: float = 0.05
    plast_norm: str = "now"      # plasticity steps scaled by the signal's size now ("now") or a slow average ("slow")
    plast_norm_rate: float = 0.002
    plast_decay: float = 0.0     # weights shrink by this fraction per segment (plasticity on)
    money: str = "local"         # cheetah: the strictly local game (the pass-on market to suppliers was removed)
    life_currency: str = "all"   # savings from: all income ("all") or only the dopamine channel ("dop")
    seg_steps: int = 20          # cheetah: control steps the body runs between two growth steps
    turn: bool = True            # the body turns toward each move (sensors and moves are body-relative); False:
                                 # a fixed heading, so a late command never arrives rotated
    n_patches: int = 4           # multi world
    n_odors: int = 4
    cue_dims: int = 2
    odor_ring: int = 8           # ring positions per odor channel; n_sensors = odor_ring * n_odors + n_odors + cue_dims
    teacher_hidden: int = 16     # size of the random teacher that sets worth: the knob for how rich the world is
    teacher_seed: int = 0
    worth_gain: float = 2.0
    worth_odd: bool = True       # flipping the cue flips the worth (else the worth is mostly a linear odor readout)
    patch_sigma: float = 0.15
    patch_speed: float = 0.01    # patch drift per step (the body moves step_size)
    odor_eps: float = 1e-3       # divisive normalization floor: far from every patch the contrast fades
    avoid: bool = False          # one patch and a cue: +1 it is food (approach), -1 poison (flee); value = cue *
                                 # concentration. Sensors: ring (S - 1), cue. Turning the odor gradient by the cue
                                 # is multiplicative: no sensor -> motor weights can do it, hidden units can
    poison: bool = False         # two patches A and B with their own odors, one food and one poison; a cue
                                 # sensor (+1: A is food, -1: B is food) must gate which gradient to climb.
                                 # Sensors: ring A (R), ring B (R), cue: n_sensors = 2R + 1. Score: food - poison
    sensor_contrast: bool = False  # lateral inhibition: each sensor reports its level minus the ring's mean,
                                   # times contrast_gain (the shared level otherwise saturates hidden neurons)
    contrast_gain: float = 10.0
    forage_trials: int = 8       # observation trials: fresh at every evaluation (features, activity)
    reward_trials: int = 16      # reward trials: drawn once per episode, used for G and the market
    common_trials: bool = True   # the reward trials are the same in every environment of the batch
    forage_steps: int = 30
    food_sigma: float = 0.25
    step_size: float = 0.05
    beta: float = 5.0            # softness of the move choice
    motor_readout: str = "linear"  # what the motors vote with: tanh = their activity x (in [-1, 1]);
                                 # linear = their drive (pre-activation, clamped to +-vote_clip), so the
                                 # vote softmax cancels a common level and keeps small differences
    vote_clip: float = 5.0
    found_radius: float = 0.1
    # graph
    k_near: int = 24             # candidate partners: the k_near nearest agents (self included) ...
    k_far: int = 8               # ... plus k_far random agents (long-range options), re-drawn each episode
    max_out: int = 16            # outgoing axons per agent
    max_in: int = 16             # incoming axons per agent
    no_direct: bool = False      # sensors cannot list motors as candidates (paths must go through hidden agents)
    placement: str = "strips"    # strips: sensors in the left strip, motors in the right strip;
                                 # random: anywhere; center: sensors and motors in a disk of radius
                                 # body_radius at the centre (hidden agents everywhere)
    strip_width: float = 0.15
    body_radius: float = 0.1
    growth_steps: int = 16
    w_max: float = 10.0
    value_scale: float = 1.0     # weights and biases the agents set are scaled by this (small: agents shape the
                                 # structure quietly and lifetime learning grows the magnitudes that help)
    w_delta: float = 0.0         # >0: set_w / set_b add w_delta * value to the current weight / bias (small, many
                                 # edits: learning); 0: they set it to value_scale * value
    init_out: int = 0            # start overgrown: each agent begins with this many random outgoing axons
    init_w: float = 0.5          # ... with weights init_w * N(0, 1)
    bias_cost: float = 0.0       # owner pays bias_cost * |bias| per step (energy of a tonic drive)
    wire_cost: float = 0.0       # owner pays wire_cost * |w| * length per axon (leaves the system)
    axon_fee: float = 0.0        # owner pays this per outgoing axon (the value in use; the trainer ramps it)
    fee_mode: str = "price"      # price: each receiver posts its own price per incoming axon (op "price",
                                 # 0..price_max) and every sender pays it to that receiver (axon_fee unused);
                                 # transfer: the global axon_fee goes to the axon's target; sink: it is lost
    price_max: float = 1e-4      # cap on a posted price (about a tenth of what a useful axon earns); fixed.
                                 # A price action maps value/w_max, clipped to 0..1, to the cap: 0 or less is free
    n_markers: int = 0           # random per-agent tags; 0 = none (they are noise to the policy)
    # credit (per-agent reward) without ablations
    credit: str = "market"       # taylor: first-order D_i = dG/dgate_i (one backward pass)
                                 # market: food is paid to the motors and flows back along axons
                                 # exact : N+1 ablated runs (reference only; small N)
    market_pass: float = 0.8     # market: share of its income a neuron passes on to its suppliers
    market_fixed_keep: bool = True  # every non-sensor neuron keeps exactly 1 - market_pass; the passed part
                                    # is split among its axon suppliers only, and lost if it has none (no
                                    # reward for cutting useful suppliers). False: bias counts as a share kept
    market_signed: bool = False  # market: split by signed input share (inputs against the net drive are
                                 # charged) instead of |input| share
    wake_bg: float = 0.0         # >0: event-driven decisions. An agent acts only when woken: by surprise in its income
                                 # (|z| > wake_z against its running mean and spread), a change at its axons (new or
                                 # lost incoming axon, own axon cut), a dopamine surprise (each agent with wake_dop),
                                 # or at random with this rate. Asleep: no-op, and the policy is not run for it.
    wake_z: float = 2.0
    wake_dop: float = 0.2
    wake_rate: float = 0.1       # rate of the running income / G statistics
    actors_per_step: int = 0     # >0: only this many random agents per env may edit at each growth step
                                 # (the others no-op). An actor's own reward is then the change of G
                                 # caused by the step, split among the actors: with 1 actor it is exactly
                                 # the value of its own edit (the network before the step is the
                                 # counterfactual), at no extra cost. Use with more growth steps.
    alpha: float = 0.5           # A_i = alpha * A_G + (1 - alpha) * A_own (each normalized)
    feature_every: int = 0       # refresh observation features (gradients, activity) every k steps between
                                 # reward evaluations; 0 = only at reward evaluations
    eval_every: int = 1          # evaluate the network every k growth steps (potential-based rewards)
    # lifetime learning, once per episode: after growth, the grown network's existing weights and
    # biases get learn_steps Adam steps on fresh experience trials;
    # the final G and market credit are measured on the learned network. Topology never changes.
    learn_steps: int = 0             # external learner (backprop through the net): off; not part of the framework
    learn_lr: float = 0.1                 # Adam, cosine decay to 0
    learn_trials: int = 16
    learn_bias: str = "none"           # biases learned: "all" non-sensor, "motors", or "none" (agents set them;
                                       # learning hidden biases drove every hidden neuron on and drowned the motors)
    learn_l1: float = 0.0              # proximal L1 shrink per learning step, as a fraction of the step size
    learn_norm: str = "weight"         # step scale: "weight" (Adam), "network" (one RMS per network) or
                                       # "mixed" (Adam, denominator floored at the network RMS)
    learn_cut_body: bool = True           # gradient credits each step's food gain to that step's votes only
    allow_cut: bool = True       # buyers choose suppliers: an agent may cut an incoming axon (op "cut");
                                 # the sender may not reconnect to it for the rest of the episode
    persist_episodes: int = 0    # a net lives this many episodes (keeps wiring and learned weights); 0: fresh every episode
    path_features: bool = False  # observe hops from the nearest sensor and to the nearest motor (own and candidate)
    grad_features: bool = False   # observe dG/dw for candidate axons and dG/db (from the same backward pass)
    grad_scale: float = 5.0
    corr_samples: int = 32       # activity samples used for candidate correlations
    lazy_cand: bool = False      # observe() leaves out per-candidate features; cand_obs(b, i) builds them for the deciders only
    timing: bool = False         # record per-part wall time and op counts (cost breakdown)
    game: str = "none"           # "twins": germinal-centre twins (cheetah.py): op TWIN splits an agent into a pair with
                                 # w + delta / w - delta (latent edit); the pair takes turns every twin_period control steps,
                                 # is paid zero-sum by its dopamine difference over twin_window control steps, then may
                                 # APOPTOSE (savings to the sibling); the pair then dissolves
    twin_period: int = 5
    twin_window: int = 200
    init_alive: int = 0          # >0: only the first init_alive agent slots start alive (the rest: dormant places for
                                 # births); n_agents is then the preallocated maximum (--max-agents)
    consolidate: int = 0         # >0 (cheetah): synaptic tagging and capture. Edits change the working weight W and tag
                                 # the edited axons for this many segments; op CAPTURE sets the consolidated w_c = W for
                                 # the agent's tagged axons; an expired tag reverts W to w_c
    # game "castes" (explorer / consolidator; cheetah.py _caste_*): op SET_ROLE, value > 0: explorer with amplitude
    # a = caste_a_max * value / w_max (noise a * N(0,1) on its output), value <= 0: consolidator
    caste_a_max: float = 0.5
    explorer_cost: float = 0.0   # castes: explorers pay explorer_cost * a^2 per control step (energy, leaves the system)
    # game "colonies" (clonal colonies with policing; cheetah.py _colony_*): op DIVIDE (daughter in a dormant neighbour
    # place keeps the colony id), op POLICE (cut one incoming axon from a non-colony sender), pay pooled over same-colony
    # axon neighbours
    police_cost: float = 0.0     # colonies: cost of one POLICE action (charged over the next segment, leaves the system)
    divide_cost: float = 0.0     # colonies: cost of one DIVIDE action (same)
    # game "clonal" (clonal selection, frozen weights; cheetah.py _clonal_*): ops NOOP, DIVIDE, DIE, CONTEST only
    slot_pay: float = 0.0        # clonal: income per own out axon per control step x tanh(L), L = EMA of own e = w zn
    axon_cost: float = 0.0       # clonal: cost per own out axon per control step
    clonal_death: str = "choose" # clonal: "choose" (op DIE) or "neglect" (no DIE op; death only by bankruptcy)
    die_gift: bool = False       # clonal: DIE splits the dying agent's bank equally among its live direct (axon) neighbours
    trophic: float = 0.0         # clonal: >0 each live agent hands out trophic (1 + dop) per step to its input axons, split
                                 # by relu(w zn) (equally if all 0); replaces slot_pay tanh(L). One hop, fixed budget
    growth_cone: int = 0         # clonal: CONTEST allowed up to max_out + growth_cone own out axons (probation above max_out)
    clonal_lazy: bool = False    # clonal: no per-candidate masks: any CONTEST slot may be chosen and DIVIDE needs only
                                 # bank > div_bank; target / free place checked once at the op (invalid: a NOOP).
                                 # O(1) per decider instead of O(K)
    clonal_every: int = 1        # clonal: income (L, trophic shares) recomputed every k segments; paid each segment
    # game "trophic" (trophic economy; cheetah.py _tr_*): ops NOOP, EDIT (latent), SET_W, CUT, SET_B, DIVIDE. Each live
    # non-sensor HN issues tr_T per control step, split once per segment over its input axons by
    # s_ij = |w| relu(sign(w) zhat - tr_theta) (zhat: the axon's own synapse evidence, slow average); with no claim the
    # budget goes to its capped demand stock S_j (cap tr_stock_cap T seg), of which tr_release is added to the payout of
    # the next claimed segment. Upkeep per step (hidden): T (tr_upkeep + tr_axon n_out + tr_wsum sum |w_out|). DIVIDE (bank >
    # tr_div_bank T, a dormant near place, checked at the op): fee tr_div_fee T, twins w + delta (parent) / w - delta
    # (child), delta = the decision's latent edit; bank 50/50. Death only by bankruptcy. Reward: own net income / T.
    # game "ledger" (ledger lineages; ledger.py): ops NOOP, TRIAL (one own axon slot), TRIAL_G (own output gain), KEEP+,
    # KEEP-, REVERT, EXTEND, DIVIDE. Money in units of T = tr_T. A trial perturbs its target by sigma * amp (sigma = own +-1,
    # antithetic pairs, redrawn each segment); once per segment W_led += led_a * D * sigma, n += 1, savings += the same pay
    # (D = segment sum of the LMS dopamine). Fixed: TRIAL / EXTEND fee led_fee T, energy led_c (amp / amp_max)^2 T per active
    # segment, upkeep led_upkeep T per segment (live non-sensor HNs), timeout led_tmax segments (restores the committed value),
    # DIVIDE when savings > led_div_bank T (child: W_led / 2, n / 2, half savings, committed weights). Death: savings <= 0.
    led_a: float = 0.2          # pay sd ~1 T per segment at LMS D sd ~5.6 (N 1024 smoke)
    led_c: float = 0.05
    led_fee: float = 0.2
    led_upkeep: float = 0.05
    led_bank0: float = 100.0
    led_div_bank: float = 200.0
    led_tmax: int = 8
    led_amp: float = 0.1         # max trial amplitude on an axon weight (amp = led_amp (1 + tanh u0) / 2)
    led_gain_amp: float = 0.2    # max trial amplitude on the output gain
    led_gain_max: float = 2.0    # gain kept in [0, led_gain_max]
    led_cap: float = 0.3         # event-rate cap: deciders per segment x policy MACs / seg <= led_cap x live axons
    tr_T: float = 1e-4
    tr_theta: float = 0.0
    tr_release: float = 0.1
    tr_stock_cap: float = 50.0
    tr_upkeep: float = 0.5
    tr_axon: float = 0.01
    tr_wsum: float = 0.01
    tr_div_fee: float = 20.0
    tr_div_bank: float = 200.0
    tr_bank0: float = 100.0      # initial bank of the live hidden HNs, in units of T
    tr_plus_edit: bool = False   # variant: income + T x the edit x z pay (the local game's credit)
    # economy E1 (game "e1", econ.py): fixed K out-slots per HN, staggered settlement, ring-buffer synapse evidence
    e1_K: int = 128              # out-slots per HN (w = 0: cut)
    e1_W: int = 256              # settlement interval (control steps; rounded to whole segments), staggered by place
    e1_D: int = 1024             # mean decision interval (control steps; own geometric timer)
    e1_M: int = 16               # ring samples
    e1_S: int = 8                # control steps between ring samples
    e1_C: int = 8                # REWIRE candidates per decision
    e1_f: float = 1.0            # fee per HN per control step (money unit)
    e1_cw: float = 0.1           # v1 only: fee per unit sum |w_out| per control step, in units of f (v2: from break-even)
    e1_s0: float = 0.01          # v1 only: claim floor in relu(w zhat) / (s0 + sum) (v2: chance-level claim sum)
    e1_bank0: float = 100.0      # v1 only: initial bank (units of f); v2: bank0 = fee0 W 2, fee0 = f (1 + c_w A w0)
    e1_init_active: int = 64     # initial active slots per HN (3/4 near + 1/4 far)
    e1_T: float = 4.0            # v2: budget minted per target per control step, units of f (motors 8T)
    e1_v2: bool = True           # round-2 design (B3, DIVIDE/kin fixes, gain-1 init, chance-scaled z, break-even
                                 # s0/c_w, kin r=1); False: round-1 design with B1+B2 only
    e1_R: int = 4                # near radius (grid cells) for REWIRE candidates and initial wiring
    tr_wake: str = "full"       # "full": + own income surprise and own out axon lost; "lean": own bank crossing the
                                 # division threshold, own birth, dopamine surprise, chance only (no churn-driven wakes)
    # game "junctions" (gap-junction ensembles; cheetah.py _junc_*): op JUNCTION toggles the agent's own channel to one
    # near hidden candidate (one-sided: a junction exists if either side holds a channel; the holder pays junction_cost per
    # control step). Coupled HNs mix activity one hop per step (x += junction_g (mean partner x - x)), share noise (own
    # noise = mean of own and direct partners' raw eps), and pool pay over direct partners. POLICE closes and blocks a
    # channel a neighbour holds to the agent.
    junction_g: float = 0.2
    junction_cost: float = 0.0
    junction_max: int = 4        # junction partners per agent (cap)
    # oscillator HNs (neuron = "osc"; cheetah.py _osc_*): a fraction osc_frac of hidden places are phase oscillators
    neuron: str = "tanh"         # "tanh", "osc" or "spike" (metabolic stochastic-spiking HNs, spike.py)
    osc_frac: float = 0.0
    osc_raw_trace: bool = False  # osc: axon post signal = raw phase noise eps (else eps * (-kappa sin th))
    osc_frozen: bool = False     # CONTROL: frozen random oscillators: TUNE, EDIT, SET_W, SET_B masked for every agent
    osc_a: float = 2.0           # osc: amplitude relaxation rate (1/s)
    osc_r_noise: float = 0.05    # osc: amplitude noise scale (rho ~ N(0,1)); phase noise scale = hidden_noise
    osc_dt: float = 0.05         # osc: integration step (s) = one control step
    spike_sensor_gain: float = 2.0  # neuron "spike" (spike.py): sensor spike probability sigmoid(gain * obs)
    spike_motor_tau: float = 2.5    # spike: motors' input-current filter time constant (control steps)
    spike_wake: int = 0             # spike, >0: an agent decides after this many own spikes (+ dopamine surprise, max interval)
    spike_wake_max: int = 200       # spike_wake: segments without a decision before an agent decides anyway
    slow_obs: bool = False       # observe own output - its slow mean, and tonic dopamine (slow G - its decayed max)
    slow_rate: float = 1e-3      # slow_obs: EMA rate per control step
    consolidate_choose: bool = False  # consolidate: the agent picks the tag length from {2, 8, 32} segments with each edit


@dataclass
class ScaleModelConfig:
    enc_hidden: int = 64
    cand_hidden: int = 16
    init_log_std: float = -2.5     # quiet start: weights and biases ~ +-0.8 (w = w_max * tanh(u)), so the
                                   # first random networks do not drown the sensors (large random motor
                                   # biases fix the vote and no axon can steer)
    mean_bound: float = 2.5
    log_std_range: tuple = (-4.0, 0.5)
    edit_head: str = "mlp"         # "linear": per-candidate outputs = cand @ P(trunk) (hypernetwork, no per-candidate MLP)
                                   # "latent": OP_EDIT samples z (latent_r dims); own axon k moves by w_delta*w_max*clip(f_k . z)
                                   # with f_k = [z_obs, w/w_max, target act mean, corr, 1] (logp over z only, not per axon)
    latent_r: int = 5
    latent_init_log_std: float = -1.0
    latent_log_std_range: tuple = (-3.0, 0.5)


@dataclass
class ScalePPOConfig:
    n_envs: int = 16
    iterations: int = 300
    lr: float = 1e-3
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip: float = 0.2
    epochs: int = 4
    minibatches: int = 4
    value_coef: float = 0.5
    entropy_coef: float = 0.01
    max_grad_norm: float = 0.5
    store_agents: int = 64       # agents per env stored for the update (random each episode)
    ppo_sample: int = 0          # >0: train on at most this many sampled awake decisions (asleep agents cost nothing)
    joint_norm: bool = True      # normalize the alpha-mixed advantage once (False: each part separately, then mix)
    store_body: bool = True      # always store the body agents (sensors, motors); hidden agents fill the rest
    learn_alpha: bool = True     # each env draws its alpha = sigmoid(z), z ~ N(mu, sigma); the policy sees
                                 # alpha; mu and sigma follow REINFORCE on the envs' final G (food)
    alpha_lr: float = 0.02
    alpha_sigma: float = 1.0     # initial sigma of z (mu starts at logit(env.alpha))
    axon_fee: float = 0.0        # global fee modes only: final per-axon fee, ramped linearly from 0 ...
    fee_start: int = 50          # ... starting at this iteration ...
    fee_full: int = 150          # ... to the full fee at this one
    policy_anchor: float = 0.0   # >0: add beta * KL(pi_slow || pi) on the PPO batch (policy consolidation; pi_slow = EMA)
    anchor_tau: float = 0.01     # EMA rate of pi_slow's parameters, per PPO update
    target_kl: float = 0.0       # >0: stop the PPO epochs early once approx KL(old, new) of a minibatch exceeds this


@dataclass
class ScaleConfig:
    env: ScaleEnvConfig = field(default_factory=ScaleEnvConfig)
    model: ScaleModelConfig = field(default_factory=ScaleModelConfig)
    ppo: ScalePPOConfig = field(default_factory=ScalePPOConfig)
    seed: int = 0
    use_cuda: bool = False
    log_every: int = 10
    out_dir: str = "runs/scale"
    init_from: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "ScaleConfig":
        cfg = cls()
        for k, v in d.items():
            sub = getattr(cfg, k, None)
            if isinstance(v, dict) and sub is not None:
                for kk, vv in v.items():
                    if hasattr(sub, kk):
                        setattr(sub, kk, tuple(vv) if isinstance(vv, list) else vv)
            elif hasattr(cfg, k):
                setattr(cfg, k, v)
        return cfg
