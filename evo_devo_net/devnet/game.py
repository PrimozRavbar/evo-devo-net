"""Game G1: activity-driven development of a leaky reservoir (regime A).

Neuron (every HN): x <- (1-a) x + a tanh(sum_s w_s x_src(s) + b + w_u u); only input-wired HNs
(cells in the input region x < in_cols, an I/O layout rule) have w_u != 0.
Development: T_d steps of a NARMA input stream (own seed); every HN calls the shared policy every
K steps (staggered by birth / random seed phase). Ops: NOOP, DIVIDE, WIRE (<= 8 in-axons from
random alive HNs within radius R, weight W_WIRE*amount), CUT (own in-slot), EDIT_W (own in-slot or
own w_u), SET_BIAS, SET_LEAK, DIE. Child: free cell within R chosen at random, fixed random cell
(leak ~U[.1,1], b 0, no axons; w_u ~U[-1,1]*IN0 iff in the input region); nothing copied.
--syn-head 1: EDIT_W / CUT and the slot logits leave the HN head; at every call a synapse module
of the shared policy runs once per filled in-slot of the calling HN (and once for w_u if input-
wired) on [HN hidden h_i, local synapse features] and chooses keep / edit (w += DW*dz) / cut.
--w-budget C > 0: per-HN total in-weight budget sum_j |w_ij| + |w_u| <= C (fixed game rule). Edits
that raise it are clipped to the remaining room (refused + counted as fail if none); decreases are
free; WIRE's new weights and a newborn's w_u are clipped the same way; nothing is ever rescaled.
The remaining fraction 1 - sum|w|/C is an extra HN obs and an extra synapse feature.
--delay D > 0 (needs --syn-head): every synapse j->i has a delay d_ij in {1..D}; the forward
reads x_j(t - d_ij) from a per-HN ring buffer of the last D states (O(N) memory; buffer writes
counted in fwd). A new synapse starts at d = 1 (fixed). Only the synapse head changes d: an extra
3-way output (d-1 / keep / d+1, clipped to [1, D], own CRN stream) per synapse at each call of
the owner; the head observes its own d/D. w_u (input) has no delay.
--task mg: development under teacher-forced Mackey-Glass input from a dev segment disjoint from
the free-run train/val/test segments (tasks2/freerun.py); then the frozen net runs closed loop
(input = its own prediction) and is scored by mean vpt_inst on val windows (episode_mg).
--task iclreg: in-context linear regression (tasks2/icl.py): development on a concatenated stream
of episodes (own seed, d + 2 input channels, HN channel = row % (d + 2)); then the frozen net runs
each readout episode from x = 0 (frozen_query) and a ridge readout reads the query-step state.
--task dyck: bounded Dyck (tasks2/dyck.py), same structure as iclreg: development on concatenated
episodes (own seed, 2k one-hot channels), frozen net from x = 0 per episode, one-vs-all ridge on
the final state, score = val accuracy of the top-open-bracket type.
--task parity: delayed n-bit parity (tasks2/parity.py), same structure as dyck: one +-1 input
channel, target = parity of the par_n bits ending par_tau steps before the end (ridge, accuracy).
--task suite (--suite iclreg,dyck,parity): ONE development per evaluation on a stream that
interleaves whole episodes of the member tasks round-robin (input channels = disjoint union of the
members' channels, zeros on the others; no task-id channel), then the frozen net is scored on each
member with its own readout (each episode from x = 0, its channels only). Per-task normalised score
s = (L_rand(N) - L) / (L_rand(N) - L_ref) (tasks2/suite_ref.py: random dense-input ESN table in log N,
L_ref = GRU-32 CONTROL, or 0 where GRU-32 is at chance); score = mean s over the members.
--task forage: food/poison foraging (tasks2/forage.py, numpy port of the old multi-patch world, worth_odd):
development on concatenated exploration-driven trials (own seed, 38 sensor channels), freeze; a ridge
readout from the state at every step to the soft-normalised value gradient (teacher, fit only) is fit
on exploration trials, then the frozen net steers CLOSED LOOP (frozen_batch, x = 0 per trial);
score = mean closed-loop trial value gain (val).
--obs-ema 1: HN obs from O(1) running stats instead of the WIN window: per HN EMA of x, x^2 and
x(t)x(t-1) (rate 2/(WIN+1)), for input-wired HNs EMA of x u and x(t) u(t-1); global EMA of u, u^2.
Updated every ema_stride steps (counted in obs). Per-synapse corr = product of the two HNs'
current standardized deviations (single call-time sample, no per-synapse trace); synapse lag-1
corr and the HN lag-L autocorr are dropped (0). --cheap-hash 1: 16-bit CRN uniforms, 3 per hash.
--gate 1 (needs --syn-head): every K steps each HN evaluates a tiny linear gate of the shared policy
on 6 lazy local features (mean, sd, lag-1 over the last gate_win steps, input corr if input-wired,
budget room, age); it fires Bernoulli(sigmoid) with CRN uniforms. Only a fired HN (or an HN's
first scheduled call after birth) runs the full call: HN op head; the synapse head runs only if
the op is EDIT_SYN. All gate evals, features and uniforms are counted.
--in-vec 1 (needs --syn-head; no delay / obs-ema): an input-wired HN (same rule: born in the input
region) has an input weight VECTOR w_u (one input synapse per channel, init ~U[-1,1]*IN0/sqrt(din)
per entry, budget-clipped in channel order) instead of scalar w_u on channel row % din; drive term
w_u . u. Each nonzero entry is an individual synapse for the synapse head (slot FI + channel):
keep / edit (w += DW*dz, stays nonzero) / cut (entry -> 0, never re-created), from its own features
(weight, corr of x with its channel, lag-1 corr, channel mean / sd, budget room). There is no HN-head
EDIT_W path (the syn head decides all weight edits). HN obs: o[6] = sum_c w_c corr_c / sum|w_c|,
o[15] = sum |w_u|. Added forward 2 flops per nonzero input synapse per step (dev and frozen).
--in-gate 1 (needs --in-vec and --gate-syn): every input synapse has a type bit gtu (0 drive,
1 gate), 0 at birth and after a cut. Only the synapse head changes it: one extra logit per synapse,
flip with prob sigmoid(logit) (own CRN stream) when the synapse is kept or edited; its own type is
its last feature (as for recurrent gate-syn synapses). Forward: pre = (sum_drive w x + sum_drive_in
w_c u_c) * prod_gate sigmoid(w x) * prod_gate_in sigmoid(w_c u_c) + b; 5 flops per gate input
synapse per step (sigmoid 4 + product 1) on top of the 2 per input synapse.
--in-layout retino --in-C C (needs --in-vec; motivation: with full in-vec input the reused ICL genome
stalls at din 400-600, MinAtar N 18-48): obs = C planes of n_pix = din / C pixels. An input-wired HN
(same rule: born at xx < in_cols) gets input synapses only on the C channels of pixel
p = (y * in_cols + xx) % n_pix (I/O layout rule, like row % din; also for newborns; nothing inherited),
init ~U[-1,1]*IN0/sqrt(C). The other entries are 0 and never created (only the syn head edits / cuts
the existing ones). WIRE/CUT/DIVIDE/DIE unchanged; no pixel or coordinate feature in any obs.
Forward cost is 2 per nonzero input synapse (2C per input HN) as before.
--in-layout group --in-C C (same rule, motivation: the genome also stalls at din 65 with full in-vec,
charlm N 18-58): channels are split into din / C fixed consecutive groups; the input HN reads group
(y * in_cols + xx) % (din / C). The HN summary o[15] = sum |w_u| costs 2 per own synapse.
--task charlm (tasks2/charlm.py): develop on one-hot chars (fixed seeded vocab permutation as
channel order) of tiny Shakespeare from a seeded train offset, freeze, ridge from each state to the
next char (fit 20k train chars, alpha by val accuracy on 5k val chars); score = val accuracy, bpc
logged (temperature softmax).
--sel-stab 1 (game D1 SEL-STAB, docs/dev_genome_study_2026-12-25.md): WIRE (policy op) still takes its
count n from the count output (1 + (cnt+1)/2*7.999, <= free slots) and its scale from the amount
output, g = 1 + amt in (0, 2). Each of the n new synapses gets a source drawn over the WHOLE grid
with P(source = j) ~ exp(-d(i, j) / wire_lam), d = Chebyshev distance (fixed game rule), over alive
HNs j != i that are not already sources of i: rejection sampling of grid cells (distance d >= 1
with P(d) ~ 8d exp(-d/lam), d <= max(H, W) - 1, then a uniform cell of the 8d-cell ring; reject if
off-grid / empty / self / duplicate), at most wire_tries attempts per requested synapse (fewer
synapses if they run out; each accepted source is exactly ~ exp(-d/lam) over the valid HNs). Each
new synapse gets an independent weight w = g * N(0,1) / sqrt(FI) (Box-Muller), clipped to +-WMAX
(and budget-clipped in slot order if --w-budget). Uniforms come from the game's per-(seed, t, id)
hash stream. Then the synapse head keeps / edits / cuts (/ flips) each synapse as without the flag.
Cost (in pol, also cnt wire_fl): per attempt hash 12 + ceil(log2 dmax) + 12 + FI flops, per created
synapse hash 2*12 + 30 flops (Box-Muller, scale, clip).
--offer 8 (game OFFER; needs --syn-head --in-vec; no --mi / --sel-stab / delay / stf / ema / budget): on
every full (gate-fired) policy call of HN i the game draws M = 8 candidate synapses (fixed rule, hash
uniforms of the game stream): 4 uniform cells of the local box (radius R), 2 long-range cells with
P ~ exp(-d / OFFER_LAM), OFFER_LAM = 4 (the SEL-STAB ring draw), 2 input channels uniform over the
HN's own input mask (group / retino layout; HNs outside the input region, xx >= in_cols, get 2 more
local candidates instead). Self, empty cells, existing sources / input synapses and duplicates are
rejected before deciding (at most OFFER_TRIES = 4 attempts per requested candidate). For each
candidate the synapse head (shared hp = h Vh + c1, appended Vo / Vout / bout) sees local features only:
cov(candidate trace, own trace) over WIN, candidate fan-out / FI, distance bucket (no coordinates),
is_u, dopamine (0: no reward stream during development) and outputs an accept prob (one CRN uniform)
and an initial weight clip(z_w, +-WMAX). Accepted recurrent candidates take the first free in-slot
(full -> refused; type bit = the call's op-head type bit with --gate-syn); accepted input candidates
re-create the w_u entry (drive type). The op head's WIRE is played as NOOP (counted offer_wire_noop).
All draws, tries, trace reads (2 WIN per candidate), features and head evals (refused included) are
counted as learning cost (obs / pol, also offer_fl). Writes only via apply_op -> _apply_offer.
--offer-tk P --tk-every S (game TRY-AND-KEEP, needs --offer; devnet/trykeep.py, docs/game_try_and_keep.md): same OFFER
draw and decisions, but candidates and held synapses are both shown with the same local features (weight, 3
correlations over P sparse same-episode (t-1, t) pairs, source fan-out, is_input; no distance), and the HN sees dopamine.
--offer-range 1 (game CHOOSE RANGE, needs --offer-tk; devnet/reach.py, docs/game_choose_range.md): at every draw one more
HN-head output sets the box radius and the long-range length of that draw, 1 to 16 cells; output 0 = the fixed draw (4).
--twocomp 1 (game TWO-COMP; needs --syn-head; no --mi / --offer / --stf / --delay / --obs-ema): every HN
has its fast state x (as before) and a slow trace c, updated after x each step: c += r (x - c) (3 flops
per HN per step, forward). r is per HN, set only at SET_BIAS (policy call) from an appended HN-head
output z_r: r = 0.05 * 10**tanh(z_r) in [0.005, 0.5] (fixed range; z_r = 0 -> 0.05). Every recurrent
synapse (drive or gate type) has a tag: 0 reads presynaptic x, 1 reads presynaptic c (1 flop per
c-tagged synapse per step, forward). WIRE: each new synapse is c-tagged with the op head's prob
p = max(0, tanh(z_tag)) (one counted CRN uniform per synapse, TC_TAG_KEY); EDIT_SYN: the syn head
sees the synapse's own tag (extra feature) and flips it with prob max(0, tanh(z_flip)) (TC_FLIP_KEY),
kept / edited synapses only. CUT, DIE (both sides), rewired slots: tag x. Newborn: c = 0, r = 0.05, all
tags x; nothing copied from the parent. Input synapses read u (no tag). Readout reads x only.
Only apply_op / apply_syn write the net structure/parameters (tests check this). Obs are local stats over the
last WIN steps before each call (counted). Then the frozen net is scored by a ridge readout.
"""
from dataclasses import asdict, dataclass

import numpy as np

from evo_devo_net.genome.policy import hash_uniform
from evo_devo_net.tasks2 import reservoir as R

from . import look as LK
from . import reach as RG
from . import trykeep as TK
from .policy import CUT, DIE, DIVIDE, EDIT_SYN, EDIT_W, N_OPS, NOOP, SET_BIAS, SET_LEAK, WIRE, Spec

OBS_DIM = 16
OFFER_M = 8                           # --offer: default candidates per full call
OFFER_MS = (4, 8, 16, 32)              # --offer M allowed (fixed set; --game-gene picks one)
BANK_X = 9                            # obs bank extras: own state channels (4), dopamine, nbr mean x,
                                      # field, reciprocal in-sources / FI, 2-hop mean source fan-in / FI
NM_ACTS = {"tanh": np.tanh, "relu": lambda z: np.clip(z, 0.0, 4.0), "sigmoid": lambda z: 1 / (1 + np.exp(-z)),
           "spike": lambda z: (z > 0).astype(np.float64)}
NM_KMAX = 4                           # evolved neuron: max state channels
NM_P = NM_KMAX * (1 + 4 * NM_KMAX + 2)  # gv, Ain, Arec, U1, U2, cb, lam


def nm_init():
    """Evolved-neuron params that reproduce the plain leaky tanh on channel 0: message gv = e0,
    Ain = I, Arec = U1 = U2 = 0, cb = 0, lam = 1."""
    K = NM_KMAX
    return np.concatenate([np.eye(K)[0], np.eye(K).ravel(), np.zeros(3 * K * K), np.zeros(K), np.ones(K)])


def cell_maker(cfg):
    """--cell-k k > 0, EVOLVED CELL: None, or (update, flops per HN). Every HN has k hidden states X (.., n, k) and sends x = X @ gv.
    update(X, I (.., n) = weighted inputs + bias, a (n,) = the leak the policy set): Z = I Ain[0] + X Arec + (X U1) * (I U2[0]) + cb;
    X += clip(lam a, 0, 1) (act(Z) - X). The numbers (--cell-par) and act are the same for all HNs and evolve with the game;
    nm_init() is the plain leaky tanh. Same code in development and in the frozen net."""
    k = cfg.cell_k
    if not k:
        return None
    P, act = nm_unpack(cfg.cell_par if len(cfg.cell_par) else nm_init(), k), NM_ACTS[cfg.cell_act]
    ain, u2, rec, u1, cb, gv = P["Ain"][0], P["U2"][0], P["Arec"], P["U1"], P["cb"], P["gv"]

    lam, a1, r1, b1 = P["lam"], float(ain[0]), float(rec[0, 0]), float(u1[0, 0] * u2[0])

    def update1(X, drive, a):                               # k = 1, same formula in numbers instead of 1 x 1 matrices
        x = X[..., 0]
        z = drive * a1 + (x * r1 + cb[0] if r1 or cb[0] else 0.0)
        if b1:
            z = z + x * b1 * drive
        ac = np.clip(lam[0] * a, 0.0, 1.0)
        x = (1 - ac) * x + ac * act(z)
        return x[..., None], x * gv[0]

    def update(X, drive, a):
        dr = drive[..., None]
        ac = np.clip(P["lam"] * a[:, None], 0.0, 1.0)
        X = (1 - ac) * X + ac * act(dr * ain + X @ rec + (X @ u1) * (dr * u2) + cb)
        return X, X @ gv
    return update1 if k == 1 else update, 1 + 4 * k * k + 20 * k                   # bias; two matrix products; k x (2 + 3 + 1 + act 8 + leak 4 + output 2)


def nm_unpack(par, k):
    K = NM_KMAX
    v = np.asarray(par, np.float64)
    assert v.size == NM_P, v.size
    gv, o = v[:K], K
    M = [v[o + j * K * K:o + (j + 1) * K * K].reshape(K, K)[:k, :k] for j in range(4)]
    o += 4 * K * K
    return dict(gv=gv[:k], Ain=M[0], Arec=M[1], U1=M[2], U2=M[3], cb=v[o:o + K][:k], lam=v[o + K:o + 2 * K][:k])


OFFER_SPLIT = (4, 2, 2)               # --offer: local box / long-range / input channels at M = 8


def offer_split(M):
    """--offer candidate split for M: (M/2 local, M/4 long-range, M/4 input); M = 8 -> OFFER_SPLIT."""
    return (M // 2, M // 4, M // 4)
OFFER_LAM = 4.0                       # --offer: long-range length constant (Chebyshev cells, fixed)
OFFER_TRIES = 4                       # --offer: rejection-sampling attempts per requested candidate
QUERY_MAX = 125_000_000               # frozen_query: most numbers in one input-drive table (memory only)
NO_HIT = (np.zeros(0, np.int64),) * 2
GAME_STREAM = 0x5EED                  # rng stream offset for game randomness (placement, picks)
DEV_TEST_SEED = 2024                  # fixed development stream for the reported test


@dataclass
class Cfg:
    H: int = 64
    W: int = 64                       # cap N = H*W
    R: int = 4                        # radius (Chebyshev) for DIVIDE / WIRE / density
    FI: int = 16                      # in-slots per HN
    K: int = 200                      # steps between calls of one HN
    T_d: int = 2000                   # development steps
    WIN: int = 20                     # obs window (steps before each call)
    in_cols: int = 8                  # input region: cells with x < in_cols are input-wired
    IN0: float = 0.5                  # w_u ~ U[-1,1]*IN0 for a new input-wired HN
    W_WIRE: float = 1.0               # new axon weight = W_WIRE * amount
    DW: float = 0.5                   # EDIT_W step = DW * amount
    WMAX: float = 2.0
    n_seed_in: int = 8
    n_seed_hid: int = 8
    hidden: int = 16
    syn_head: int = 0                 # 1: per-synapse decisions by the policy's synapse module
    syn_hidden: int = 4
    w_budget: float = 0.0             # >0: per-HN in-weight budget C (fixed, no ramp)
    delay: int = 0                    # >0: per-synapse delays in {1..delay}, edited by syn head
    task: str = "narma"               # narma | mg | popauto | popcount | iclreg | dyck | parity | suite | forage
    mg_horizon: int = 1500            # mg, ES fitness: closed-loop horizon (fixed)
    mg_nval: int = 10                 # mg, ES fitness: number of val windows (first k, fixed)
    obs_ema: int = 0                  # 1: O(1) running-EMA obs instead of the WIN window
    ema_stride: int = 4               # EMA update every this many steps (obs_ema; fixed)
    cheap_hash: int = 0               # 1: 16-bit CRN uniforms, 3 per hash (policy sampling)
    gate: int = 0                     # 1: policy gate decides whether an HN makes a full call
    gate_win: int = 8                 # gate features: last gate_win steps (<= WIN)
    stf: int = 0                      # 1: per-synapse facilitation u (needs --syn-head)
    stf_tau_max: float = 100.0        # tau_f in [1, stf_tau_max] (< episode length)
    gate_syn: int = 0                 # 1: WIRE type bit (policy): driving or gating synapses
    n_val: int = 20                   # pop tasks: val episodes of the ES fitness
    auto_L: int = 52                  # popauto: Autoencode length for development + fitness
    auto_L_test: int = 0              # 1: TEST also on auto_L (else AutoencodeEasy, L = 52)
    birth_order: int = 0              # 1: lineage depth obs (4-dim), observation only
    fit_alpha: float = 0.0            # pop/iclreg: >0 = ES fitness uses one fixed-alpha ridge fit (TEST: full)
    icl_d: int = 10                   # iclreg: input dimension d of x (input channels d + 2)
    icl_k: int = 20                   # iclreg: context pairs per episode (episode length k + 1)
    in_vec: int = 0                   # 1: input HNs have one input synapse per channel (vector w_u)
    in_gate: int = 0                  # 1: input synapses have a drive / gate type bit (syn head)
    in_layout: str = "full"           # in_vec: full (every channel) | retino (C channels of one pixel) | group
    in_C: int = 1                     # retino: channels per pixel; group: channels per consecutive group
    dyck_k: int = 4                   # dyck: bracket types (input channels 2k, k classes)
    dyck_m: int = 8                   # dyck: max nesting depth
    dyck_T: int = 40                  # dyck: episode length
    par_n: int = 5                    # parity: number of bits in the parity
    par_tau: int = 10                 # parity: the n bits end tau steps before the episode end
    par_T: int = 30                   # parity: episode length
    suite: str = "iclreg,dyck,parity"  # suite: member tasks (union of input channels)
    tasks: str = "smnist,psmnist,sfmnist"   # --task multi: member tasks (tasks2/smnist.py)
    sq_fit: int = 0                   # --task seqcls ES fitness: fit / val samples per member (0: module N_FIT / N_VAL)
    sq_val: int = 0
    forage_mode: str = "multi"        # forage: multi (worth_odd teacher world) | poison (2 patches, 1 cue)
    sel_stab: int = 0                 # 1: WIRE draws sources ~exp(-d/wire_lam) over the grid, random w
    wire_lam: float = 4.0             # sel_stab: length constant (Chebyshev cells) of the source draw
    wire_tries: int = 16              # sel_stab: max rejection-sampling attempts per requested synapse
    mi: int = 0                       # 1: MI-DEND branch tags A/B per synapse + per-HN g (policy)
    offer: int = 0                    # 8: OFFER game, M = 8 candidate synapses per full call (WIRE -> NOOP)
    offer_tk: int = 0                 # >0: TRY-AND-KEEP features (with --offer) over this many (t-1, t) pairs
    tk_every: int = 32                # offer_tk: one pair per block of this many steps (window = offer_tk * tk_every)
    look: int = 0                     # 1: LOOK AGAIN LATER (with --offer-tk): memory m + look interval per synapse
    offer_range: int = 0              # 1: CHOOSE RANGE (with --offer-tk): the HN head sets the reach of its candidate draw
                                      # 2: CANDIDATES EVOLVE: + the shares of 5 candidate kinds, reach up to the whole grid
    cell_k: int = 0                   # >0: EVOLVED CELL with k hidden states (plain neuron games; see cell_maker)
    cell_act: str = "tanh"            # evolved cell: tanh | relu | sigmoid | spike
    cell_par: tuple = ()              # evolved cell: its NM_P numbers (game gene); () = the plain leaky tanh
    offer_tries: int = 4              # --offer-range 2: attempts per candidate
    look_arm: str = ""                # CONTROL twins of --look: mperm (m scrambled) | mzero (m shown as 0)
    twocomp: int = 0                  # 1: TWO-COMP slow trace c per HN (rate r, policy) + per-synapse x/c tag
    obs_off: int = 0                  # bit i: HN obs feature i is 0 (game rule; --game-gene)
    syn_off: int = 0                  # bit i < 7: base synapse feature i is 0 (game rule; --game-gene)
    nm_k: int = 0                     # >0: EVOLVED NEURON game, k state channels (needs --twocomp heads)
    nm_par: tuple = ()                # evolved neuron/message function params (NM_P reals; game gene)
    obs_proj: tuple = ()              # evolved obs projection (OBS_DIM x (OBS_DIM + BANK_X)); () = none
    nm_act: str = "tanh"              # evolved neuron activation: tanh | relu | sigmoid | spike
    signal: str = "none"              # signal between HNs in the obs bank: none | nbr | field
    field_decay: float = 0.9          # signal field: per-step decay of the diffusing activity field
    birth: str = "box"                # DIVIDE placement (game rule): box (uniform free cell) | near | far | amount
    lifelong: int = 0                 # closed-loop tasks: 1 = the policy keeps calling during the scored episodes
    n_seed_out: int = 0               # closed-loop tasks: seed motor HNs at column W-1 (I/O layout rule)
    out_cols: int = 1                 # closed-loop tasks: motor region = cells with column >= W - out_cols
    motor_temp: float = 0.0           # closed-loop discrete tasks: 0 = argmax motor readout; > 0 = action sampled
                                      # from softmax(y / motor_temp) with the game's CRN hash uniforms (I/O rule)
    protect_io: int = 0               # 1: DIE refused (counted fail) for HNs in the input region (column < in_cols)
                                      # or, with n_seed_out > 0, the motor region (I/O layout rule; game gene)
    xt_rank: int = 0                  # --task xtask: 1 = ES score = mean over members and seeds of the candidate's rank by raw score
                                      # inside its iteration (train_devnet.py); no refs needed
    loco_len: int = 300               # locomotion tasks (tasks2/loco.py): steps per episode
    xtasks: str = ""                  # --task xtask: member tasks (tasks2/xtask.py), comma separated
    xt_k: int = 0                     # --task xtask ES fitness: members sampled per evaluation (0 = all); the
                                      # subset is drawn from the episode seed (same for all candidates of an it)
    op_off: int = 0                   # bit op: op disabled (masked in the op head); EDIT_W also EDIT_SYN and
                                      # per-synapse edits (played as keep), CUT also per-synapse cuts

    def dict(self):
        return asdict(self)


def input_dim_for(cfg):
    """Input channels: 1 (narma, mg), the one-hot obs size of the POPGym task, or d + 2 (iclreg)."""
    if cfg.task == "iclreg":
        return cfg.icl_d + 2
    if cfg.task == "dyck":
        return 2 * cfg.dyck_k
    if cfg.task in ("parity", "smnist", "psmnist", "sfmnist", "multi"):
        return 1
    if cfg.task == "charlm":
        from evo_devo_net.tasks2.charlm import input_dim
        return input_dim()
    if cfg.task == "shd":
        from evo_devo_net.tasks2.shd import DIN
        return DIN
    if cfg.task.startswith("gsc"):                           # gsc and its word groups (tasks2/gsc_groups.py)
        from evo_devo_net.tasks2.gsc import DIN
        return DIN
    if cfg.task == "seqcls":
        from evo_devo_net.tasks2.seqcls import input_dim
        return input_dim(cfg.tasks)
    if cfg.task.startswith("l96_"):
        from evo_devo_net.tasks2.chaos import TASKS
        return TASKS[cfg.task]["din"]
    from evo_devo_net.tasks2 import closedloop as CLP
    if CLP.is_closed(cfg.task):
        return CLP.TASKS[cfg.task]["din"]
    if cfg.task == "forage":
        from evo_devo_net.tasks2.forage import input_dim
        return input_dim(cfg.forage_mode)
    if cfg.task == "suite":
        return sum(suite_dims(cfg))
    if cfg.task.startswith("pop"):
        from evo_devo_net.tasks2.popgym_tasks import input_dim
        return input_dim(cfg.task)
    return 1


SUITE_TASKS = ("iclreg", "dyck", "parity")


def suite_tasks(cfg):
    ts = [t for t in cfg.suite.split(",") if t]
    assert ts and all(t in SUITE_TASKS for t in ts) and len(set(ts)) == len(ts), cfg.suite
    return ts


def suite_dims(cfg):
    """Input channels of each suite member (the suite input is their disjoint union)."""
    return [{"iclreg": cfg.icl_d + 2, "dyck": 2 * cfg.dyck_k, "parity": 1}[t] for t in suite_tasks(cfg)]


def obs_dim_for(cfg):
    return OBS_DIM + int(cfg.w_budget > 0) + 4 * int(cfg.birth_order > 0) + int(cfg.offer_tk > 0)


def depth_code(d):
    """4-dim lineage-depth encoding (obs only): sin/cos of depth at scales 4 and 16."""
    d = np.asarray(d, np.float64)
    return np.stack([np.sin(d / 4), np.cos(d / 4), np.sin(d / 16), np.cos(d / 16)], -1)


def spec_for(cfg):
    if cfg.offer_tk:                                        # TRY-AND-KEEP: one feature list for both heads
        return Spec(obs_dim_for(cfg), cfg.FI + 1, cfg.hidden, syn=True, syn_hidden=cfg.syn_hidden,
                    syn_feat=TK.TK_FEAT, cheap_hash=bool(cfg.cheap_hash), offer=True, offer_feat=TK.TK_FEAT,
                    look=bool(cfg.look), offer_range=cfg.offer_range)
    return Spec(obs_dim_for(cfg), cfg.FI + 1, cfg.hidden, syn=bool(cfg.syn_head),
                syn_hidden=cfg.syn_hidden,
                syn_feat=7 + int(cfg.w_budget > 0) + int(cfg.delay > 0) + 2 * int(cfg.stf > 0)
                + int(cfg.gate_syn > 0),
                delay=cfg.delay > 0, cheap_hash=bool(cfg.cheap_hash), gate=bool(cfg.gate),
                stf=bool(cfg.stf), gsyn=bool(cfg.gate_syn), ingate=bool(cfg.in_gate),
                mi=bool(cfg.mi), offer=bool(cfg.offer), twocomp=bool(cfg.twocomp))


STEP_KEEP = True                      # Net.keep_arrays (tests switch it off to compare)


class Net:
    def __init__(self, cfg, ep_seed):
        c = self.cfg = cfg
        self.cap = c.H * c.W
        self.seed = int(ep_seed)
        n = self.cap
        self.alive = np.zeros(n, bool)
        self.pos = np.full((n, 2), -1, np.int64)
        self.occ = np.full((c.H, c.W), -1, np.int64)
        self.x = np.zeros(n + 1)                            # x[cap] = 0 (empty slot source)
        self.cell = cell_maker(c)
        if self.cell:
            assert not (c.nm_k or c.gate_syn or c.mi or c.twocomp or c.stf or c.delay or c.obs_ema), "--cell-k: plain neuron games"
            self.cx = np.zeros((n, c.cell_k))               # hidden states
        self.a = np.ones(n)
        self.b = np.zeros(n)
        self.din = input_dim_for(c)
        self.vec = bool(c.in_vec)
        if self.vec:
            assert c.syn_head and c.delay == 0 and not c.obs_ema, "--in-vec: syn head, no delay/ema"
        assert c.in_layout in ("full", "retino", "group", "space"), c.in_layout
        if c.in_layout != "full":
            assert self.vec and c.in_C >= 1 and self.din % c.in_C == 0 and c.w_budget <= 0, \
                "--in-layout retino/group: in_vec, din % in_C, no w_budget"
        self.wu = np.zeros((n, self.din)) if self.vec else np.zeros(n)
        self.ig = bool(c.in_gate)
        if self.ig:
            assert self.vec and c.gate_syn, "--in-gate needs --in-vec and --gate-syn"
            self.gtu = np.zeros((n, self.din), np.int64)    # input synapse type: 0 drive, 1 gate
            self.cnt_in_flip = 0
        self.src = np.full((n, c.FI), n, np.int64)          # n = empty
        self.w = np.zeros((n, c.FI))
        self.fo = np.zeros(n, np.int64)
        self.birth = np.zeros(n, np.int64)
        self.next_call = np.full(n, 1 << 60, np.int64)
        self.hist = np.zeros((n + 1, c.WIN))
        self.uhist = np.zeros(c.WIN) if self.din == 1 else np.zeros((c.WIN, self.din))
        self.ch = np.zeros(n, np.int64)                     # input channel (I/O layout: row % din)
        self.depth = np.zeros(n, np.int64)                  # lineage depth (birth order)
        self.parent = np.full(n, -1, np.int64)              # parent id (-1: seed HN)
        self.cnt = dict(fwd=0.0, fwd_hn=0.0, obs=0.0, pol=0.0, calls=0,
                        ops=np.zeros(N_OPS + int(c.gate > 0), np.int64),
                        fail=0, obs_syn=0.0, pol_syn=0.0, n_syn=0,
                        syn_ops=np.zeros(3, np.int64))
        if c.delay > 0:
            assert c.syn_head, "--delay needs --syn-head"
            self.d = np.ones((n, c.FI), np.int64)
            self.xbuf = np.zeros((c.delay, n + 1))          # xbuf[t % D] = x(t); col n = 0
            self.cnt["d_ops"] = np.zeros(3, np.int64)
        if c.stf:
            assert c.syn_head and not c.obs_ema and c.delay == 0, "--stf: syn head, no ema/delay"
            self.Uf = np.ones((n, c.FI))                    # facilitation U (policy)
            self.tf = np.ones((n, c.FI))                    # facilitation tau_f (policy)
            self.uf = np.ones((n, c.FI))                    # facilitation state u
            self.cnt["fwd_stf"] = 0.0
        if c.gate_syn:
            assert c.syn_head and not c.obs_ema and c.delay == 0 and not c.stf, \
                "--gate-syn: syn head, no ema/delay/stf"
            self.gt = np.zeros((n, c.FI), np.int64)          # synapse type: 0 drive, 1 gate
            self.cnt["n_gate_syn_wired"] = 0
        self.mi = bool(c.mi)
        if self.mi:
            assert c.syn_head and self.vec and c.delay == 0 and not c.stf and not c.obs_ema, \
                "--mi: syn head, in_vec, no delay/stf/ema"
            self.tg = np.zeros((n, c.FI), np.int64)          # recurrent branch tag: 0 A, 1 B
            self.tgu = np.zeros((n, self.din), np.int64)     # input branch tag: 0 A, 1 B
            self.gm = np.zeros(n)                            # per-HN g (policy, SET_BIAS path)
            self.cnt.update(mi_wired_B=0, mi_flips=0, mi_gset=0)
        if c.gate:
            assert c.syn_head, "--gate needs --syn-head"
            self.called = np.zeros(n, bool)                 # first scheduled call is ungated
            self.cnt.update(gate_evals=0, gate_fires=0, gate_fl=0.0, hn_steps=0)
        if c.obs_ema:
            assert self.din == 1, "--obs-ema needs a scalar input"
            self.beta = 2.0 / (c.WIN + 1)
            self.em = np.zeros(n + 1)                       # EMA x
            self.eq = np.zeros(n + 1)                       # EMA x^2
            self.ec1 = np.zeros(n)                          # EMA x(t) x(t-1)
            self.exu = np.zeros(n)                          # EMA x(t) u(t)    (input-wired)
            self.exu1 = np.zeros(n)                         # EMA x(t) u(t-1)  (input-wired)
            self.emu = self.equ = self.u_prev = 0.0
        if c.sel_stab:
            dmax = max(c.H, c.W) - 1
            dd = np.arange(1, dmax + 1)
            pd = 8 * dd * np.exp(-dd / c.wire_lam)
            self.wcdf = np.cumsum(pd) / pd.sum()            # game constant: P(d) of the source draw
            self.wlog = int(np.ceil(np.log2(max(dmax, 2))))
            self.cnt.update(wire_fl=0.0, wire_try=0, wire_made=0, wire_far=0)
        self.offer = bool(c.offer)
        if self.offer:
            assert c.offer in OFFER_MS, f"--offer takes M in {OFFER_MS}"
            assert c.syn_head and self.vec and not c.mi and not c.sel_stab and c.delay == 0 \
                and not c.stf and not c.obs_ema and c.w_budget <= 0, \
                "--offer: syn head, in_vec, no mi/sel_stab/delay/stf/ema/budget"
            dmax = max(c.H, c.W) - 1
            dd = np.arange(1, dmax + 1)
            pd = 8 * dd * np.exp(-dd / OFFER_LAM)
            self.ocdf = np.cumsum(pd) / pd.sum()            # game constant: P(d) of long-range draws
            self.olog = int(np.ceil(np.log2(max(dmax, 2))))
            self.cnt.update(offer_fl=0.0, offer_calls=0, offer_cands=0, offer_cand_in=0,
                            offer_tries=0, offer_acc=0, offer_acc_in=0, offer_made=0,
                            offer_made_in=0, offer_refused=0, offer_wire_noop=0)
        self.tk = bool(c.offer_tk)
        self.lk = bool(c.look)
        assert self.tk or not self.lk and not c.look_arm, "--look needs --offer-tk"
        self.rg = bool(c.offer_range)
        if self.rg:
            RG.init(self)
        assert self.lk or not c.look_arm, "--look-arm needs --look"
        self.rec = None                                     # list: record the decisions (yoked twin CONTROL)
        self._made = None
        if self.tk:
            TK.init(self)
        assert c.signal in ("none", "nbr", "field") and c.birth in ("box", "near", "far", "amount") \
            and c.nm_act in NM_ACTS, (c.signal, c.birth, c.nm_act)
        if c.signal == "field":
            self.field = np.zeros((c.H, c.W))
        self.nm = c.nm_k > 0
        if self.nm:                                         # EVOLVED NEURON: k state channels
            assert c.twocomp and 1 <= c.nm_k <= NM_KMAX and not c.mi and not c.offer and not c.stf \
                and c.delay == 0 and not c.obs_ema, "--nm-k: needs twocomp heads, no mi/offer/stf/delay/ema"
            self.X = np.zeros((n + 1, NM_KMAX))
            self.nmp = nm_unpack(c.nm_par, c.nm_k)
        self.tc = bool(c.twocomp)
        if self.tc:
            from .policy import TC_R0
            assert c.syn_head and not c.mi and not c.offer and not c.stf and c.delay == 0 \
                and not c.obs_ema, "--twocomp: syn head, no mi/offer/stf/delay/ema"
            self.cv = np.zeros(n + 1)                       # slow trace c; cv[cap] = 0 (empty slot)
            self.rr = np.full(n, TC_R0)                     # per-HN rate r (policy, SET_BIAS path)
            self.tct = np.zeros((n, c.FI), np.int64)        # recurrent synapse tag: 0 x, 1 c
            self.cnt.update(tc_wired_c=0, tc_flips=0, tc_rset=0, fwd_tc=0.0)
        self.t = 0
        self.da = 0.0                                       # global dopamine (closed-loop tasks: reward EMA)
        self.frozen_flag = False                            # set after development: no writes
        # seed net (fixed layout): input-wired HNs at x=0, hidden at x=in_cols (outside input region)
        y0 = c.H // 2 - c.n_seed_in // 2
        for k in range(c.n_seed_in):
            self._new(y0 + k, 0, t=0)
        y0 = c.H // 2 - c.n_seed_hid // 2
        for k in range(c.n_seed_hid):
            self._new(y0 + k, min(c.in_cols, c.W - 1), t=0)
        y0 = c.H // 2 - c.n_seed_out // 2                   # closed-loop motor seeds (I/O layout)
        for k in range(c.n_seed_out):
            self._new(y0 + k, c.W - 1, t=0)
        ids = np.flatnonzero(self.alive)
        ph = (hash_uniform(self.seed + GAME_STREAM, -1, ids, 1)[:, 0] * c.K).astype(np.int64)
        self.next_call[ids] = c.WIN + ph

    # ---------------------------------------------------------------- game-rule helpers
    def _u(self, t, i, n):
        return hash_uniform(self.seed + GAME_STREAM, t, np.array([i]), n)[0]

    def _new(self, y, xx, t):
        """Fixed random cell at (y, xx). Only called by the seed layout and by DIVIDE."""
        c = self.cfg
        i = int(np.flatnonzero(~self.alive)[0])
        r = self._u(t, 10_000_000 + i, 2)
        self.alive[i] = True
        self.pos[i] = (y, xx)
        self.occ[y, xx] = i
        self.x[i] = 0.0
        if self.cell:
            self.cx[i] = 0.0
        self.hist[i] = 0.0
        if self.nm:
            self.X[i] = 0.0
        if c.gate:
            self.called[i] = False
        if c.obs_ema:
            self.em[i] = self.eq[i] = self.ec1[i] = self.exu[i] = self.exu1[i] = 0.0
        if c.delay > 0:
            self.xbuf[:, i] = 0.0
            self.d[i] = 1
        if c.stf:
            self.Uf[i] = self.tf[i] = self.uf[i] = 1.0
        if c.gate_syn:
            self.gt[i] = 0
        self.a[i] = 0.1 + 0.9 * r[0]
        self.b[i] = 0.0
        if self.ig:
            self.gtu[i] = 0                                 # input synapses start as drive
        if self.tc:                                         # newborn: c = 0, r = 0.05, tags x
            from .policy import TC_R0
            self.cv[i] = 0.0
            self.rr[i] = TC_R0
            self.tct[i] = 0
        if self.mi:                                         # newborn: all tags A, g = 0
            self.tg[i] = 0
            self.tgu[i] = 0
            self.gm[i] = 0.0
        if self.vec:                                        # one input synapse per channel
            self.wu[i] = 0.0
            if xx < c.in_cols and c.in_layout != "full":      # C channels of pixel / group (y, xx)
                C = c.in_C
                v = np.zeros(self.din)
                v[self.retino_idx(y, xx)] = (2 * self._u(t, 20_000_000 + i, C) - 1) * c.IN0 / np.sqrt(C)
                self.wu[i] = v
            elif xx < c.in_cols:
                v = (2 * self._u(t, 20_000_000 + i, self.din) - 1) * c.IN0 / np.sqrt(self.din)
                room = c.w_budget
                for q in range(self.din):                   # budget clip in channel order
                    if c.w_budget > 0:
                        v[q] = np.sign(v[q]) * min(abs(v[q]), room)
                        room -= abs(v[q])
                    self.wu[i, q] = v[q]
        else:
            self.wu[i] = (2 * r[1] - 1) * c.IN0 if xx < c.in_cols else 0.0
        self.ch[i] = y % self.din
        if c.w_budget > 0 and not self.vec:                 # newborn w_u counts against the cap
            self.wu[i] = np.sign(self.wu[i]) * min(abs(self.wu[i]), c.w_budget)
        self.src[i] = self.cap
        self.w[i] = 0.0
        self.fo[i] = 0
        self.birth[i] = t
        self.next_call[i] = t + c.K
        self.depth[i] = 0
        self.parent[i] = -1
        if self.tk:
            TK.born(self, i)
            if self.lk:
                LK.born(self, i)
        return i

    def retino_idx(self, y, xx):
        """--in-layout retino / group (I/O layout rule): input cell (y, xx), xx < in_cols, gets unit
        k = (y * in_cols + xx) % n_units, n_units = din / in_C. retino: the in_C channels of pixel k
        of an obs laid out as in_C planes of n_units pixels (channel ch * n_units + k); group: the
        in_C consecutive channels k * in_C .. k * in_C + in_C - 1. Decides only which channels
        exist; values are the newborn's random init and later policy edits."""
        c = self.cfg
        if c.in_layout == "space":           # the in_C channels around y * din / H (ring): nearby rows read nearby channels
            return (int(y) * self.din // c.H + np.arange(c.in_C) - c.in_C // 2) % self.din
        nu = self.din // c.in_C
        k = (int(y) * c.in_cols + int(xx)) % nu
        if c.in_layout == "group":
            return k * c.in_C + np.arange(c.in_C)
        return np.arange(c.in_C) * nu + k

    def retino_coverage(self):
        """Distinct pixels (retino) / groups (group) read by alive input-wired HNs."""
        A = np.flatnonzero(self.alive & (self.pos[:, 1] < self.cfg.in_cols))
        nu = self.din // self.cfg.in_C
        nz = self.wu[A] != 0
        unit = (lambda j: j // self.cfg.in_C) if self.cfg.in_layout == "group" else (lambda j: j % nu)
        return len({int(unit(np.flatnonzero(r)[0])) for r in nz if r.any()})

    def input_active_frac(self, U):
        """Fraction of (step, alive input HN) pairs with a nonzero input on the HN's own channels
        over the input stream U (T, din) (logging only)."""
        A = np.flatnonzero(self.alive & self.inp(np.arange(self.cap)))
        if not len(A):
            return 0.0
        M = (self.wu[A] != 0).astype(float)
        return float(((np.asarray(U) != 0).astype(float) @ M.T > 0).mean())

    def _box(self, i):
        c = self.cfg
        y, xx = self.pos[i]
        y0, y1 = max(0, y - c.R), min(c.H, y + c.R + 1)
        x0, x1 = max(0, xx - c.R), min(c.W, xx + c.R + 1)
        return self.occ[y0:y1, x0:x1], y0, x0

    def wsum(self, i):
        if self.vec:
            return np.abs(self.w[i]).sum() + np.abs(self.wu[i]).sum()
        return np.abs(self.w[i]).sum() + abs(self.wu[i])

    def inp(self, ids):
        """Input-wired mask of HNs ids: w_u != 0 (in_vec: any input synapse left)."""
        return (self.wu[ids] != 0).any(1) if self.vec else self.wu[ids] != 0

    def _drive(self, A, u):
        """Input drive of HNs A: w_u * u_ch (scalar) or w_u . u (in_vec; counted here)."""
        if self.vec:
            self.cnt["fwd"] += 2 * int((self.wu[A] != 0).sum())
            if self.ig:                                     # drive-type input synapses only
                return np.where(self.gtu[A] == 1, 0.0, self.wu[A]) @ np.atleast_1d(u)
            return self.wu[A] @ np.atleast_1d(u)
        return self.wu[A] * (u if self.din == 1 else u[self.ch[A]])

    def _budget(self, i, old, new):
        """Budget rule for one weight of HN i going old -> new. Returns (value, ok)."""
        C = self.cfg.w_budget
        inc = abs(new) - abs(old)
        if C <= 0 or inc <= 0:
            return new, True
        room = C - self.wsum(i)
        if room <= 1e-12:
            return old, False
        if inc > room:
            new = np.sign(new) * (abs(old) + room)
        return new, True

    @property
    def N(self):
        return int(self.alive.sum())

    def edges(self):
        return int((self.src[self.alive] < self.cap).sum())

    # ---------------------------------------------------------------- dynamics
    def step(self, u, reset=False):
        if self.cfg.signal == "field":
            self._field_step()
        if self.nm:
            return self._step_nm(u)
        if self.sc_on:
            return self._step_kept(u)
        A = np.flatnonzero(self.alive)
        D = self.cfg.delay
        if D > 0:                                           # x_src(t - d) from the ring buffer
            s = (self.w[A] * self.xbuf[(self.t - self.d[A]) % D, self.src[A]]).sum(1)
        elif self.cfg.stf:
            xs = self.x[self.src[A]]
            s = (self.w[A] * self._stf_u(A, xs, reset) * xs).sum(1)
        elif self.cfg.gate_syn or self.mi:                  # gated / MI input, see _gated
            du = self._drive(A, u)
            s = self._gated(A, self.w[A] * self._pre(A), du, u) - du
        else:
            s = (self.w[A] * self._pre(A)).sum(1)
        if self.cfg.obs_ema:
            self._step_ema(A, s, u)
            return
        if not (self.cfg.gate_syn or self.mi):
            du = self._drive(A, u)
        if self.tk and not self.frozen_flag:
            TK.on_step(self, A, s + du, u)
        if self.cell:
            self.cx[A], self.x[A] = self.cell[0](self.cx[A], s + self.b[A] + du, self.a[A])
            self.cnt["fwd"] += (self.cell[1] - 8) * len(A)
            self.cnt["fwd_hn"] += (self.cell[1] - 8) * len(A)
        else:
            self.x[A] = (1 - self.a[A]) * self.x[A] + self.a[A] * np.tanh(s + self.b[A] + du)
        if self.tc:                                         # slow trace: c += r (x - c)
            self.cv[A] += self.rr[A] * (self.x[A] - self.cv[A])
            self.cnt["fwd"] += 3 * len(A)
            self.cnt["fwd_tc"] += 3 * len(A)
        if D > 0:
            self.xbuf[self.t % D, A] = self.x[A]
            self.cnt["fwd"] += len(A)                       # buffer writes
        E = int((self.src[A] < self.cap).sum())
        self.cnt["fwd"] += 2 * E + 8 * len(A)
        if self.tk:                                         # sparse pairs instead of the dense history
            if not self.frozen_flag:
                TK.after_step(self, A, u)
        else:
            k = self.t % self.cfg.WIN
            self.hist[A, k] = self.x[A]
            self.uhist[k] = u
            self.cnt["obs"] += len(A) + self.din            # history writes
        self.t += 1

    sc_on, sc, mg = False, None, None                       # see keep_arrays

    def keep_arrays(self, on):
        """Speed only, same numbers: between two policy calls nothing but the states changes, so step() may reuse the gathered weight /
        source / input arrays. Only the loops that see every policy call (develop, closed.live) switch this on, and call
        keep_arrays(True) again after each one; anything else steps the plain way. Plain neurons only."""
        c = self.cfg
        self.sc = self.mg = None
        self.sc_on = bool(on and STEP_KEEP and self.vec and not (self.nm or c.delay > 0 or c.stf or c.gate_syn or self.mi or c.obs_ema
                                                                 or self.tc or self.ig))

    def _step_kept(self, u):
        """step() for a plain net with the arrays kept since the last policy call."""
        if self.sc is None:
            A = np.flatnonzero(self.alive)
            wu, a = self.wu[A], self.a[A]
            self.sc = (A, self.src[A], self.w[A], wu, 1 - a, a, self.b[A],
                       2 * int((wu != 0).sum()), 2 * int((self.src[A] < self.cap).sum()) + 8 * len(A))
        A, src, w, wu, a1, a, b, fl_in, fl = self.sc
        s = (w * self.x[src]).sum(1)
        self.cnt["fwd"] += fl_in
        du = wu @ np.atleast_1d(u)
        if self.tk and not self.frozen_flag:
            TK.on_step(self, A, s + du, u)
        if self.cell:
            self.cx[A], self.x[A] = self.cell[0](self.cx[A], s + b + du, a)
            fl += (self.cell[1] - 8) * len(A)
            self.cnt["fwd_hn"] += (self.cell[1] - 8) * len(A)
        else:
            self.x[A] = a1 * self.x[A] + a * np.tanh(s + b + du)
        self.cnt["fwd"] += fl
        if self.tk:
            if not self.frozen_flag:
                TK.after_step(self, A, u)
        else:
            k = self.t % self.cfg.WIN
            self.hist[A, k] = self.x[A]
            self.uhist[k] = u
            self.cnt["obs"] += len(A) + self.din
        self.t += 1

    def _nm_core(self, XA, wx, tag1, g, du, gin, b, a, rr):
        """EVOLVED NEURON forward of n HNs (game rule; the same code in development and frozen):
        wx (n, FI) = w * message(pre), message = pre state channels @ gv; drive synapses with the
        policy's tag 1 feed channel k-1, the rest channel 0 (gating synapses g always channel 0);
        I_0 = (drive_0 [* gates]) + b + du, I_{k-1} += tagged drive; Z = I Ain + X Arec +
        (X U1) * (I U2) + cb; X += ac (tanh Z - X), ac_0 = leak a, ac_c = clip(lam_c r, 0, 1) (r: the
        policy's per-HN rate). Returns (new X, flops)."""
        P, k = self.nmp, self.cfg.nm_k
        n = len(XA)
        t1 = tag1 & ~g if k > 1 else np.zeros(wx.shape, bool)
        w0 = np.where(t1, 0.0, wx)
        drive = np.where(g, 0.0, w0).sum(1) + du
        fl = 0
        if self.cfg.gate_syn:
            gate = np.prod(np.where(g, 1 / (1 + np.exp(-w0)), 1.0), 1)
            fl += 5 * int(g.sum())
            if gin is not None:
                gate = gate * gin
            drive = drive * gate
        I = np.zeros((n, k))
        I[:, 0] = drive + b
        if k > 1:
            I[:, k - 1] += np.where(t1, wx, 0.0).sum(1)
        Z = I @ P["Ain"] + XA @ P["Arec"] + (XA @ P["U1"]) * (I @ P["U2"]) + P["cb"]
        ac = np.empty((n, k))
        ac[:, 0] = a
        if k > 1:
            ac[:, 1:] = np.clip(P["lam"][1:] * rr[:, None], 0.0, 1.0)
        fl += n * (8 * k * k + 2 * k + 12 * k)              # 4 matmuls, product, adds, tanh 8, leak 4
        return (1 - ac) * XA + ac * NM_ACTS[self.cfg.nm_act](Z), fl

    def _step_nm(self, u):
        """Development step of the EVOLVED NEURON game (see _nm_core). No net writes."""
        A = np.flatnonzero(self.alive)
        c, k = self.cfg, self.cfg.nm_k
        msg = self.X[:, :k] @ self.nmp["gv"]                # X[cap] = 0 -> empty slot reads 0
        wx = self.w[A] * msg[self.src[A]]
        g = (self.gt[A] == 1) if c.gate_syn else np.zeros(wx.shape, bool)
        du = self._drive(A, u)
        gin = None
        if self.ig:
            gi = (self.gtu[A] == 1) & (self.wu[A] != 0)
            if gi.any():
                gin = np.prod(np.where(gi, 1 / (1 + np.exp(-self.wu[A] * np.atleast_1d(u))), 1.0), 1)
                self.cnt["fwd"] += 5 * int(gi.sum())
        Xn, fl = self._nm_core(self.X[A, :k], wx, self.tct[A] == 1, g, du, gin, self.b[A], self.a[A],
                               self.rr[A])
        self.X[A, :k] = Xn
        self.x[A] = Xn[:, 0]
        kk = self.t % c.WIN
        self.hist[A, kk] = self.x[A]
        self.uhist[kk] = u
        E = int((self.src[A] < self.cap).sum())
        self.cnt["fwd"] += 2 * E + 8 * len(A) + fl + 2 * k * (len(A) + 1)  # nm messages over alive HNs (audit)
        self.cnt["obs"] += len(A) + self.din
        self.t += 1

    def _frozen_nm(self, A):
        """Frozen EVOLVED NEURON net: states_fn(u) -> (T, n k) all state channels (readout reads
        every channel), fwd flops / step."""
        c, k = self.cfg, self.cfg.nm_k
        n = len(A)
        idx = np.full(self.cap + 1, n)
        idx[A] = np.arange(n)
        S = idx[self.src[A]]                                # n = empty slot (reads 0)
        W, tag1 = self.w[A].copy(), self.tct[A] == 1
        g = (self.gt[A] == 1) if c.gate_syn else np.zeros(W.shape, bool)
        b, a, rr = self.b[A].copy(), self.a[A].copy(), self.rr[A].copy()
        WuT, fin = self._frozen_in(A)
        gin_f = self._frozen_gin(A)
        E = int((self.src[A] < self.cap).sum())

        def states_fn(u):
            U = np.asarray(u, np.float64).reshape(len(u), -1)
            Xs = np.zeros((n + 1, k))
            out = np.empty((len(U), n * k))
            for t in range(len(U)):
                msg = Xs @ self.nmp["gv"]
                du = U[t] @ WuT if WuT is not None else self.wu[A] * U[t, self.ch[A]]
                gin = gin_f(U[t]) if gin_f is not None else None
                Xn, _ = self._nm_core(Xs[:n], W * msg[S], tag1, g, du, gin, b, a, rr)
                Xs[:n] = Xn
                out[t] = Xn.ravel()
            return out
        _, fl = self._nm_core(np.zeros((n, k)), np.zeros(W.shape), tag1, g, np.zeros(n), None, b, a, rr)
        return states_fn, 2 * E + 8 * n + fin + fl + 2 * k * (n + 1)

    def _pre(self, A):
        """Presynaptic values of HNs A's in-slots (n, FI): x_src, or c_src on c-tagged synapses
        (--twocomp; 1 flop per c-tagged synapse, counted in fwd)."""
        xs = self.x[self.src[A]]
        if self.tc:
            m = self.tct[A] == 1
            nc = int(m.sum())
            if nc:
                xs = np.where(m, self.cv[self.src[A]], xs)
                self.cnt["fwd"] += nc
                self.cnt["fwd_tc"] += nc
        return xs

    def _gated(self, A, wx, du, u=None):
        """Summed input of each HN with gating synapses: (sum_drive w x + w_u u) *
        prod_gate sigmoid(w x) [* prod_gate_in sigmoid(w_c u_c) with --in-gate]. du = input drive
        (drive-type input synapses). Returns it (bias added by the caller)."""
        g = self.gt[A] == 1 if self.cfg.gate_syn else np.zeros(wx.shape, bool)
        drive = np.where(g, 0.0, wx).sum(1) + du
        if self.mi:                                         # --mi: s = a + b + g a b (drive syns)
            fill = self.src[A] < self.cap
            bs = np.where((self.tg[A] == 1) & ~g & fill, wx, 0.0).sum(1)
            dB = (self.gtu[A] == 0) if self.ig else True
            bs = bs + np.where((self.tgu[A] == 1) & dB, self.wu[A], 0.0) @ np.atleast_1d(u)
            drive = drive + self.gm[A] * (drive - bs) * bs  # products counted in _drive / 2E
            self.cnt["fwd"] += 3 * len(A)                   # a+b, a*b, *g (+ add) - 1 saved add
        if not self.cfg.gate_syn:
            return drive
        gate = np.prod(np.where(g, 1 / (1 + np.exp(-wx)), 1.0), 1)
        Eg = int(g.sum())
        self.cnt["fwd"] += 5 * Eg                           # sigmoid 4 + product 1 per gate syn
        if self.ig:                                         # gate-type input synapses
            gi = (self.gtu[A] == 1) & (self.wu[A] != 0)
            if gi.any():
                wuu = self.wu[A] * np.atleast_1d(u)         # products counted in _drive
                gate = gate * np.prod(np.where(gi, 1 / (1 + np.exp(-wuu)), 1.0), 1)
                self.cnt["fwd"] += 5 * int(gi.sum())
        return drive * gate

    def _stf_u(self, A, xs, reset):
        """Facilitation (fixed Tsodyks-Markram-style rule, presynaptic only):
        u <- clip(u + (U - u)/tau_f + U (1 - u) |x_pre|, 0, 1); u = U at episode start."""
        if reset:
            self.uf[A] = self.Uf[A]
        U, uo = self.Uf[A], self.uf[A]
        un = np.clip(uo + (U - uo) / self.tf[A] + U * (1 - uo) * np.abs(xs), 0.0, 1.0)
        self.uf[A] = un
        E = int((self.src[A] < self.cap).sum())
        self.cnt["fwd_stf"] += 10 * E                        # u update 9 + w*u 1 per synapse
        self.cnt["fwd"] += 10 * E
        return un

    def _step_ema(self, A, s, u):
        """step() tail for --obs-ema: same neuron update, then O(1) EMA stats (counted)."""
        c = self.cfg
        D = c.delay
        xo = self.x[A]
        xn = (1 - self.a[A]) * xo + self.a[A] * np.tanh(s + self.b[A] + self.wu[A] * u)
        self.x[A] = xn
        if D > 0:
            self.xbuf[self.t % D, A] = xn
            self.cnt["fwd"] += len(A)
        E = int((self.src[A] < self.cap).sum())
        self.cnt["fwd"] += 2 * E + 8 * len(A)
        if self.t % c.ema_stride == 0:
            bt = self.beta
            self.em[A] += bt * (xn - self.em[A])                     # 3
            self.eq[A] += bt * (xn * xn - self.eq[A])                # 4
            self.ec1[A] += bt * (xn * xo - self.ec1[A])              # 4
            inp = self.wu[A] != 0.0                                  # 1
            Ai, xi = A[inp], xn[inp]
            self.exu[Ai] += bt * (xi * u - self.exu[Ai])             # 4
            self.exu1[Ai] += bt * (xi * self.u_prev - self.exu1[Ai])  # 4
            self.emu += bt * (u - self.emu)
            self.equ += bt * (u * u - self.equ)
            self.cnt["obs"] += 12 * len(A) + 8 * len(Ai) + 7
        self.u_prev = u
        self.t += 1

    def _observe_ema(self, ids, want_syn=True):
        """observe() for --obs-ema: same obs layout, stats from the running EMAs."""
        c = self.cfg
        o = np.zeros((len(ids), obs_dim_for(c)))
        bud = c.w_budget > 0
        nsf = 7 + int(bud) + int(c.delay > 0)
        fl = 0
        m = self.em[ids]
        var = np.maximum(self.eq[ids] - m * m, 0.0)
        sd = np.sqrt(var) + 1e-8
        z = np.clip((self.x[ids] - m) / sd, -3, 3)                  # current std. deviation
        o[:, 0], o[:, 1] = m, sd
        o[:, 2] = np.clip((self.ec1[ids] - m * m) / (sd * sd), -1, 1)  # lag-1 autocorr (approx.)
        fl += len(ids) * 18                                          # o[:, 3] (lag-L) = 0
        mu = self.emu
        sdu = np.sqrt(max(self.equ - mu * mu, 0.0)) + 1e-8
        fl += 5
        syn = bool(c.syn_head) and want_syn
        S = []
        sfl = 0
        for r, i in enumerate(ids):
            fill = self.src[i] < self.cap
            nf = int(fill.sum())
            if nf:
                sr_all = self.src[i, fill]
                ms = self.em[sr_all]
                sds = np.sqrt(np.maximum(self.eq[sr_all] - ms * ms, 0.0)) + 1e-8
                crs = z[r] * np.clip((self.x[sr_all] - ms) / sds, -3, 3) / 9   # 1-sample proxy
                cr = np.abs(crs)
                o[r, 4], o[r, 5] = cr.mean(), cr.max()
                fl += nf * 14 + 2
                if syn:
                    sl = np.flatnonzero(fill)
                    sr = sr_all
                    f = np.empty((nf, nsf))
                    f[:, 0] = self.w[i, sl]
                    f[:, 1] = crs
                    f[:, 2] = 0.0                                    # lag-1 syn corr dropped
                    f[:, 3], f[:, 4] = ms, sds
                    f[:, 5] = np.minimum(self.fo[sr] / c.FI, 2.0)
                    f[:, 6] = 0.0
                    if bud:
                        f[:, 7] = 1 - self.wsum(i) / c.w_budget
                    if c.delay > 0:
                        f[:, -1] = self.d[i, sl] / c.delay
                        sfl += nf
                    S.append((np.full(nf, r), sl, sr, f))
                    sfl += nf * (2 + int(bud))
            if self.wu[i] != 0.0:
                o[r, 6] = np.clip((self.exu[i] - m[r] * mu) / (sd[r] * sdu), -1, 1)
                o[r, 7] = 1.0
                fl += 7
                if syn:
                    lag = np.clip((self.exu1[i] - m[r] * mu) / (sd[r] * sdu), -1, 1)
                    f = np.array([[self.wu[i], o[r, 6], lag, mu, sdu, 0.0, 1.0]
                                  + ([1 - self.wsum(i) / c.w_budget] if bud else [])
                                  + ([0.0] if c.delay > 0 else [])])
                    S.append((np.array([r]), np.array([c.FI]), np.array([-1]), f))
                    sfl += 5 + int(bud)
            box = self._box(i)[0]
            o[r, 11] = (box >= 0).sum() / (2 * c.R + 1) ** 2
            fl += box.size + 30
            o[r, 8] = nf / c.FI
            o[r, 10] = np.abs(self.w[i]).sum() / c.FI
        o[:, 9] = np.minimum(self.fo[ids] / c.FI, 2.0)
        o[:, 12] = self.a[ids]
        o[:, 13] = (self.t - self.birth[ids]) / c.T_d
        o[:, 14] = self.b[ids]
        o[:, 15] = self.wu[ids]
        fl += len(ids) * 10
        if bud:
            o[:, 16] = [1 - self.wsum(i) / c.w_budget for i in ids]
            fl += len(ids) * (c.FI + 4)
        if c.birth_order:
            o[:, -4:] = depth_code(self.depth[ids])
            fl += len(ids) * 4 * 20                         # 2 divides + 4 trig (~20 each)
        if syn:
            self._syn = (tuple(np.concatenate(z_) for z_ in zip(*S)) if S else None, sfl)
        return o, fl

    def observe(self, ids, want_syn=True):
        """Local obs over the last WIN steps (own trace, own in-slot sources' traces, u only if
        input-wired). Returns (obs (n, OBS_DIM), flops)."""
        if self.cfg.obs_ema:
            return self._observe_ema(ids, want_syn)
        c, W = self.cfg, self.cfg.WIN
        o = np.zeros((len(ids), obs_dim_for(c)))
        bud = c.w_budget > 0
        nsf = 7 + int(bud) + int(c.delay > 0) + 2 * int(c.stf > 0) + int(c.gate_syn > 0)
        fl = 0
        h = self.hist[ids]                                  # (n, W) ring order irrelevant for
        k = self.t % W                                      # mean/var/corr; lags need order
        order = (np.arange(W) + k) % W
        h = h[:, order]
        uh = self.uhist[order]
        m, sd = h.mean(1), h.std(1) + 1e-8
        hc = (h - m[:, None]) / sd[:, None]
        o[:, 0], o[:, 1] = m, sd
        o[:, 2] = (hc[:, 1:] * hc[:, :-1]).mean(1)
        L = min(10, W - 1)
        o[:, 3] = (hc[:, L:] * hc[:, :-L]).mean(1)
        # own trace: mean W, sd 3W+1, standardize 2W, lag-1 2(W-1), lag-L 2(W-L), 4 stores
        fl += len(ids) * (8 * W + 1 + 2 * (W - 1) + 2 * (W - L) + 4)
        syn = bool(c.syn_head) and want_syn
        S = []                                              # (row, slot, src, feat) per synapse
        sfl = 0
        for r, i in enumerate(ids):
            fill = self.src[i] < self.cap
            nf = int(fill.sum())
            if nf:
                hs = self.hist[self.src[i, fill]][:, order]
                hm, hsd = hs.mean(1, keepdims=True), hs.std(1, keepdims=True) + 1e-8
                hsc = (hs - hm) / hsd
                crs = (hsc * hc[r]).mean(1)
                cr = np.abs(crs)
                o[r, 4], o[r, 5] = cr.mean(), cr.max()
                # per source: mean W, sd 3W+1, standardize 2W, corr 2W, abs 1; mean+max 2nf
                fl += nf * (8 * W + 2) + 2 * nf
                if syn:                                     # reuses hsc / crs / hm / hsd
                    sl = np.flatnonzero(fill)
                    sr = self.src[i, sl]
                    f = np.empty((nf, nsf))
                    f[:, 0] = self.w[i, sl]
                    f[:, 1] = crs
                    f[:, 2] = (hsc[:, :-1] * hc[r, 1:]).mean(1)      # src(t-1) vs x_i(t)
                    f[:, 3], f[:, 4] = hm[:, 0], hsd[:, 0]
                    f[:, 5] = np.minimum(self.fo[sr] / c.FI, 2.0)
                    f[:, 6] = 0.0
                    if bud:
                        f[:, 7] = 1 - self.wsum(i) / c.w_budget
                    if c.delay > 0:                         # own delay (synapse state)
                        f[:, -1] = self.d[i, sl] / c.delay
                        sfl += nf
                    if c.stf:                               # own U, tau_f (synapse state)
                        f[:, -2] = self.Uf[i, sl]
                        f[:, -1] = self.tf[i, sl] / c.stf_tau_max
                        sfl += nf
                    if c.gate_syn:                          # own type (synapse state)
                        f[:, -1] = self.gt[i, sl]
                        sfl += nf
                    if self.mi:                             # own branch tag (last column)
                        f = np.hstack([f, self.tg[i, sl][:, None].astype(float)])
                        sfl += nf
                    if self.tc:                             # own x/c tag (last column)
                        f = np.hstack([f, self.tct[i, sl][:, None].astype(float)])
                        sfl += nf
                    S.append((np.full(nf, r), sl, sr, f))
                    sfl += nf * (2 * (W - 1) + 3 + int(bud))   # lag-1 corr, fo/FI, budget
            if self.vec:
                fl, sfl = self._obs_invec(r, i, uh, hc, o, S, syn, nsf, fl, sfl)
            elif self.wu[i] != 0.0:
                uhi = uh if self.din == 1 else uh[:, self.ch[i]]
                uc = (uhi - uhi.mean()) / (uhi.std() + 1e-8)
                o[r, 6] = (uc * hc[r]).mean()
                o[r, 7] = 1.0
                fl += 8 * W + 2
                if syn:
                    f = np.array([[self.wu[i], o[r, 6], (uc[:-1] * hc[r, 1:]).mean(), uhi.mean(),
                                   uhi.std(), 0.0, 1.0] + ([1 - self.wsum(i) / c.w_budget]
                                                          if bud else [])
                                  + ([0.0] if c.delay > 0 else [])
                                  + ([1.0, 1.0 / c.stf_tau_max] if c.stf else [])
                                  + ([0.0] if c.gate_syn else [])
                                  + ([0.0] if self.tc else [])])  # --twocomp: input has no tag
                    S.append((np.array([r]), np.array([c.FI]), np.array([-1]), f))
                    sfl += 2 * (W - 1) + 1 + int(bud)
            box = self._box(i)[0]
            o[r, 11] = (box >= 0).sum() / (2 * c.R + 1) ** 2
            fl += box.size + 30
            o[r, 8] = nf / c.FI
            o[r, 10] = np.abs(self.w[i]).sum() / c.FI
        o[:, 9] = np.minimum(self.fo[ids] / c.FI, 2.0)
        o[:, 12] = self.a[ids]
        o[:, 13] = (self.t - self.birth[ids]) / c.T_d
        o[:, 14] = self.b[ids]
        if self.vec:                                        # per-HN summary sum |w_u|
            o[:, 15] = np.abs(self.wu[ids]).sum(1)
            fl += (len(ids) * 2 * self.din if self.cfg.in_layout == "full"
                   else 2 * int((self.wu[ids] != 0).sum()))         # retino / group: own synapses
        else:
            o[:, 15] = self.wu[ids]
        fl += len(ids) * 10
        if bud:
            o[:, 16] = [1 - self.wsum(i) / c.w_budget for i in ids]
            fl += len(ids) * (c.FI + 4 + (self.din if self.vec else 0))
        if c.birth_order:
            o[:, -4:] = depth_code(self.depth[ids])
            fl += len(ids) * 4 * 20                         # 2 divides + 4 trig (~20 each)
        if syn:
            self._syn = (tuple(np.concatenate(z) for z in zip(*S)) if S else None, sfl)
        return o, fl

    def _obs_invec(self, r, i, uh, hc, o, S, syn, nsf, fl, sfl):
        """observe() for the input synapses of HN i (--in-vec): per nonzero channel c the same
        stats as the scalar w_u slot (corr of x_i with u_c, lag-1 corr, u_c mean / sd); HN obs
        o[6] = sum_c w_c corr_c / sum_c |w_c|, o[7] = 1. Returns updated (fl, sfl)."""
        c, W = self.cfg, self.cfg.WIN
        chs = np.flatnonzero(self.wu[i] != 0.0)
        nc = len(chs)
        if nc == 0:
            return fl, sfl
        U = uh.reshape(W, -1)[:, chs]                       # (W, nc), time order
        um, us = U.mean(0), U.std(0)
        uc = (U - um) / (us + 1e-8)
        crc = (uc * hc[r][:, None]).mean(0)
        wv = self.wu[i, chs]
        o[r, 6] = (wv * crc).sum() / np.abs(wv).sum()
        o[r, 7] = 1.0
        fl += nc * (8 * W + 2) + 4 * nc + 1                 # per channel as scalar + weighting
        if syn:
            bud = c.w_budget > 0
            f = np.zeros((nc, nsf))
            f[:, 0], f[:, 1] = wv, crc
            f[:, 2] = (uc[:-1] * hc[r, 1:][:, None]).mean(0)   # u_c(t-1) vs x_i(t)
            f[:, 3], f[:, 4] = um, us
            f[:, 6] = 1.0                                   # is_u
            if bud:
                f[:, 7] = 1 - self.wsum(i) / c.w_budget
            if c.stf:                                       # input synapses: no facilitation
                f[:, -2], f[:, -1] = 1.0, 1.0 / c.stf_tau_max
            if self.ig:                                     # own type (synapse state)
                f[:, -1] = self.gtu[i, chs]
                sfl += nc
            if self.mi:                                     # own branch tag (last column)
                f = np.hstack([f, self.tgu[i, chs][:, None].astype(float)])
                sfl += nc
            if self.tc:                                     # input synapses read u: tag column 0
                f = np.hstack([f, np.zeros((nc, 1))])
            S.append((np.full(nc, r), c.FI + chs, np.full(nc, -1), f))
            sfl += nc * (2 * (W - 1) + 1 + int(bud))
        return fl, sfl

    def gate_features(self, ids):
        """Lazy local gate features (n, 6) and their flops: mean, sd, lag-1 autocorr of the own
        trace over the last gate_win steps (EMA stats with --obs-ema), input corr (input-wired
        only), budget room (0 without budget), age."""
        c = self.cfg
        f = np.zeros((len(ids), 6))
        inp = self.inp(ids)
        ni = int(inp.sum())
        if c.obs_ema:
            m = self.em[ids]
            sd = np.sqrt(np.maximum(self.eq[ids] - m * m, 0.0)) + 1e-8
            f[:, 0], f[:, 1] = m, sd
            f[:, 2] = np.clip((self.ec1[ids] - m * m) / (sd * sd), -1, 1)
            fl = 13 * len(ids)
            if ni:
                mu = self.emu
                sdu = np.sqrt(max(self.equ - mu * mu, 0.0)) + 1e-8
                f[inp, 3] = np.clip((self.exu[ids[inp]] - m[inp] * mu) / (sd[inp] * sdu), -1, 1)
                fl += 5 + 7 * ni
        else:
            W, Wg = c.WIN, min(c.gate_win, c.WIN)
            order = (np.arange(W) + self.t % W) % W
            h = self.hist[ids][:, order[-Wg:]]
            m, sd = h.mean(1), h.std(1) + 1e-8
            hc = (h - m[:, None]) / sd[:, None]
            f[:, 0], f[:, 1] = m, sd
            f[:, 2] = (hc[:, 1:] * hc[:, :-1]).mean(1)
            fl = len(ids) * (8 * Wg + 2 * (Wg - 1) + 2)
            if ni:
                uh = self.uhist[order[-Wg:]]
                if self.din == 1:
                    uc = (uh - uh.mean()) / (uh.std() + 1e-8)
                    f[inp, 3] = (hc[inp] * uc).mean(1)
                    fl += 6 * Wg + 1 + ni * (2 * Wg)
                elif self.vec:                              # sum_c w_c corr_c / sum |w_c|
                    U = uh.reshape(Wg, -1)
                    uc = (U - U.mean(0)) / (U.std(0) + 1e-8)  # (Wg, din)
                    wv = self.wu[ids[inp]]
                    C = (hc[inp] @ uc) / Wg                 # (ni, din)
                    f[inp, 3] = (wv * C).sum(1) / np.abs(wv).sum(1)
                    nz = int((wv != 0).sum())               # per HN, per own synapse
                    fl += nz * (6 * Wg + 1 + 2 * Wg) + 4 * nz + ni
                else:                                       # own channel of each input HN
                    uh = uh[:, self.ch[ids[inp]]]           # (Wg, ni)
                    uc = (uh - uh.mean(0)) / (uh.std(0) + 1e-8)
                    f[inp, 3] = (hc[inp] * uc.T).mean(1)
                    fl += ni * (6 * Wg + 1 + 2 * Wg)
        if c.w_budget > 0:
            f[:, 4] = [1 - self.wsum(i) / c.w_budget for i in ids]
            fl += len(ids) * (c.FI + 4 + (self.din if self.vec else 0))
        f[:, 5] = (self.t - self.birth[ids]) / c.T_d
        fl += 2 * len(ids)
        return f, fl

    def apply_op(self, i, op, slot, amt, cnt, t, typ=0, tagp=0.0, gv=0.0, offer=None, rv=None):
        """The only writer of structure / parameters (policy decision of HN i). --offer: the HN's
        accepted offers are written first (_apply_offer), and WIRE is played as NOOP."""
        assert not self.frozen_flag, "write after freeze"
        c = self.cfg
        ok = True
        if self.offer:
            if offer is not None:
                self._apply_offer(i, offer, t, typ)
            if op == WIRE:
                self.cnt["offer_wire_noop"] += 1
                op = NOOP
        if op == DIVIDE:
            box, y0, x0 = self._box(i)
            fy, fx = np.nonzero(box < 0)
            if len(fy) == 0 or self.N >= self.cap:
                ok = False
            else:
                j = int(self._u(t, i, 1)[0] * len(fy))
                if c.birth != "box":                    # placement preset (game rule)
                    d = np.maximum(np.abs(y0 + fy - self.pos[i, 0]), np.abs(x0 + fx - self.pos[i, 1]))
                    o = np.lexsort((self._u(t, 20_000_000 + i, len(fy)), d))   # by distance, ties random
                    j = int(o[0] if c.birth == "near" else o[-1] if c.birth == "far"
                            else o[min(int((amt + 1) / 2 * len(o)), len(o) - 1)])  # amount: policy's pick
                    self.cnt["obs"] += 4 * len(fy) + 12 * len(fy)
                k = self._new(y0 + fy[j], x0 + fx[j], t)
                self.depth[k] = self.depth[i] + 1           # lineage counter (obs only)
                self.parent[k] = i
        elif op == WIRE and c.sel_stab:
            ok = self._wire_sel(i, amt, cnt, t, typ, tagp)
        elif op == WIRE:
            free = np.flatnonzero(self.src[i] == self.cap)
            box = self._box(i)[0]
            cand = box[box >= 0]
            cand = cand[(cand != i) & ~np.isin(cand, self.src[i])]
            n = min(1 + int((cnt + 1) / 2 * 7.999), len(free), len(cand))
            if n <= 0:
                ok = False
            else:
                pick = cand[np.argsort(self._u(t, i, len(cand)))[:n]]
                self.src[i, free[:n]] = pick
                if c.delay > 0:
                    self.d[i, free[:n]] = 1                 # new synapse: d = 1 (fixed)
                if c.stf:                                   # new synapse: U = tau_f = u = 1
                    self.Uf[i, free[:n]] = self.tf[i, free[:n]] = self.uf[i, free[:n]] = 1.0
                if c.gate_syn:                              # type bit chosen by the op head
                    self.gt[i, free[:n]] = typ
                    self.cnt["n_gate_syn_wired"] += n * typ
                if self.mi:
                    self._mi_wire_tags(i, free[:n], tagp, t)
                if self.tc:
                    self._tc_wire_tags(i, free[:n], tagp, t)
                for f in free[:n]:                          # budget clip in slot order
                    self.w[i, f] = self._budget(i, 0.0, c.W_WIRE * amt)[0] \
                        if c.w_budget > 0 else c.W_WIRE * amt
                np.add.at(self.fo, pick, 1)
        elif op == CUT:
            if slot < c.FI and self.src[i, slot] < self.cap:
                self.fo[self.src[i, slot]] -= 1
                self.src[i, slot] = self.cap
                self.w[i, slot] = 0.0
                if c.stf:
                    self.Uf[i, slot] = self.tf[i, slot] = self.uf[i, slot] = 1.0
                if c.gate_syn:
                    self.gt[i, slot] = 0
                if self.mi:
                    self.tg[i, slot] = 0
                if self.tc:
                    self.tct[i, slot] = 0
            else:
                ok = False
        elif op == EDIT_W:
            if slot < c.FI and self.src[i, slot] < self.cap:
                nw, ok = self._budget(i, self.w[i, slot],
                                      np.clip(self.w[i, slot] + c.DW * amt, -c.WMAX, c.WMAX))
                self.w[i, slot] = nw
            elif slot == c.FI and not self.vec and self.wu[i] != 0.0:  # in_vec: syn head only
                nw, ok = self._budget(i, self.wu[i],
                                      np.clip(self.wu[i] + c.DW * amt, -c.WMAX, c.WMAX))
                if nw != 0.0:
                    self.wu[i] = nw
            else:
                ok = False
        elif op == SET_BIAS:
            self.b[i] = amt
            if self.mi:                                     # g: the policy's z_g output
                self.gm[i] = float(np.clip(gv, -2.0, 2.0))
                self.cnt["mi_gset"] += 1
            if self.tc and rv is not None:                  # r: the policy's z_r output
                self.rr[i] = float(np.clip(rv, 0.005, 0.5))
                self.cnt["tc_rset"] += 1
        elif op == SET_LEAK:
            self.a[i] = 0.05 + 0.475 * (amt + 1)
        elif op == DIE:
            col = self.pos[i, 1]
            if self.N <= 1 or (c.protect_io and (col < c.in_cols or (c.n_seed_out > 0 and col >= c.W - c.out_cols))):
                ok = False
            else:
                fill = self.src[i] < self.cap
                np.add.at(self.fo, self.src[i, fill], -1)
                hit = np.nonzero(self.src == i) if self.fo[i] else NO_HIT       # fan-out 0: no synapse to search for
                if self.tk:                                 # fan-out updates of own sources and of i
                    TK._charge(self, int(fill.sum()) + len(hit[0]), "tk_store")
                if self.lk:
                    for q, f in zip(*hit):
                        LK.changed(self, q, False, self.w[q, f], None)
                self.src[hit] = self.cap
                self.w[hit] = 0.0
                if c.delay > 0:
                    self.d[hit] = 1
                    self.d[i] = 1
                    self.xbuf[:, i] = 0.0
                if c.stf:
                    self.Uf[hit] = self.tf[hit] = self.uf[hit] = 1.0
                    self.Uf[i] = self.tf[i] = self.uf[i] = 1.0
                if c.gate_syn:
                    self.gt[hit] = 0
                    self.gt[i] = 0
                if self.ig:
                    self.gtu[i] = 0
                if self.mi:                                 # cut synapses and own tags -> A
                    self.tg[hit] = 0
                    self.tg[i] = 0
                    self.tgu[i] = 0
                    self.gm[i] = 0.0
                if self.tc:                                 # cut synapses and own tags -> x
                    from .policy import TC_R0
                    self.tct[hit] = 0
                    self.tct[i] = 0
                    self.cv[i] = 0.0
                    self.rr[i] = TC_R0
                self.alive[i] = False
                self.parent[self.parent == i] = -1          # id may be reused by a newborn
                self.occ[tuple(self.pos[i])] = -1
                self.pos[i] = -1
                self.x[i] = 0.0
                if self.cell:
                    self.cx[i] = 0.0
                if self.nm:
                    self.X[i] = 0.0
                self.next_call[i] = 1 << 60
                self.src[i] = self.cap
                self.w[i] = 0.0
                self.wu[i] = 0.0
        self.cnt["ops"][op] += 1
        self.cnt["fail"] += int(not ok)
        return ok

    def _mi_wire_tags(self, i, slots, tagp, t):
        """--mi (only from apply_op WIRE): each new synapse of HN i gets tag B with the policy's
        probability tagp (op head), own counted per-synapse CRN uniform (TAG_KEY + synapse key)."""
        from .policy import TAG_KEY, hash_cost
        slots = np.asarray(slots, np.int64)
        if not len(slots):
            return
        keys = TAG_KEY + np.int64(i) * self._kb() + slots
        u = hash_uniform(self.seed, t, keys, 1)[:, 0]
        tb = (u < tagp).astype(np.int64)
        self.tg[i, slots] = tb
        self.cnt["mi_wired_B"] += int(tb.sum())
        self.cnt["pol"] += len(slots) * (hash_cost(1, False) + 1)

    def _tc_wire_tags(self, i, slots, tagp, t):
        """--twocomp (only from apply_op WIRE): each new synapse of HN i is c-tagged with the
        policy's probability tagp (op head), own counted per-synapse CRN uniform (TC_TAG_KEY)."""
        from .policy import TC_TAG_KEY, hash_cost
        slots = np.asarray(slots, np.int64)
        if not len(slots):
            return
        keys = TC_TAG_KEY + np.int64(i) * self._kb() + slots
        u = hash_uniform(self.seed, t, keys, 1)[:, 0]
        tb = (u < tagp).astype(np.int64)
        self.tct[i, slots] = tb
        self.cnt["tc_wired_c"] += int(tb.sum())
        self.cnt["pol"] += len(slots) * (hash_cost(1, False) + 1)

    def _wire_sel(self, i, amt, cnt, t, typ, tagp=0.0):
        """--sel-stab WIRE of HN i (only from apply_op): sources ~ exp(-d/lam) over the grid by
        rejection sampling, weights g N(0,1)/sqrt(FI), g = 1 + amt. Cost counted in pol."""
        c = self.cfg
        free = np.flatnonzero(self.src[i] == self.cap)
        n = min(1 + int((cnt + 1) / 2 * 7.999), len(free))
        if n <= 0:
            return False
        g = 1.0 + amt
        M = n * c.wire_tries
        u = self._u(t, 30_000_000 + i, 2 * M).reshape(M, 2)
        y, xx = self.pos[i]
        have = set(self.src[i][self.src[i] < self.cap].tolist())
        pick, far, tries = [], 0, 0
        for a in range(M):
            if len(pick) >= n:
                break
            tries += 1
            yy, xc, d = self._ring(y, xx, u[a, 0], u[a, 1], self.wcdf)
            if not (0 <= yy < c.H and 0 <= xc < c.W):
                continue
            j = int(self.occ[yy, xc])
            if j < 0 or j == i or j in have:
                continue
            have.add(j)
            pick.append(j)
            far += int(d > c.R)
        m = len(pick)
        fl = tries * (12 + self.wlog + 12 + c.FI) + m * (24 + 30)
        self.cnt["wire_fl"] += fl
        self.cnt["pol"] += fl
        self.cnt["wire_try"] += tries
        self.cnt["wire_made"] += m
        self.cnt["wire_far"] += far
        if m == 0:
            return False
        sl = free[:m]
        pick = np.array(pick, np.int64)
        uw = self._u(t, 40_000_000 + i, 2 * m).reshape(m, 2)
        z = np.sqrt(-2 * np.log(uw[:, 0])) * np.cos(2 * np.pi * uw[:, 1])
        wv = np.clip(g * z / np.sqrt(c.FI), -c.WMAX, c.WMAX)
        self.src[i, sl] = pick
        if c.delay > 0:
            self.d[i, sl] = 1
        if c.stf:
            self.Uf[i, sl] = self.tf[i, sl] = self.uf[i, sl] = 1.0
        if c.gate_syn:
            self.gt[i, sl] = typ
            self.cnt["n_gate_syn_wired"] += m * typ
        if self.mi:
            self._mi_wire_tags(i, sl, tagp, t)
        if self.tc:
            self._tc_wire_tags(i, sl, tagp, t)
        for f, v in zip(sl, wv):                            # budget clip in slot order
            self.w[i, f] = self._budget(i, 0.0, v)[0] if c.w_budget > 0 else v
        np.add.at(self.fo, pick, 1)
        return True

    @staticmethod
    def _ring(y, xx, u0, u1, cdf):
        """Cell at Chebyshev distance d ~ cdf (u0) from (y, xx), uniform on the 8d-cell ring (u1)."""
        d = min(int(np.searchsorted(cdf, u0, side="right")) + 1, len(cdf))
        k = min(int(u1 * 8 * d), 8 * d - 1)
        side, off = divmod(k, 2 * d)
        if side == 0:
            return y - d, xx - d + off, d
        if side == 1:
            return y - d + off, xx + d, d
        if side == 2:
            return y + d, xx + d - off, d
        return y + d - off, xx - d, d

    def _in_mask(self, i):
        """--offer: channels an input-region HN may hold (I/O layout rule); empty outside it."""
        c = self.cfg
        y, xx = self.pos[i]
        if xx >= c.in_cols:
            return np.zeros(0, np.int64)
        return self.retino_idx(y, xx) if c.in_layout != "full" else np.arange(self.din)

    def rg_alive(self, t):
        """Ids of the living HNs at the start of the draws of step t (--offer-range 2, global candidates)."""
        if getattr(self, "_rg_al", (None,))[0] != t:
            self._rg_al = (t, np.flatnonzero(self.alive))
        return self._rg_al[1]

    def _offer_cands(self, i, t, lam=None):
        """--offer game rule: draw up to M candidates for HN i (no decision): 4 uniform cells of the
        local box, 2 long-range cells ~ exp(-d/OFFER_LAM) (SEL-STAB ring draw), 2 input channels
        uniform over the HN's input mask (outside the input region: 2 more local instead). Self,
        empty cells, existing sources / input synapses and duplicates are rejected; at most
        OFFER_TRIES attempts per requested candidate. Returns ([(kind, j, d)], tries, flops);
        kind 0 recurrent (j = source HN, d = distance), 1 input (j = channel, d = 0).
        lam (--offer-range): the HN's chosen length instead of OFFER_LAM, box radius round(lam)."""
        c, T, Mc = self.cfg, OFFER_TRIES, self.cfg.offer
        R, cdf = (c.R, self.ocdf) if lam is None else (int(np.rint(lam)), RG.table(self, lam))
        y, xx = int(self.pos[i, 0]), int(self.pos[i, 1])
        msk = self._in_mask(i)
        nl, nf, ni = offer_split(Mc)
        if not len(msk):
            nl, ni = nl + ni, 0
        nu = nl * T + 2 * nf * T + ni * T
        u = self._u(t, 50_000_000 + i, nu)
        fl = 0                                              # counter-based hash: 12 per used uniform
        have = set(self.src[i][self.src[i] < self.cap].tolist())
        out, tries, k = [], 0, 0
        y0, y1, x0, x1 = max(0, y - R), min(c.H, y + R + 1), max(0, xx - R), min(c.W, xx + R + 1)
        bw, nb = x1 - x0, (y1 - y0) * (x1 - x0)
        got = 0
        for a in range(nl * T):                             # local box, uniform cell
            if got >= nl:
                break
            tries += 1
            fl += 12 + 4 + 1 + c.FI + Mc
            q = min(int(u[k + a] * nb), nb - 1)
            yy, xc = y0 + q // bw, x0 + q % bw
            j = int(self.occ[yy, xc])
            if j < 0 or j == i or j in have:
                continue
            have.add(j)
            out.append((0, j, max(abs(yy - y), abs(xc - xx))))
            got += 1
        k += nl * T
        got = 0
        for a in range(nf * T):                             # long range, P(j) ~ exp(-d / lam)
            if got >= nf:
                break
            tries += 1
            fl += 2 * 12 + self.olog + 12 + 4 + 1 + c.FI + Mc
            yy, xc, d = self._ring(y, xx, u[k + 2 * a], u[k + 2 * a + 1], cdf)
            if not (0 <= yy < c.H and 0 <= xc < c.W):
                continue
            j = int(self.occ[yy, xc])
            if j < 0 or j == i or j in have:
                continue
            have.add(j)
            out.append((0, j, d))
            got += 1
        k += 2 * nf * T
        got, hv = 0, set()
        for a in range(ni * T):                             # input channels of the own mask
            if got >= ni:
                break
            tries += 1
            fl += 12 + 3 + 1 + Mc
            ch = int(msk[min(int(u[k + a] * len(msk)), len(msk) - 1)])
            if self.wu[i, ch] != 0.0 or ch in hv:
                continue
            hv.add(ch)
            out.append((1, ch, 0))
            got += 1
        return out, tries, fl

    def _offer(self, ids, h, theta, spec, t):
        """--offer: candidates (game rule) and the policy's decisions for every full caller in ids.
        Features per candidate (local only): cov(candidate trace, own trace) over WIN, candidate
        fan-out / FI (0 for input), distance bucket (0 input; 1/4 d <= 1, 1/2 d <= R, 3/4 d <= 2R,
        1 beyond), is_u, dopamine (0: no reward stream during development in this regime). The
        syn head's offer output decides accept (CRN uniform) and initial weight. All counted.
        Returns a list (one per row of ids) of (kinds, js, accept, w0) or None."""
        from .policy import OFFER_FEAT
        c, W = self.cfg, self.cfg.WIN
        OFFER_FEAT = TK.TK_FEAT if self.tk else OFFER_FEAT
        order = (np.arange(W) + self.t % W) % W
        uh = self.uhist[order].reshape(W, -1)
        rows, kinds, js, feats = [], [], [], []
        iv = spec.look_draw(theta, h) if self.lk else None
        if self.rg:
            self.rg_now, lam = {}, RG.length(spec.range_z(theta, h), self)
            kp = spec.kind_p(theta, h) if c.offer_range == 2 else None
        ofl = pfl = 0.0
        for r, i in enumerate(ids):
            if self.lk:                                     # --look: only when this HN's draw is due
                if not LK.draws(self, i):
                    continue
                LK.set_draw(self, i, iv[r])
            if self.rg:                                     # --offer-range: the HN's own reach
                cands, tries, fl = self._offer_cands(int(i), t, lam[r]) if kp is None else RG.kinds_draw(self, int(i), t, lam[r], kp[r])
                fl += RG.drew(self, i, lam[r], cands, tries)
            else:
                cands, tries, fl = self._offer_cands(int(i), t)
            pfl += fl
            self.cnt["offer_tries"] += tries
            if not cands:
                continue
            if self.tk:                                     # TRY-AND-KEEP features, same candidates
                rows += [r] * len(cands)
                kinds += [k for k, _, _ in cands]
                js += [j for _, j, _ in cands]
                continue                                    # features below, all callers at once
            hi = self.hist[i, order]
            hc = hi - hi.mean()
            ofl += 2 * W + 1                                # own trace mean + centre
            for kind, j, d in cands:
                f = np.zeros(OFFER_FEAT)
                tr = uh[:, j] if kind else self.hist[j, order]
                f[0] = ((tr - tr.mean()) * hc).mean()
                if kind:
                    f[3] = 1.0
                else:
                    f[1] = min(self.fo[j] / c.FI, 2.0)
                    f[2] = 0.25 if d <= 1 else 0.5 if d <= c.R else 0.75 if d <= 2 * c.R else 1.0
                f[4] = self.da                              # dopamine (0 unless a closed-loop task sets it)
                ofl += 2 * W + 4 * W + 1 + 7                # trace reads 2W, cov 4W+1, features 7
                rows.append(r)
                kinds.append(kind)
                js.append(j)
                feats.append(f)
        out = [None] * len(ids)
        self.cnt["offer_calls"] += len(ids)
        if rows:
            rows = np.array(rows)
            kinds, js = np.array(kinds), np.array(js)
            if self.tk:
                feats, fl = TK.offer_feats_many(self, ids[rows], kinds, js)
                ofl += fl
            hp = spec.syn_hproj(theta, h)
            ur = np.unique(rows)
            pfl += spec.syn_hn_flops * len(ur)
            keys = ids[rows].astype(np.int64) * c.offer + (np.arange(len(rows)) - np.searchsorted(rows, rows))
            acc, w0 = spec.offer_act(theta, hp[rows], np.array(feats), self.seed, t, keys, c.WMAX)
            pfl += spec.offer_flops * len(rows)
            self.cnt["offer_cands"] += len(rows)
            self.cnt["offer_cand_in"] += int(kinds.sum())
            self.cnt["offer_acc"] += int(acc.sum())
            self.cnt["offer_acc_in"] += int((acc & (kinds == 1)).sum())
            for r in ur:
                k = np.flatnonzero(rows == r)
                out[r] = (kinds[k], js[k], acc[k], w0[k])
        self.cnt["obs"] += ofl
        self.cnt["pol"] += pfl
        self.cnt["offer_fl"] += ofl + pfl
        return out

    def _apply_offer(self, i, offer, t, typ=0):
        """--offer (only from apply_op): write HN i's accepted candidates. Recurrent: first free
        in-slot (full -> refused), source must still be alive, pre-existing (birth < t) and not yet a
        source; type bit = this call's op-head type bit (--gate-syn). Input: re-create channel entry
        (still empty) of the own mask, drive type. Weight 0 -> refused."""
        c = self.cfg
        for kind, j, a, w0 in zip(*offer):
            if not a:
                continue
            j = int(j)
            if kind:
                if self.wu[i, j] != 0.0 or w0 == 0.0:
                    self.cnt["offer_refused"] += 1
                    continue
                self.wu[i, j] = w0
                if self.ig:
                    self.gtu[i, j] = 0
                self.cnt["offer_made_in"] += 1
                if self.lk:
                    LK.made(self, i, j, True)
                if self._made is not None:
                    self._made[1].append(float(w0))
                continue
            free = np.flatnonzero(self.src[i] == self.cap)
            if (not len(free) or not self.alive[j] or self.birth[j] >= t or j == i
                    or (self.src[i] == j).any() or w0 == 0.0):
                self.cnt["offer_refused"] += 1
                continue
            f = free[0]
            self.src[i, f] = j
            self.w[i, f] = w0
            self.fo[j] += 1
            if c.gate_syn:
                self.gt[i, f] = typ
                self.cnt["n_gate_syn_wired"] += typ
            self.cnt["offer_made"] += 1
            if self.tk:                                     # fan-out update
                TK._charge(self, 1, "tk_store")
            if self.lk:
                LK.made(self, i, f, False)
            if self._made is not None:
                self._made[0].append(float(w0))

    def apply_syn(self, i, slots, srcs, dz, act, dd=None, stf=None, flip=None, tflip=None):
        """Synapse-module decisions of HN i on its own in-synapses (slot FI = w_u). The only other
        writer of weights; called only inside a policy call of HN i. act 0 keep, 1 edit, 2 cut."""
        assert not self.frozen_flag, "write after freeze"
        c = self.cfg
        D = c.delay
        if dd is None:
            dd = np.zeros(len(slots), np.int64)
        for q_, (sl, sr, d, a, e) in enumerate(zip(slots, srcs, dz, act, dd)):
            q = q_
            self.cnt["syn_ops"][a] += 1
            if sl >= c.FI and self.vec:                     # input synapse of channel sl - FI
                q = sl - c.FI
                if self.wu[i, q] != 0.0:
                    if self.lk and a == 2:
                        LK.changed(self, i, True, self.wu[i, q], None)
                    if a == 1:
                        nw, ok = self._budget(i, self.wu[i, q],
                                              np.clip(self.wu[i, q] + c.DW * d, -c.WMAX, c.WMAX))
                        if self.lk:
                            LK.changed(self, i, True, self.wu[i, q], nw if nw != 0.0 else self.wu[i, q])
                        if nw != 0.0:                       # edit keeps the synapse
                            self.wu[i, q] = nw
                        self.cnt["fail"] += int(not ok)
                    elif a == 2:                            # cut: entry gone for good
                        self.wu[i, q] = 0.0
                        if self.ig:
                            self.gtu[i, q] = 0
                        if self.mi:
                            self.tgu[i, q] = 0
                    if self.ig and a != 2 and flip is not None and flip[q_]:
                        self.gtu[i, q] ^= 1                 # syn head flips the type
                        self.cnt_in_flip += 1
                    if self.mi and a != 2 and tflip is not None and tflip[q_]:
                        self.tgu[i, q] ^= 1                 # syn head flips the branch tag
                        self.cnt["mi_flips"] += 1
                continue
            if sl == c.FI:                                  # w_u: no delay
                if a == 1 and self.wu[i] != 0.0:
                    nw, ok = self._budget(i, self.wu[i],
                                          np.clip(self.wu[i] + c.DW * d, -c.WMAX, c.WMAX))
                    if nw != 0.0:                           # stays input-wired
                        self.wu[i] = nw
                    self.cnt["fail"] += int(not ok)
                continue
            if self.src[i, sl] != sr:                       # source died earlier this step
                continue
            if a == 1:
                nw, ok = self._budget(i, self.w[i, sl],
                                      np.clip(self.w[i, sl] + c.DW * d, -c.WMAX, c.WMAX))
                if self.lk:
                    LK.changed(self, i, False, self.w[i, sl], nw)
                self.w[i, sl] = nw
                self.cnt["fail"] += int(not ok)
            elif a == 2:
                self.fo[sr] -= 1
                if self.tk:
                    TK._charge(self, 1, "tk_store")
                if self.lk:
                    LK.changed(self, i, False, self.w[i, sl], None)
                self.src[i, sl] = self.cap
                self.w[i, sl] = 0.0
                if D > 0:
                    self.d[i, sl] = 1
                if c.stf:
                    self.Uf[i, sl] = self.tf[i, sl] = self.uf[i, sl] = 1.0
                if c.gate_syn:
                    self.gt[i, sl] = 0
                if self.mi:
                    self.tg[i, sl] = 0
                if self.tc:
                    self.tct[i, sl] = 0
                continue
            if self.mi and tflip is not None and tflip[q_]:  # kept / edited: branch tag flip
                self.tg[i, sl] ^= 1
                self.cnt["mi_flips"] += 1
            if self.tc and tflip is not None and tflip[q_]:  # kept / edited: x/c tag flip
                self.tct[i, sl] ^= 1
                self.cnt["tc_flips"] += 1
            if stf is not None:                             # kept / edited synapse: U, tau_f
                self.Uf[i, sl] = stf[0][q]
                self.tf[i, sl] = 1.0 + (c.stf_tau_max - 1.0) * stf[1][q]
            if D > 0:                                       # delay head (kept synapse)
                self.cnt["d_ops"][e + 1] += 1
                self.d[i, sl] = min(max(self.d[i, sl] + e, 1), D)

    def _kb(self):
        """Synapse keys: HN id * (slots per HN) + slot (in_vec: FI + din slots)."""
        return self.cfg.FI + (self.din if self.vec else 1)

    def _obs_bank(self, ids, obs):
        """Obs bank (all cheap local features): [obs[:, :OBS_DIM] | own state channels (4, 0 without
        --nm-k) | dopamine (0: no reward stream in development) | signal: mean x of the HNs in the own
        box (nbr) or the activity field at the own cell (field), else 0 | reciprocal in-sources / FI |
        mean in-degree of the own sources / FI (2-hop)]. Returns (bank, flops)."""
        c = self.cfg
        n = len(ids)
        bank = np.zeros((n, OBS_DIM + BANK_X))
        bank[:, :OBS_DIM] = obs[:, :OBS_DIM]
        bank[:, OBS_DIM + NM_KMAX] = self.da                # global dopamine (0 outside closed-loop tasks)
        if self.nm:
            bank[:, OBS_DIM:OBS_DIM + NM_KMAX] = self.X[ids]
        fl = 0
        for r, i in enumerate(ids):
            if c.signal == "nbr":
                box = self._box(i)[0]
                bx = box[box >= 0]
                bank[r, OBS_DIM + 5] = self.x[bx].mean() if len(bx) else 0.0
                fl += box.size + len(bx) + 1
            elif c.signal == "field":
                bank[r, OBS_DIM + 6] = self.field[tuple(self.pos[i])]
                fl += 1
            sr = self.src[i][self.src[i] < self.cap]
            if len(sr):
                bank[r, OBS_DIM + 7] = (self.src[sr] == i).any(1).sum() / c.FI
                bank[r, OBS_DIM + 8] = (self.src[sr] < self.cap).sum(1).mean() / c.FI
                fl += 3 * len(sr) * c.FI + 4
        return bank, fl

    def _field_step(self):
        """--signal field (game rule): diffusing activity field on the grid, F <- decay (F + 0.2
        laplacian F) + (1 - decay) x at occupied cells (counted as obs)."""
        c, F = self.cfg, self.field
        Fp = np.pad(F, 1, mode="edge")
        lap = Fp[:-2, 1:-1] + Fp[2:, 1:-1] + Fp[1:-1, :-2] + Fp[1:-1, 2:] - 4 * F
        xg = np.where(self.occ >= 0, self.x[np.maximum(self.occ, 0)], 0.0)
        self.field = c.field_decay * (F + 0.2 * lap) + (1 - c.field_decay) * xg
        self.cnt["obs"] += 12 * F.size  # field is read only by policy obs: observation cost (audit)

    def _fmask(self, feat):
        """--syn-off game rule: masked base synapse features read 0."""
        so = self.cfg.syn_off
        if not so:
            return feat
        k = np.ones(feat.shape[1])
        k[:7] = ((so >> np.arange(7)) & 1) == 0
        return feat * k

    def _void_edit(self, act):
        """op_off EDIT_W bit: per-synapse edits are played as keep."""
        return np.where(act == 1, 0, act) if (self.cfg.op_off >> EDIT_W) & 1 else act

    def _cut_ok(self, slots):
        """Cut allowed on recurrent slots; in_vec also on input synapses (op_off CUT bit: never)."""
        if (self.cfg.op_off >> CUT) & 1:
            return np.zeros(len(slots), bool)
        return np.ones(len(slots), bool) if self.vec else slots < self.cfg.FI

    def policy_call(self, ids, theta, spec, t, op_mask=None):
        """One policy call for each HN in ids (same step t): observe, decide, apply."""
        gate = bool(self.cfg.gate)
        obs, fl = TK.observe(self, ids) if self.tk else self.observe(ids, want_syn=not gate)
        c = self.cfg
        if c.obs_off:                                       # game rule: masked obs features read 0
            obs = obs * (((c.obs_off >> np.arange(obs.shape[1])) & 1) == 0)
        if c.obs_proj:                                      # game rule: evolved obs projection of the bank
            bank, bfl = self._obs_bank(ids, obs)
            obs = obs.copy()
            obs[:, :OBS_DIM] = bank @ np.asarray(c.obs_proj).reshape(OBS_DIM, -1).T
            fl += bfl + len(ids) * 2 * bank.shape[1] * OBS_DIM
        if c.op_off:                                        # game rule: disabled ops (NOOP always on)
            assert not c.op_off & (1 << NOOP), "NOOP cannot be disabled"
            om = ((c.op_off >> np.arange(N_OPS)) & 1) == 0
            op_mask = om if op_mask is None else (np.asarray(op_mask, bool) & om)
        op, slot, amt, cnt, h = spec.act(theta, obs, self.seed, t, ids, op_mask, return_h=True)
        typ = spec.last_type if spec.gsyn else np.zeros(len(ids), np.int64)
        tagp = spec.last_tagp if (spec.mi or spec.tc) else np.zeros(len(ids))
        gv = spec.last_g if spec.mi else np.zeros(len(ids))
        rv = spec.last_r if spec.tc else None
        tf = None
        self.cnt["obs"] += fl
        self.cnt["pol"] += spec.flops * len(ids)
        self.cnt["calls"] += len(ids)
        bys = None
        sf = None
        fp = None
        if gate:                                            # syn head only for EDIT_SYN callers
            pos = np.flatnonzero(op == EDIT_SYN)
            if len(pos):
                self.observe(ids[pos], want_syn=True)       # syn feats (window stats reused)
                S, sfl = self._syn
                self.cnt["obs"] += sfl
                self.cnt["obs_syn"] += sfl
                pf = spec.syn_hn_flops * len(pos)
                if S is not None:
                    rows, slots, srcs, feat = S
                    rows = pos[rows]                        # -> index into ids
                    hp = spec.syn_hproj(theta, h)
                    keys = ids[rows].astype(np.int64) * self._kb() + slots
                    sa = spec.syn_act(theta, hp[rows], self._fmask(feat), self.seed, t, keys,
                                      self._cut_ok(slots))
                    dz, act = sa[0], self._void_edit(sa[1])
                    dd = sa[2] if spec.delay else None
                    sf = (sa[2], sa[3]) if spec.stf else None
                    fp = sa[2] if spec.ingate else None
                    tf = spec.last_tflip if (spec.mi or spec.tc) else None
                    pf += spec.syn_flops * len(rows)
                    self.cnt["n_syn"] += len(rows)
                    bys = {r: np.flatnonzero(rows == r) for r in np.unique(rows)}
                self.cnt["pol"] += pf
                self.cnt["pol_syn"] += pf
        elif spec.syn:
            S, sfl = self._syn
            self.cnt["obs"] += sfl
            self.cnt["obs_syn"] += sfl
            pf = spec.syn_hn_flops * len(ids)
            if S is not None:
                rows, slots, srcs, feat = S
                hp = spec.syn_hproj(theta, h)
                keys = ids[rows].astype(np.int64) * self._kb() + slots
                sa = spec.syn_act(theta, hp[rows], self._fmask(feat), self.seed, t, keys,
                                  self._cut_ok(slots))
                dz, act = sa[0], self._void_edit(sa[1])
                dd = sa[2] if spec.delay else None
                sf = (sa[2], sa[3]) if spec.stf else None
                fp = sa[2] if spec.ingate else None
                tf = spec.last_tflip if (spec.mi or spec.tc) else None
                pf += spec.syn_flops * len(rows)
                self.cnt["n_syn"] += len(rows)
                bys = {r: np.flatnonzero(rows == r) for r in np.unique(rows)}
            self.cnt["pol"] += pf
            self.cnt["pol_syn"] += pf
        offers = self._offer(ids, h, theta, spec, t) if self.offer else [None] * len(ids)
        for r, i in enumerate(ids):
            if not self.alive[i]:
                continue
            if self.rec is not None:
                k = bys[r] if bys is not None and r in bys else None
                ev = TK.rec_pre(self, int(i), t, None if k is None else (slots[k], srcs[k], dz[k], act[k]) +
                                ((spec.last_iv[k],) if self.lk else ()), op[r])
            if bys is not None and r in bys:
                k = bys[r]
                if self.lk:                                 # --look: the head's m and interval
                    LK.write(self, int(i), slots[k], spec.last_m[k], spec.last_iv[k])
                tfk = None if tf is None else tf[k]
                if fp is not None:                          # --in-gate: type flips
                    self.apply_syn(int(i), slots[k], srcs[k], dz[k], act[k], None, flip=fp[k],
                                   tflip=tfk)
                elif tfk is not None:
                    self.apply_syn(int(i), slots[k], srcs[k], dz[k], act[k], None, tflip=tfk)
                elif sf is None:
                    self.apply_syn(int(i), slots[k], srcs[k], dz[k], act[k],
                                   None if dd is None else dd[k])
                else:
                    self.apply_syn(int(i), slots[k], srcs[k], dz[k], act[k], None,
                                   stf=(sf[0][k], sf[1][k]))
            self.apply_op(int(i), int(op[r]), int(slot[r]), float(amt[r]), float(cnt[r]), t,
                          int(typ[r]), float(tagp[r]), float(gv[r]), offer=offers[r],
                          rv=None if rv is None else float(rv[r]))
            if self.rec is not None:
                TK.rec_post(self, ev, op[r], slot[r], amt[r], cnt[r])
                self._made = None

    def _gate(self, ids, theta, spec, t):
        """HNs due at t: first call after birth is full; the rest evaluate the policy gate."""
        first = ~self.called[ids]
        self.called[ids] = True
        ev = ids[~first]
        fire = np.zeros(0, bool)
        if len(ev):
            f, ffl = self.gate_features(ev)
            fire = spec.gate_fire(theta, f, self.seed, t, ev)
            gfl = ffl + spec.gate_flops * len(ev)
            self.cnt["obs"] += ffl
            self.cnt["pol"] += spec.gate_flops * len(ev)
            self.cnt["gate_fl"] += gfl
            self.cnt["gate_evals"] += len(ev)
            self.cnt["gate_fires"] += int(fire.sum())
        return np.sort(np.concatenate([ids[first], ev[fire]]))

    def develop(self, theta, spec, u_dev, op_mask=None, hook=None, starts=None):
        assert not self.tk or starts is not None, "--offer-tk: develop needs the clip / episode starts"
        self.keep_arrays(True)
        for t in range(len(u_dev)):
            if starts is None:
                self.step(u_dev[t])
            else:
                if self.tk and starts[t]:
                    self.tk_ep = 0                          # no history pair across clips
                self.step(u_dev[t], reset=bool(starts[t]))
            ids = np.flatnonzero(self.alive & (self.next_call == t))
            if self.cfg.gate:
                self.cnt["hn_steps"] += self.N
            if len(ids):
                self.next_call[ids] += self.cfg.K
                if self.cfg.gate:
                    ids = self._gate(ids, theta, spec, t)
                if len(ids):
                    self.policy_call(ids, theta, spec, t, op_mask)
                self.keep_arrays(True)
            if hook is not None:
                hook(self, t, len(ids))
                self.keep_arrays(True)
        self.keep_arrays(False)

    # ---------------------------------------------------------------- frozen readout net
    def frozen(self):
        """states_fn(u) of the frozen net (all alive HNs, from x = 0) and fwd flops/step."""
        import scipy.sparse as sp
        A = np.flatnonzero(self.alive)
        idx = np.full(self.cap + 1, -1)
        idx[A] = np.arange(len(A))
        S = self.src[A]
        rr, cc = np.nonzero(S < self.cap)
        M = sp.csr_matrix((self.w[A][rr, cc], (rr, idx[S[rr, cc]])), shape=(len(A), len(A)))
        a, b, wu = self.a[A].copy(), self.b[A].copy(), self.wu[A].copy()
        n = len(A)
        chA = self.ch[A].copy()
        WuT, fin = self._frozen_in(A)
        if self.nm:
            return self._frozen_nm(A)
        if self.cfg.stf:
            return self._frozen_stf(A, idx, a, b, wu, chA, WuT, fin)
        if self.cfg.gate_syn or self.mi or self.tc:
            return self._frozen_gsyn(A, idx, a, b, wu, chA, WuT, fin, self._frozen_gin(A))

        cell = self.cell

        def states_fn(u):
            X = np.empty((len(u), n))
            x, cx = np.zeros(n), np.zeros((n, self.cfg.cell_k))
            if WuT is not None:                             # in_vec: drive w_u . u
                dr = np.asarray(u, np.float64).reshape(len(u), -1) @ WuT
            elif np.ndim(u) == 2:                           # multi-channel: own channel per HN
                u = np.asarray(u)[:, chA]
            for t in range(len(u)):
                pre = M @ x + b + (dr[t] if WuT is not None else wu * u[t])
                if cell:
                    cx, x = cell[0](cx, pre, a)
                else:
                    x = (1 - a) * x + a * np.tanh(pre)
                X[t] = x
            return X

        return states_fn, 2 * M.nnz + (cell[1] if cell else 8) * n + fin

    def _frozen_in(self, A):
        """in_vec: (drive-type w_u[A]^T (din, n), fwd flops/step 2 * nonzero input synapses
        [+ 5 per gate input synapse]); else (None, 0)."""
        if not self.vec:
            return None, 0
        fin = 2 * int((self.wu[A] != 0).sum())
        if self.ig:
            gi = (self.gtu[A] == 1) & (self.wu[A] != 0)
            return np.where(gi, 0.0, self.wu[A]).T.copy(), fin + 5 * int(gi.sum())
        return self.wu[A].T.copy(), fin

    def _frozen_mi(self, A, fill, G):
        """--mi: (TB (n, FI) B-tagged drive recurrent synapses, WuBT (din, n) B-tagged drive input
        weights, g (n,)) of the frozen net; None without --mi. Forward adds 3 flops per HN."""
        if not self.mi:
            return None
        TB = (self.tg[A] == 1) & fill & ~G
        dB = (self.tgu[A] == 1) & (self.wu[A] != 0)
        if self.ig:
            dB &= self.gtu[A] == 0
        return TB, np.where(dB, self.wu[A], 0.0).T.copy(), self.gm[A].copy()

    def _gsyn_G(self, A, fill):
        """Gate-synapse mask for the frozen paths: gt == 1 (--gate-syn), all False with --mi or
        --twocomp only (forward through the same path), None otherwise (plain sparse path)."""
        if self.cfg.gate_syn:
            return (self.gt[A] == 1) & fill
        return np.zeros(fill.shape, bool) if (self.mi or self.tc) else None

    def _frozen_tc(self, A, fill):
        """--twocomp: (TC (n, FI) c-tagged synapses, r (n,)) of the frozen net; None without.
        Forward adds 3 flops per HN (c update) + 1 per c-tagged synapse (select)."""
        if not self.tc:
            return None
        return (self.tct[A] == 1) & fill, self.rr[A].copy()

    @staticmethod
    def _tc_fs(tc, n):
        return 0 if tc is None else 3 * n + int(tc[0].sum())

    def _frozen_gin(self, A):
        """--in-gate: gin(U (..., din)) -> prod over gate input synapses of sigmoid(w_c u_c),
        shape (..., n); None without gate input synapses."""
        if not self.ig:
            return None
        gi = (self.gtu[A] == 1) & (self.wu[A] != 0)
        if not gi.any():
            return None
        import scipy.sparse as sp
        rr, cc = np.nonzero(gi)                             # gate input synapses only (sparse)
        wg = self.wu[A][rr, cc]
        n = len(A)
        Sc = sp.csr_matrix((np.ones(len(rr)), (np.arange(len(rr)), rr)), shape=(len(rr), n))

        def gin(U, blk=1024):
            U = np.asarray(U, np.float64)
            Uf = U.reshape(-1, U.shape[-1])
            out = np.empty((len(Uf), n))
            for i in range(0, len(Uf), blk):                # prod sigmoid = exp(sum log sigmoid)
                Z = Uf[i:i + blk, cc] * wg
                out[i:i + blk] = np.exp((-np.logaddexp(0.0, -Z)) @ Sc)
            return out.reshape(U.shape[:-1] + (n,))

        return gin

    def _frozen_stf(self, A, idx, a, b, wu, chA, WuT=None, fin=0):
        """Frozen net with facilitation: w, U, tau_f fixed; u evolves (reset to U where
        starts[t]). fwd flops/step with u (2E + 8n + 10E); without u: 2E + 8n."""
        n = len(A)
        S = idx[self.src[A]]                                # -1 -> empty slot
        fill = S >= 0
        Sg = np.where(fill, S, n)                           # n = zero source
        W = np.where(fill, self.w[A], 0.0)
        Uf, tf = self.Uf[A].copy(), self.tf[A].copy()
        E = int(fill.sum())

        def states_fn(u, starts=None):
            X = np.empty((len(u), n))
            x = np.zeros(n + 1)
            uf = Uf.copy()
            if WuT is not None:
                dr = np.asarray(u, np.float64).reshape(len(u), -1) @ WuT
            elif np.ndim(u) == 2:
                u = np.asarray(u)[:, chA]
            for t in range(len(u)):
                if starts is not None and starts[t]:
                    uf = Uf.copy()
                xs = x[Sg]
                uf = np.clip(uf + (Uf - uf) / tf + Uf * (1 - uf) * np.abs(xs), 0.0, 1.0)
                x[:n] = (1 - a) * x[:n] + a * np.tanh((W * uf * xs).sum(1) + b
                                                      + (dr[t] if WuT is not None else wu * u[t]))
                X[t] = x[:n]
            return X

        return states_fn, 2 * E + 8 * n + 10 * E + fin

    def _frozen_gsyn(self, A, idx, a, b, wu, chA, WuT=None, fin=0, gin=None):
        """Frozen net with gating synapses. fwd flops/step 2E + 8n + 5 E_gate."""
        n = len(A)
        S = idx[self.src[A]]
        fill = S >= 0
        Sg = np.where(fill, S, n)
        W = np.where(fill, self.w[A], 0.0)
        G = self._gsyn_G(A, fill)
        E, Eg = int(fill.sum()), int(G.sum())
        mi = self._frozen_mi(A, fill, G)
        tc = self._frozen_tc(A, fill)

        def states_fn(u):
            X = np.empty((len(u), n))
            x = np.zeros(n + 1)
            cs = np.zeros(n + 1)                            # --twocomp slow trace (cs[n] = 0)
            if WuT is not None:
                di = np.asarray(u, np.float64).reshape(len(u), -1) @ WuT
                gis = None if gin is None else gin(np.asarray(u).reshape(len(u), -1))
                if mi is not None:
                    diB = np.asarray(u, np.float64).reshape(len(u), -1) @ mi[1]
            elif np.ndim(u) == 2:
                u = np.asarray(u)[:, chA]
            for t in range(len(u)):
                wx = W * (x[Sg] if tc is None else np.where(tc[0], cs[Sg], x[Sg]))
                dr = np.where(G, 0.0, wx).sum(1) + (di[t] if WuT is not None else wu * u[t])
                if mi is not None:                          # s = a + b + g a b
                    bs = np.where(mi[0], wx, 0.0).sum(1) + diB[t]
                    dr = dr + mi[2] * (dr - bs) * bs
                gg = np.prod(np.where(G, 1 / (1 + np.exp(-wx)), 1.0), 1)
                if gin is not None:
                    gg = gg * gis[t]
                x[:n] = (1 - a) * x[:n] + a * np.tanh(dr * gg + b)
                if tc is not None:                          # c += r (x - c)
                    cs[:n] += tc[1] * (x[:n] - cs[:n])
                X[t] = x[:n]
            return X

        return states_fn, (2 * E + 8 * n + 5 * Eg + fin + (3 * n if mi is not None else 0)
                           + self._tc_fs(tc, n))

    def frozen_query(self, chunk=256, mean=False):
        """query_fn(U (B, T, din)) -> X (B, n): the frozen net run on B independent episodes, each
        from x = 0 (stf: u = U), state after the last step; and fwd flops per copy-step (same
        counts as frozen()). Plain, --gate-syn and --stf neurons; no delays. mean=True: X (B, 2n) =
        [last state, mean state over the T steps] (the accumulation, n per copy-step, is NOT in
        the returned fwd flops: the caller counts it as readout)."""
        assert not self.nm, "evolved neuron (--nm-k): frozen() path only"
        assert self.cfg.delay == 0 and not self.cfg.obs_ema, "frozen_query: no delay / obs-ema"
        A = np.flatnonzero(self.alive)
        n = len(A)
        idx = np.full(self.cap + 1, -1)
        idx[A] = np.arange(n)
        S = idx[self.src[A]]
        fill = S >= 0
        Sg = np.where(fill, S, n)                           # n = zero source
        W = np.where(fill, self.w[A], 0.0)
        E = int(fill.sum())
        a, b, wu, chA = self.a[A].copy(), self.b[A].copy(), self.wu[A].copy(), self.ch[A].copy()
        WuT, fin = self._frozen_in(A)
        gin = self._frozen_gin(A)
        G = self._gsyn_G(A, fill)
        mi = self._frozen_mi(A, fill, G) if G is not None else None
        tc = self._frozen_tc(A, fill)
        stf = bool(self.cfg.stf)
        if stf:
            Uf, tf = self.Uf[A].copy(), self.tf[A].copy()
        import scipy.sparse as sp
        rr, cc = np.nonzero(fill)
        Mt = sp.csr_matrix((W[rr, cc], (S[rr, cc], rr)), shape=(n, n))  # x @ Mt = (M x')'
        fastg = G is not None and mi is None and tc is None and not stf   # --gate-syn only: sparse form
        if fastg:                                           # same forward, float round-off only:
            gr, gc = np.nonzero(G)                          # drive = non-gate synapses (sparse),
            dm = ~G[rr, cc]                                 # gate = exp(sum log sigmoid(w x_src)) over gate synapses
            MtD = sp.csr_matrix((W[rr, cc][dm], (S[rr, cc][dm], rr[dm])), shape=(n, n))
            gsrc, gw = S[gr, gc], W[gr, gc]
            Sel = sp.csr_matrix((np.ones(len(gr)), (np.arange(len(gr)), gr)), shape=(len(gr), n))

        def run(Uc):
            B = Uc.shape[0]
            x = np.zeros((B, n + 1))
            cs = np.zeros((B, n + 1))                       # --twocomp slow trace
            if WuT is not None:                             # in_vec: drive w_u . u
                dq = Uc @ WuT                               # (B, T, n)
                gq = None if gin is None else gin(Uc)       # (B, T, n)
                if mi is not None:
                    dqB = Uc @ mi[1]
            else:
                uin = Uc[:, :, chA]                         # own channel per HN
            if stf:
                uf = np.broadcast_to(Uf, (B,) + Uf.shape).copy()
            xm = np.zeros((B, n)) if mean else None
            cx = np.zeros((B, n, self.cfg.cell_k))
            for t in range(Uc.shape[1]):
                ut = dq[:, t] if WuT is not None else wu * uin[:, t]
                if fastg:
                    dr = x[:, :n] @ MtD + ut
                    gg = np.exp((-np.logaddexp(0.0, -gw * x[:, gsrc])) @ Sel) if len(gr) else 1.0
                    if gin is not None:
                        gg = gg * gq[:, t]
                    pre = dr * gg + b
                elif G is not None:
                    wx = W * (x[:, Sg] if tc is None else np.where(tc[0], cs[:, Sg], x[:, Sg]))
                    dr = np.where(G, 0.0, wx).sum(2) + ut
                    if mi is not None:                      # s = a + b + g a b
                        bs = np.where(mi[0], wx, 0.0).sum(2) + dqB[:, t]
                        dr = dr + mi[2] * (dr - bs) * bs
                    gg = np.prod(np.where(G, 1 / (1 + np.exp(-wx)), 1.0), 2)
                    if gin is not None:
                        gg = gg * gq[:, t]
                    pre = dr * gg + b
                elif stf:
                    xs = x[:, Sg]
                    uf = np.clip(uf + (Uf - uf) / tf + Uf * (1 - uf) * np.abs(xs), 0.0, 1.0)
                    pre = (W * uf * xs).sum(2) + b + ut
                else:
                    pre = x[:, :n] @ Mt + b + ut
                if self.cell:
                    cx, x[:, :n] = self.cell[0](cx, pre, a)
                else:
                    x[:, :n] = (1 - a) * x[:, :n] + a * np.tanh(pre)
                if tc is not None:                          # c += r (x - c)
                    cs[:, :n] += tc[1] * (x[:, :n] - cs[:, :n])
                if mean:
                    xm += x[:, :n]
            if mean:
                return np.concatenate([x[:, :n], xm / Uc.shape[1]], 1)
            return x[:, :n]

        def query_fn(U):
            U = np.asarray(U, np.float64)
            # huge N: fewer episodes at a time, so the input drive (episodes, T, n) stays <= 1 GB; same results up to round-off
            c = chunk if U[0].shape[0] * n * chunk <= QUERY_MAX else max(1, QUERY_MAX // (U[0].shape[0] * n))
            return np.concatenate([run(U[i:i + c]) for i in range(0, len(U), c)], 0)

        fs = 2 * E + (self.cell[1] if self.cell else 8) * n + fin
        if G is not None:
            fs += 5 * int(G.sum())
        if mi is not None:
            fs += 3 * n
        fs += self._tc_fs(tc, n)
        if stf:
            fs += 10 * E
        return query_fn, fs

    def frozen_batch(self):
        """make_step(B) -> step(u (B, din)) -> x (B, n): B independent copies of the frozen net from
        x = 0, advanced one step per call (closed-loop tasks); fwd flops per copy-step (same counts
        as frozen_query). Plain, --gate-syn (+ --in-gate) and --stf neurons; no delays."""
        assert not self.nm, "evolved neuron (--nm-k): frozen() path only"
        assert self.cfg.delay == 0 and not self.cfg.obs_ema, "frozen_batch: no delay / obs-ema"
        A = np.flatnonzero(self.alive)
        n = len(A)
        idx = np.full(self.cap + 1, -1)
        idx[A] = np.arange(n)
        S = idx[self.src[A]]
        fill = S >= 0
        Sg = np.where(fill, S, n)
        W = np.where(fill, self.w[A], 0.0)
        E = int(fill.sum())
        a, b, wu, chA = self.a[A].copy(), self.b[A].copy(), self.wu[A].copy(), self.ch[A].copy()
        WuT, fin = self._frozen_in(A)
        gin = self._frozen_gin(A)
        G = self._gsyn_G(A, fill)
        mi = self._frozen_mi(A, fill, G) if G is not None else None
        tc = self._frozen_tc(A, fill)
        stf = bool(self.cfg.stf)
        if stf:
            Uf, tf = self.Uf[A].copy(), self.tf[A].copy()
        import scipy.sparse as sp
        rr, cc = np.nonzero(fill)
        Mt = sp.csr_matrix((W[rr, cc], (S[rr, cc], rr)), shape=(n, n))

        def make_step(B):
            st = dict(x=np.zeros((B, n + 1)), c=np.zeros((B, n + 1)), h=np.zeros((B, n, self.cfg.cell_k)))
            if stf:
                st["uf"] = np.broadcast_to(Uf, (B,) + Uf.shape).copy()

            def step(u):
                u = np.asarray(u, np.float64).reshape(B, -1)
                x = st["x"]
                ut = u @ WuT if WuT is not None else wu * u[:, chA]
                if G is not None:
                    cs = st["c"]
                    wx = W * (x[:, Sg] if tc is None else np.where(tc[0], cs[:, Sg], x[:, Sg]))
                    dr = np.where(G, 0.0, wx).sum(2) + ut
                    if mi is not None:                      # s = a + b + g a b
                        bs = np.where(mi[0], wx, 0.0).sum(2) + u @ mi[1]
                        dr = dr + mi[2] * (dr - bs) * bs
                    gg = np.prod(np.where(G, 1 / (1 + np.exp(-wx)), 1.0), 2)
                    if gin is not None:
                        gg = gg * gin(u)
                    pre = dr * gg + b
                elif stf:
                    xs = x[:, Sg]
                    st["uf"] = np.clip(st["uf"] + (Uf - st["uf"]) / tf + Uf * (1 - st["uf"]) * np.abs(xs),
                                       0.0, 1.0)
                    pre = (W * st["uf"] * xs).sum(2) + b + ut
                else:
                    pre = x[:, :n] @ Mt + b + ut
                if self.cell:
                    st["h"], x[:, :n] = self.cell[0](st["h"], pre, a)
                else:
                    x[:, :n] = (1 - a) * x[:, :n] + a * np.tanh(pre)
                if tc is not None:                          # c += r (x - c)
                    st["c"][:, :n] += tc[1] * (x[:, :n] - st["c"][:, :n])
                return x[:, :n].copy()
            return step

        fs = 2 * E + (self.cell[1] if self.cell else 8) * n + fin
        if G is not None:
            fs += 5 * int(G.sum())
        if mi is not None:
            fs += 3 * n
        fs += self._tc_fs(tc, n)
        if stf:
            fs += 10 * E
        return make_step, fs

    def frozen_stepper(self):
        """make_states_fn(B) of the frozen net for the free-run harness (B independent copies
        from x = 0; per-synapse delays via a ring buffer) and fwd flops per copy-step."""
        assert not self.nm, "evolved neuron (--nm-k): frozen() path only"
        import scipy.sparse as sp
        A = np.flatnonzero(self.alive)
        n = len(A)
        idx = np.full(self.cap + 1, -1)
        idx[A] = np.arange(n)
        S = self.src[A]
        if self.vec or self.tc:                             # --in-vec / --twocomp: same forward
            return self.frozen_batch()                      # same forward; step(u (B,)) -> x (B, n)
        rr, cc = np.nonzero(S < self.cap)
        D = max(self.cfg.delay, 1)
        dl = self.d[A][rr, cc] if self.cfg.delay > 0 else np.ones(len(rr), np.int64)
        vals, cols = self.w[A][rr, cc], idx[S[rr, cc]]
        Mt = [sp.csr_matrix((vals[dl == q], (cols[dl == q], rr[dl == q])), shape=(n, n))
              for q in range(1, D + 1)]                     # transposed, per delay
        a, b, wu = self.a[A].copy(), self.b[A].copy(), self.wu[A].copy()

        def make_states_fn(B):
            hist = np.zeros((D, B, n))
            st = [0]

            def step(u):
                t = st[0]
                pre = np.outer(u, wu) + b
                for q in range(1, D + 1):
                    if Mt[q - 1].nnz:
                        pre += hist[(t - q) % D] @ Mt[q - 1]
                x = (1 - a) * hist[(t - 1) % D] + a * np.tanh(pre)
                hist[t % D] = x
                st[0] = t + 1
                return x

            return step

        return make_states_fn, 2 * len(rr) + 8 * n + (n if self.cfg.delay > 0 else 0)


def strong_depth(net, thr=0.5):
    """Max over HNs of the shortest-path hop count from an input-wired HN along driving synapses
    with |w| >= thr (BFS; 0 = only input HNs reach nothing). Diagnostic only."""
    A = np.flatnonzero(net.alive)
    gs = getattr(net, "gt", None)
    dist = np.full(net.cap + 1, -1)
    front = A[net.inp(A)]
    dist[front] = 0
    k = 0
    while len(front):
        k += 1
        strong = (np.abs(net.w[A]) >= thr) & (net.src[A] < net.cap)
        if gs is not None:
            strong &= gs[A] == 0
        hit = strong & np.isin(net.src[A], front)
        new = A[hit.any(1) & (dist[A] < 0)]
        dist[new] = k
        front = new
    return int(dist.max())


def _gate_out(net, out):
    if getattr(net, "tc", False):                                      # c-tags (alive synapses), r
        Af = net.alive[:, None] & (net.src < net.cap)
        rA = net.rr[net.alive]
        out.update(tc_E_c=int((net.tct[Af] == 1).sum()), tc_r_mean=float(rA.mean()),
                   tc_r_min=float(rA.min()), tc_r_max=float(rA.max()),
                   tc_wired_c=net.cnt["tc_wired_c"], tc_flips=net.cnt["tc_flips"],
                   tc_rset=net.cnt["tc_rset"], fwd_tc=net.cnt["fwd_tc"])
    if getattr(net, "mi", False):                                      # branch tags B (alive synapses) and g
        Af = net.alive[:, None] & (net.src < net.cap)
        Ai = net.alive[:, None] & (net.wu != 0)
        gA = net.gm[net.alive]
        out.update(mi_E_B=int((net.tg[Af] == 1).sum()), mi_Ein_B=int((net.tgu[Ai] == 1).sum()),
                   mi_g_nz=int((gA != 0).sum()), mi_g_absmean=float(np.abs(gA).mean()),
                   mi_wired_B=net.cnt["mi_wired_B"], mi_flips=net.cnt["mi_flips"],
                   mi_gset=net.cnt["mi_gset"])
    if net.cfg.gate:
        out.update(gate_evals=net.cnt["gate_evals"], gate_fires=net.cnt["gate_fires"],
                   gate_fl=net.cnt["gate_fl"], hn_steps=net.cnt["hn_steps"])
    if getattr(net, "offer", False):
        out.update({k: net.cnt[k] for k in ("offer_fl", "offer_calls", "offer_cands", "offer_cand_in",
                                            "offer_tries", "offer_acc", "offer_acc_in", "offer_made",
                                            "offer_made_in", "offer_refused", "offer_wire_noop")})
    if net.cfg.sel_stab:
        out.update(wire_fl=net.cnt["wire_fl"], wire_try=net.cnt["wire_try"],
                   wire_made=net.cnt["wire_made"], wire_far=net.cnt["wire_far"])


def data_seeds(ep_seed):
    r = np.random.default_rng([int(ep_seed) & ((1 << 62) - 1), 77]).integers(1 << 31, size=2)
    return int(r[0]), int(r[1])                     # (development stream, readout data)


def episode(theta, spec, cfg, ep_seed, test=False, mc=False, op_mask=None):
    """Develop, then score. Training: data from ep_seed; score = -NRMSE on the val split.
    test=True: fixed dev stream DEV_TEST_SEED and the fixed NARMA test data (R.NARMA_SEED)."""
    dseed, rseed = (DEV_TEST_SEED, R.NARMA_SEED) if test else data_seeds(ep_seed)
    net = Net(cfg, ep_seed)
    out = {}
    if test:                                        # training step 0 = readout on the seed net
        f0, _ = net.frozen()
        out["step0_test"] = R.evaluate_narma(f0, seed=rseed)["nrmse_test"]
    u_dev, _ = R.narma10(cfg.T_d, seed=dseed)
    net.develop(theta, spec, u_dev, op_mask)
    net.frozen_flag = True                          # scoring: any write asserts
    f, fwd_step = net.frozen()
    ev = R.evaluate_narma(f, seed=rseed)
    T_ro = R.T_TOTAL
    fwd = net.cnt["fwd"] + fwd_step * T_ro
    learn = net.cnt["obs"] + net.cnt["pol"]
    out.update(score=-ev["nrmse_val"], nrmse_val=ev["nrmse_val"], nrmse_test=ev["nrmse_test"],
               N=net.N, E=net.edges(), fwd=fwd, fwd_dev=net.cnt["fwd"], obs=net.cnt["obs"],
               pol=net.cnt["pol"], learn=learn, readout=ev["readout_flops"],
               calls=net.cnt["calls"], ops=net.cnt["ops"].tolist(), fail=net.cnt["fail"],
               obs_syn=net.cnt["obs_syn"], pol_syn=net.cnt["pol_syn"], n_syn=net.cnt["n_syn"],
               syn_ops=net.cnt["syn_ops"].tolist(),
               leak_mean=float(net.a[net.alive].mean()), n_in=int(net.inp(net.alive).sum()))
    _gate_out(net, out)
    if mc:
        m = R.evaluate_mc(f)
        out["mc_test"] = m["mc_test"]
    return out


# ---------------------------------------------------------------- task: Mackey-Glass free-run
MG_DEV_GAP = 100                      # dev pool starts this far after the free-run segments
MG_DEV_POOL = 20000                   # dev pool length (samples), disjoint from train/val/test


def mg_dev_segment(T_d, ep_seed=None):
    """Teacher-forced dev input: T_d samples of the MG17 trajectory from the dev pool
    [F.T_TOTAL + MG_DEV_GAP, + MG_DEV_POOL). Training: offset from the episode's data seed;
    test (ep_seed None): fixed offset 0 of the pool."""
    from evo_devo_net.tasks2 import freerun as F
    from evo_devo_net.tasks2.mackey_glass import mackey_glass
    p0 = F.T_TOTAL + MG_DEV_GAP
    y = mackey_glass(p0 + MG_DEV_POOL)
    off = 0
    if ep_seed is not None:
        off = int(np.random.default_rng(data_seeds(ep_seed)[0]).integers(MG_DEV_POOL - T_d))
    return y[p0 + off:p0 + off + T_d], p0 + off


def episode_mg(theta, spec, cfg, ep_seed, test=False):
    """Develop on teacher-forced MG input, freeze, ridge on the train segment, closed loop.
    Training: score = mean vpt_inst over the first cfg.mg_nval val windows at horizon
    cfg.mg_horizon (alpha picked by the same). test=True: fixed dev segment, alpha by vpt_inst
    on all val windows at full horizon, then the 20 test windows at full horizon (once)."""
    from evo_devo_net.tasks2 import freerun as F
    net = Net(cfg, ep_seed)
    out = {}
    if test:                                        # training step 0: readout on the seed net
        mk0, _ = net.frozen_stepper()
        r0 = F.evaluate_freerun(mk0, metric="inst")
        out.update(step0_vpt_inst_test=r0["vpt_inst_test"], step0_vpt_test=r0["vpt_test"],
                   step0_N=r0["N"])
    u_dev, _ = mg_dev_segment(cfg.T_d, None if test else ep_seed)
    net.develop(theta, spec, u_dev)
    net.frozen_flag = True                          # scoring: any write asserts
    mk, fwd_step = net.frozen_stepper()
    if test:
        ev = F.evaluate_freerun(mk, metric="inst")
    else:
        ev = F.evaluate_freerun(mk, metric="inst", do_test=False, horizon=cfg.mg_horizon,
                                n_val=cfg.mg_nval)
    fwd = net.cnt["fwd"] + fwd_step * ev["fwd_steps"]
    learn = net.cnt["obs"] + net.cnt["pol"]
    out.update(score=ev["vpt_inst_val"], vpt_inst_val=ev["vpt_inst_val"], vpt_val=ev["vpt_val"],
               alpha=ev["alpha"], N=net.N, E=net.edges(), fwd=fwd, fwd_dev=net.cnt["fwd"],
               fwd_ro=fwd_step * ev["fwd_steps"], fwd_step=fwd_step, obs=net.cnt["obs"],
               pol=net.cnt["pol"], learn=learn, readout=ev["ridge_flops"],
               calls=net.cnt["calls"], ops=net.cnt["ops"].tolist(), fail=net.cnt["fail"],
               obs_syn=net.cnt["obs_syn"], pol_syn=net.cnt["pol_syn"], n_syn=net.cnt["n_syn"],
               syn_ops=net.cnt["syn_ops"].tolist(),
               d_ops=net.cnt["d_ops"].tolist() if cfg.delay > 0 else [],
               d_hist=(np.bincount(net.d[net.alive][net.src[net.alive] < net.cap],
                                   minlength=cfg.delay + 1)[1:].tolist() if cfg.delay > 0 else []),
               leak_mean=float(net.a[net.alive].mean()), n_in=int(net.inp(net.alive).sum()),
               t_eval=ev["t_total"])
    _gate_out(net, out)
    if test:
        out.update(vpt_inst_test=ev["vpt_inst_test"], vpt_inst_test_sd=ev["vpt_inst_test_sd"],
                   vpt_test=ev["vpt_test"], nrmse1_test=ev["nrmse1_test"])
    return out


# ---------------------------------------------------------------- task: POPGym (popauto / popcount)
POP_DEV_TEST_SEED = 2025              # fixed development stream for the reported test


def episode_pop(theta, spec, cfg, ep_seed, test=False):
    """Develop on a POPGym obs stream (own dev seed, labels unused), freeze, ridge one-vs-all on
    the net state at answer steps. Training: episodes from the episode's data seed, score = val
    accuracy. test=True: fixed dev stream POP_DEV_TEST_SEED, fixed episodes P.POP_SEED, reports
    test accuracy / mean episode reward and the step-0 (seed net, readout only) score."""
    from evo_devo_net.tasks2 import popgym_tasks as P
    dseed, rseed = (POP_DEV_TEST_SEED, P.POP_SEED) if test else data_seeds(ep_seed)
    Ld = cfg.auto_L                                 # development stream length
    Le = (cfg.auto_L if cfg.auto_L_test else 52) if test else cfg.auto_L
    nv = P.N_VAL if test else cfg.n_val
    net = Net(cfg, ep_seed)
    out = {}
    if test:
        f0, _ = net.frozen()
        r0 = P.evaluate_pop(f0, cfg.task, seed=rseed, test=True, starts=bool(cfg.stf), L=Le)
        out.update(step0_acc_test=r0["acc_test"], step0_reward_test=r0["reward_test"],
                   step0_N=net.N)
    if cfg.stf:                                     # u resets at each POPGym episode start
        u_dev, st_dev = P.dev_stream(cfg.task, cfg.T_d, dseed, with_starts=True, L=Ld)
        net.develop(theta, spec, u_dev, starts=st_dev)
    else:
        u_dev = P.dev_stream(cfg.task, cfg.T_d, dseed, L=Ld)
        net.develop(theta, spec, u_dev)
    net.frozen_flag = True                          # scoring: any write asserts
    f, fwd_step = net.frozen()
    ev = P.evaluate_pop(f, cfg.task, seed=rseed, test=test, starts=bool(cfg.stf), n_val=nv, L=Le,
                        fit_alpha=0.0 if test else cfg.fit_alpha)
    fwd = net.cnt["fwd"] + fwd_step * ev["T"]
    learn = net.cnt["obs"] + net.cnt["pol"]
    out["depth_strong"] = strong_depth(net)
    out["lineage_max"] = int(net.depth[net.alive].max())
    if cfg.gate_syn:
        Af = net.alive[:, None] & (net.src < net.cap)
        out.update(n_gate_syn=int((net.gt[Af] == 1).sum()), n_gate_wired=net.cnt["n_gate_syn_wired"])
    if cfg.stf:
        E_ = net.edges()
        out.update(fwd_stf=net.cnt["fwd_stf"] + 10 * E_ * ev["T"], fwd_dev_stf=net.cnt["fwd_stf"],
                   fwd_step_nostf=fwd_step - 10 * E_,
                   U_mean=float(net.Uf[net.alive][net.src[net.alive] < net.cap].mean()) if E_ else 1.0,
                   tau_mean=float(net.tf[net.alive][net.src[net.alive] < net.cap].mean()) if E_ else 1.0)
    out.update(score=ev["acc_val"], acc_val=ev["acc_val"], alpha=ev["alpha"], N=net.N,
               E=net.edges(), fwd=fwd, fwd_dev=net.cnt["fwd"], fwd_step=fwd_step,
               obs=net.cnt["obs"], pol=net.cnt["pol"], learn=learn, readout=ev["readout_flops"],
               calls=net.cnt["calls"], ops=net.cnt["ops"].tolist(), fail=net.cnt["fail"],
               obs_syn=net.cnt["obs_syn"], pol_syn=net.cnt["pol_syn"], n_syn=net.cnt["n_syn"],
               syn_ops=net.cnt["syn_ops"].tolist(),
               leak_mean=float(net.a[net.alive].mean()), n_in=int(net.inp(net.alive).sum()))
    _gate_out(net, out)
    if test:
        out.update(acc_test=ev["acc_test"], reward_test=ev["reward_test"],
                   majority_test=ev["majority_test"])
    return out


# ---------------------------------------------------------------- task: in-context regression
ICL_DEV_TEST_SEED = 2026              # fixed development stream for the reported test


def episode_icl(theta, spec, cfg, ep_seed, test=False):
    """Develop on a stream of in-context-regression episodes (own dev seed, concatenated, targets
    unused; stf: u resets at episode starts), freeze, run every readout episode from x = 0 and fit
    a ridge readout on the state at the query step. Training: episodes from the episode's data
    seed, score = -NMSE on val. test=True: fixed dev stream ICL_DEV_TEST_SEED, fixed episodes
    I.ICL_SEED; reports test NMSE and the step-0 (seed net, readout only) test NMSE."""
    from evo_devo_net.tasks2 import icl as I
    dseed, rseed = (ICL_DEV_TEST_SEED, I.ICL_SEED) if test else data_seeds(ep_seed)
    d, k = cfg.icl_d, cfg.icl_k
    net = Net(cfg, ep_seed)
    out = {}
    if test:
        q0, _ = net.frozen_query()
        r0 = I.evaluate_icl(q0, seed=rseed, test=True, d=d, k=k)
        out.update(step0_nmse_test=r0["nmse_test"], step0_nmse_val=r0["nmse_val"], step0_N=net.N)
    if cfg.stf:
        u_dev, st_dev = I.dev_stream(cfg.T_d, dseed, d, k, with_starts=True)
        net.develop(theta, spec, u_dev, starts=st_dev)
    else:
        net.develop(theta, spec, I.dev_stream(cfg.T_d, dseed, d, k))
    net.frozen_flag = True                          # scoring: any write asserts
    q, fwd_step = net.frozen_query()
    ev = I.evaluate_icl(q, seed=rseed, test=test, d=d, k=k,
                        fit_alpha=0.0 if test else cfg.fit_alpha)
    fwd = net.cnt["fwd"] + fwd_step * ev["T"]
    learn = net.cnt["obs"] + net.cnt["pol"]
    out["depth_strong"] = strong_depth(net)
    out["lineage_max"] = int(net.depth[net.alive].max())
    if cfg.gate_syn:
        Af = net.alive[:, None] & (net.src < net.cap)
        out.update(n_gate_syn=int((net.gt[Af] == 1).sum()), n_gate_wired=net.cnt["n_gate_syn_wired"])
    if net.vec:                                     # input synapses (not counted in E)
        out["E_in"] = int((net.wu[net.alive] != 0).sum())
    if net.ig:
        out["E_in_gate"] = int(((net.gtu[net.alive] == 1) & (net.wu[net.alive] != 0)).sum())
        out["in_flips"] = net.cnt_in_flip
    out.update(score=-ev["nmse_val"], nmse_val=ev["nmse_val"], alpha=ev["alpha"], N=net.N,
               E=net.edges(), fwd=fwd, fwd_dev=net.cnt["fwd"], fwd_step=fwd_step,
               obs=net.cnt["obs"], pol=net.cnt["pol"], learn=learn, readout=ev["readout_flops"],
               calls=net.cnt["calls"], ops=net.cnt["ops"].tolist(), fail=net.cnt["fail"],
               obs_syn=net.cnt["obs_syn"], pol_syn=net.cnt["pol_syn"], n_syn=net.cnt["n_syn"],
               syn_ops=net.cnt["syn_ops"].tolist(),
               leak_mean=float(net.a[net.alive].mean()), n_in=int(net.inp(net.alive).sum()))
    _gate_out(net, out)
    if test:
        out["nmse_test"] = ev["nmse_test"]
    return out


# ---------------------------------------------------------------- task: bounded Dyck
DYCK_DEV_TEST_SEED = 2027             # fixed development stream for the reported test


def episode_dyck(theta, spec, cfg, ep_seed, test=False):
    """As episode_icl, on bounded Dyck (tasks2/dyck.py): develop on concatenated Dyck episodes
    (own dev seed, targets unused; stf: u resets at episode starts), freeze, run every readout
    episode from x = 0, one-vs-all ridge on the final state. Training: score = val accuracy.
    test=True: fixed dev stream DYCK_DEV_TEST_SEED, fixed episodes D.DYCK_SEED; reports test
    accuracy and the step-0 (seed net, readout only) test accuracy."""
    from evo_devo_net.tasks2 import dyck as D
    dseed, rseed = (DYCK_DEV_TEST_SEED, D.DYCK_SEED) if test else data_seeds(ep_seed)
    kmT = (cfg.dyck_k, cfg.dyck_m, cfg.dyck_T)
    net = Net(cfg, ep_seed)
    out = {}
    if test:
        q0, _ = net.frozen_query()
        r0 = D.evaluate_dyck(q0, rseed, True, *kmT)
        out.update(step0_acc_test=r0["acc_test"], step0_acc_val=r0["acc_val"], step0_N=net.N)
    if cfg.stf:
        u_dev, st_dev = D.dev_stream(cfg.T_d, dseed, *kmT, with_starts=True)
        net.develop(theta, spec, u_dev, starts=st_dev)
    else:
        net.develop(theta, spec, D.dev_stream(cfg.T_d, dseed, *kmT))
    net.frozen_flag = True                          # scoring: any write asserts
    q, fwd_step = net.frozen_query()
    ev = D.evaluate_dyck(q, rseed, test, *kmT, fit_alpha=0.0 if test else cfg.fit_alpha)
    fwd = net.cnt["fwd"] + fwd_step * ev["T"]
    learn = net.cnt["obs"] + net.cnt["pol"]
    out["depth_strong"] = strong_depth(net)
    out["lineage_max"] = int(net.depth[net.alive].max())
    if cfg.gate_syn:
        Af = net.alive[:, None] & (net.src < net.cap)
        out.update(n_gate_syn=int((net.gt[Af] == 1).sum()), n_gate_wired=net.cnt["n_gate_syn_wired"])
    if net.vec:                                     # input synapses (not counted in E)
        out["E_in"] = int((net.wu[net.alive] != 0).sum())
    if net.ig:
        out["E_in_gate"] = int(((net.gtu[net.alive] == 1) & (net.wu[net.alive] != 0)).sum())
        out["in_flips"] = net.cnt_in_flip
    out.update(score=ev["acc_val"], acc_val=ev["acc_val"], alpha=ev["alpha"], N=net.N,
               E=net.edges(), fwd=fwd, fwd_dev=net.cnt["fwd"], fwd_step=fwd_step,
               obs=net.cnt["obs"], pol=net.cnt["pol"], learn=learn, readout=ev["readout_flops"],
               calls=net.cnt["calls"], ops=net.cnt["ops"].tolist(), fail=net.cnt["fail"],
               obs_syn=net.cnt["obs_syn"], pol_syn=net.cnt["pol_syn"], n_syn=net.cnt["n_syn"],
               syn_ops=net.cnt["syn_ops"].tolist(),
               leak_mean=float(net.a[net.alive].mean()), n_in=int(net.inp(net.alive).sum()))
    _gate_out(net, out)
    if test:
        out.update(acc_test=ev["acc_test"], majority_test=ev["majority_test"])
    return out


# ---------------------------------------------------------------- task: char-level LM
CHARLM_DEV_TEST_SEED = 2031           # fixed development stream for the reported test


def episode_charlm(theta, spec, cfg, ep_seed, test=False, post=None, ridge=True):
    """Develop on T_d one-hot chars (tasks2/charlm.py, own dev seed), freeze, run the frozen net from
    x = 0 on the readout segments, ridge to the next char. Training: data from the episode's data
    seed, score = val accuracy. test=True: fixed dev stream CHARLM_DEV_TEST_SEED, fixed segments
    CL.CHARLM_SEED; reports test acc / bpc and the step-0 (seed net, readout only) test acc.
    post(net, out): called on the frozen developed net after scoring (--fit-refine, train_devnet);
    ridge=False skips the ridge readout (score NaN until post sets it; no readout flops)."""
    from evo_devo_net.tasks2 import charlm as CL
    dseed, rseed = (CHARLM_DEV_TEST_SEED, CL.CHARLM_SEED) if test else data_seeds(ep_seed)
    net = Net(cfg, ep_seed)
    out = {}
    if test:
        s0, _ = net.frozen()
        r0 = CL.evaluate_charlm(s0, rseed, True)
        out.update(step0_acc_test=r0["acc_test"], step0_bpc_test=r0["bpc_test"], step0_N=net.N)
    U = CL.dev_stream(cfg.T_d, dseed)
    net.develop(theta, spec, U)
    net.frozen_flag = True                          # scoring: any write asserts
    sf, fwd_step = net.frozen()
    nan = float("nan")
    ev = (CL.evaluate_charlm(sf, rseed, test) if ridge else
          dict(acc_val=nan, bpc_val=nan, alpha=nan, temp=nan, T=0, readout_flops=0.0, acc_test=nan,
               bpc_test=nan))
    _common_out(net, cfg, out)
    out.update(score=ev["acc_val"], acc_val=ev["acc_val"], bpc_val=ev["bpc_val"], alpha=ev["alpha"],
               temp=ev["temp"], fwd=net.cnt["fwd"] + fwd_step * ev["T"], fwd_step=fwd_step,
               readout=ev["readout_flops"], in_active=net.input_active_frac(U))
    if cfg.in_layout != "full":
        out["coverage"] = net.retino_coverage()
    if test:
        out.update(acc_test=ev["acc_test"], bpc_test=ev["bpc_test"])
    if post is not None:
        post(net, out)
    return out


# ---------------------------------------------------------------- task: sequential (p/f)MNIST
SMNIST_DEV_TEST_SEED = 2032           # fixed development stream for the reported test


def episode_smnist(theta, spec, cfg, ep_seed, test=False):
    """Develop on T_d pixels (tasks2/smnist.py dev_stream, own dev seed, no resets), freeze, run the
    frozen net on each image from x = 0, ridge on [final, mean] state (10 classes). Training: data
    from the episode's data seed, score = val accuracy. test=True: fixed dev stream
    SMNIST_DEV_TEST_SEED, fixed readout seed SM.SMNIST_SEED, full 10k test; also step-0 (seed net,
    readout only) acc_test. --task multi: one SEPARATE development per member of cfg.tasks with the
    same genome and seeds (each on its own task stream); score = mean member val accuracy; counts
    summed over members; per-member scores as acc_val_<task> / acc_test_<task>."""
    from evo_devo_net.tasks2 import smnist as SM
    dseed, rseed = (SMNIST_DEV_TEST_SEED, SM.SMNIST_SEED) if test else data_seeds(ep_seed)
    tasks = [t for t in cfg.tasks.split(",") if t] if cfg.task == "multi" else [cfg.task]
    out, agg = {}, dict(fwd=0.0, readout=0.0, fwd_dev=0.0, obs=0.0, pol=0.0, learn=0.0, calls=0,
                         obs_syn=0.0, pol_syn=0.0, n_syn=0)
    vals, tests, s0 = [], [], []
    for task in tasks:
        net = Net(cfg, ep_seed)
        if test:
            q0, f0 = net.frozen_query(mean=True)
            r0 = SM.evaluate_smnist(q0, task, rseed, True)
            s0.append(r0["acc_test"])
            out[f"step0_acc_test_{task}"] = r0["acc_test"]
            out["step0_N"] = net.N
        net.develop(theta, spec, SM.dev_stream(task, cfg.T_d, dseed))
        net.frozen_flag = True                      # scoring: any write asserts
        q, fwd_step = net.frozen_query(mean=True)
        ev = SM.evaluate_smnist(q, task, rseed, test)
        o = {}
        _common_out(net, cfg, o)
        nA = o["N"]
        rd = ev["readout_flops"] + nA * ev["T"]     # ridge + mean-state accumulation
        out[f"acc_val_{task}"] = ev["acc_val"]
        out[f"N_{task}"] = nA
        vals.append(ev["acc_val"])
        if test:
            out[f"acc_test_{task}"] = ev["acc_test"]
            tests.append(ev["acc_test"])
        agg["fwd"] += net.cnt["fwd"] + fwd_step * ev["T"]
        agg["readout"] += rd
        for k in ("fwd_dev", "obs", "pol", "learn", "calls", "obs_syn", "pol_syn", "n_syn", "gate_evals",
                  "gate_fires", "gate_fl", "hn_steps"):
            if k in o:
                agg[k] = agg.get(k, 0) + o[k]
        if task == tasks[0]:
            out.update(o)
            out.update(fwd_step=fwd_step, alpha=ev["alpha"])
    out.update(agg)
    out.update(score=float(np.mean(vals)), acc_val=float(np.mean(vals)))
    if test:
        out.update(acc_test=float(np.mean(tests)), step0_acc_test=float(np.mean(s0)))
    return out


# ---------------------------------------------------------------- task: Spiking Heidelberg Digits
SHD_DEV_TEST_SEED = 2033              # fixed development stream for the reported test


def shd_query(net, chunk=256, batched=True):
    """query_fn(U (B, T, 700)) -> [final state, mean state] (B, 2 n k) of the frozen net from x = 0
    and fwd flops per copy-step. Plain / gate-syn / mi / twocomp: Net.frozen_query(mean=True)
    (batched). EVOLVED NEURON (--nm-k): Net.frozen() run per sample (all k state channels), same
    forward as in development. The mean accumulation (n k per copy-step) is NOT in the returned
    flops: the caller counts it as readout."""
    if not net.nm:
        return net.frozen_query(chunk=chunk, mean=True)
    sf, fs = net.frozen()
    if batched and net.vec:
        return _nm_query_batched(net, min(chunk, 250)), fs

    def q(U):
        out = []
        for u in np.asarray(U, np.float64):
            X = sf(u)
            out.append(np.concatenate([X[-1], X.mean(0)]))
        return np.asarray(out)
    return q, fs


def _nm_query_batched(net, chunk):
    """Batched twin of Net._frozen_nm + _nm_core for many samples at once: same forward, same result up to
    float rounding (tests/test_nm_batched.py); wall-clock speed only, flops are counted by the caller as before."""
    import scipy.sparse as sp
    c, k, P, act = net.cfg, net.cfg.nm_k, net.nmp, NM_ACTS[net.cfg.nm_act]
    A = np.flatnonzero(net.alive)
    n = len(A)
    idx = np.full(net.cap + 1, -1)
    idx[A] = np.arange(n)
    S, W = idx[net.src[A]], net.w[A]
    r, j = np.nonzero(S >= 0)
    w, src = W[r, j].copy(), S[r, j]
    g = net.gt[A][r, j] == 1 if c.gate_syn else np.zeros(len(r), bool)
    t1 = (net.tct[A][r, j] == 1) & ~g if k > 1 else np.zeros(len(r), bool)

    def mat(m):
        return sp.csr_matrix((w[m], (r[m], src[m])), shape=(n, n))
    M0, M1 = mat(~t1 & ~g), mat(t1)
    wu = net.wu[A].copy()
    gi = (net.gtu[A] == 1) & (wu != 0) if net.ig else np.zeros(wu.shape, bool)
    Wu = sp.csr_matrix(np.where(gi, 0.0, wu))
    rg, wg, sg = r[g], w[g][:, None], src[g]
    ri, ci = np.nonzero(gi)
    wi = wu[ri, ci][:, None]
    Ig = sp.csr_matrix((np.ones(len(rg)), (rg, np.arange(len(rg)))), shape=(n, len(rg)))
    Ii = sp.csr_matrix((np.ones(len(ri)), (ri, np.arange(len(ri)))), shape=(n, len(ri)))
    ac = np.empty((n, 1, k))
    ac[:, 0, 0] = net.a[A]
    if k > 1:
        ac[:, 0, 1:] = np.clip(P["lam"][1:] * net.rr[A][:, None], 0.0, 1.0)
    b = net.b[A][:, None].copy()

    def run(U):
        B, T = U.shape[:2]
        X, tot = np.zeros((n, B, k)), np.zeros((n, B, k))
        for t in range(T):
            msg, u = X @ P["gv"], U[:, t].T
            drive = M0 @ msg + Wu @ u
            if len(rg):                                     # product of sigmoids = exp(-sum log(1 + e^-z))
                drive = drive * np.exp(-(Ig @ np.logaddexp(0.0, -wg * msg[sg])))
            if len(ri):
                drive = drive * np.exp(-(Ii @ np.logaddexp(0.0, -wi * u[ci])))
            In = np.zeros((n, B, k))
            In[:, :, 0] = drive + b
            if k > 1:
                In[:, :, k - 1] += M1 @ msg
            Z = In @ P["Ain"] + X @ P["Arec"] + (X @ P["U1"]) * (In @ P["U2"]) + P["cb"]
            X = (1 - ac) * X + ac * act(Z)
            tot += X
        return np.hstack([Y.transpose(1, 0, 2).reshape(B, n * k) for Y in (X, tot / T)])

    def q(U):
        U = np.asarray(U, np.float64)
        return np.vstack([run(U[i:i + chunk]) for i in range(0, len(U), chunk)])
    return q


def episode_shd(theta, spec, cfg, ep_seed, test=False):
    """Develop on T_d binned SHD frames (tasks2/shd.py dev_stream: fit-pool samples concatenated, own
    dev seed, no resets), freeze, run the frozen net on each sample from x = 0, ridge on [final, mean]
    state (20 classes). Training: N_FIT / N_VAL samples from the episode's data seed, score = val
    accuracy (speaker-held-out val pool). test=True: fixed dev stream SHD_DEV_TEST_SEED, ridge on the
    whole fit pool, alpha on the whole val pool, full test file; also step-0 (seed net, readout
    only) acc_test."""
    from evo_devo_net.tasks2 import shd as SH
    dseed, rseed = (SHD_DEV_TEST_SEED, SH.SHD_SEED) if test else data_seeds(ep_seed)
    net = Net(cfg, ep_seed)
    out = {}
    if test:
        q0, _ = shd_query(net)
        r0 = SH.evaluate_shd(q0, rseed, True)
        out.update(step0_acc_test=r0["acc_test"], step0_N=net.N)
    net.develop(theta, spec, SH.dev_stream(cfg.T_d, dseed), starts=TK.clip_starts(net, SH))
    net.frozen_flag = True                          # scoring: any write asserts
    q, fwd_step = shd_query(net)
    ev = SH.evaluate_shd(q, rseed, test)
    _common_out(net, cfg, out)
    k = cfg.nm_k if net.nm else 1
    out.update(score=ev["acc_val"], acc_val=ev["acc_val"], alpha=ev["alpha"], fwd_step=fwd_step,
               fwd=net.cnt["fwd"] + fwd_step * ev["T"],
               readout=ev["readout_flops"] + out["N"] * k * ev["T"])   # ridge + mean accumulation
    if test:
        out["acc_test"] = ev["acc_test"]
    return out


def episode_seqcls(theta, spec, cfg, ep_seed, test=False):
    """--task seqcls (--tasks shd,gsc): one SEPARATE development per member task with the same genome
    and seeds, each on its own input stream (in_vec input synapses sized to the member's din; the
    policy never sees din), each scored as episode_shd does (dev net + ridge on [final, mean] state;
    tasks2/shd.evaluate_ds). Fitness = mean over members of the normalised val accuracy
    (acc_val - RAND) / (BP - RAND), refs fixed in tasks2/seqcls.REFS. Counts summed over members;
    per-member acc_val_<t>, [acc_test_<t>, step0_acc_test_<t>], N_<t>, norm_<t>."""
    import dataclasses
    from evo_devo_net.tasks2 import seqcls as SQ
    from evo_devo_net.tasks2 import shd as SH
    dseed, rseed0 = (SHD_DEV_TEST_SEED, SH.SHD_SEED) if test else data_seeds(ep_seed)
    out, agg = {}, dict(fwd=0.0, readout=0.0)
    sv, st = [], []
    for j, t in enumerate(SQ.members(cfg.tasks)):
        M = SQ.module(t)
        c = dataclasses.replace(cfg, task=t)
        rseed = getattr(M, "GSC_SEED", rseed0) if (test and t.startswith("gsc")) else rseed0
        net = Net(c, ep_seed)
        if test:
            q0, _ = shd_query(net)
            out[f"step0_acc_test_{t}"] = SH.evaluate_ds(M, q0, rseed, True)["acc_test"]
            out["step0_N"] = net.N
        net.develop(theta, spec, M.dev_stream(c.T_d, dseed), starts=TK.clip_starts(net, M))
        net.frozen_flag = True                      # scoring: any write asserts
        q, fwd_step = shd_query(net)
        ev = SH.evaluate_ds(M, q, rseed, test, n_fit=None if test else (cfg.sq_fit or None),
                            n_val=None if test else (cfg.sq_val or None))
        o = {}
        _common_out(net, c, o)
        k = c.nm_k if net.nm else 1
        agg["fwd"] += net.cnt["fwd"] + fwd_step * ev["T"]
        agg["readout"] += ev["readout_flops"] + o["N"] * k * ev["T"]
        out.update({f"acc_val_{t}": ev["acc_val"], f"N_{t}": o["N"], f"E_{t}": o["E"],
                    f"norm_{t}": SQ.norm(t, ev["acc_val"])})
        out.setdefault("learn_by_task", {})[t] = (o["learn"], o["fwd_plain"])
        out.setdefault("clip_fwd", 0.0)
        out["clip_fwd"] += fwd_step * ev["T"]               # forward passes of the scored clips (part of fwd)
        sv.append(SQ.norm(t, ev["acc_val"]))
        if test:
            out[f"acc_test_{t}"] = ev["acc_test"]
            st.append(SQ.norm(t, ev["acc_test"], test=True))
        if j == 0:
            out.update(o)
            out.update(fwd_step=fwd_step, alpha=ev["alpha"])
        else:
            for kk in ("fwd_dev", "obs", "pol", "learn", "calls", "obs_syn", "pol_syn", "n_syn", "gate_evals",
                       "gate_fires", "gate_fl", "hn_steps") + (tuple(z for z in o if z.startswith("offer_")) if net.tk
                                                               else ()):
                if kk in o:
                    out[kk] = out.get(kk, 0) + o[kk]
            if net.lk:
                out["look"] = LK.merge([out["look"], o["look"]])
            if net.rg:
                out["reach"] = RG.merge([out["reach"], o["reach"]])
    out.update(agg)
    out.update(score=float(np.mean(sv)), acc_val=float(np.mean(sv)))
    if test:
        out.update(acc_test=float(np.mean(st)), step0_acc_test=float("nan"))
    return out


# ---------------------------------------------------------------- task: delayed n-bit parity
PARITY_DEV_TEST_SEED = 2028           # fixed development stream for the reported test


def _common_out(net, cfg, out):
    out["depth_strong"] = strong_depth(net)
    out["lineage_max"] = int(net.depth[net.alive].max())
    if cfg.gate_syn:
        Af = net.alive[:, None] & (net.src < net.cap)
        out.update(n_gate_syn=int((net.gt[Af] == 1).sum()), n_gate_wired=net.cnt["n_gate_syn_wired"])
    if net.vec:                                     # input synapses (not counted in E)
        out["E_in"] = int((net.wu[net.alive] != 0).sum())
    if net.ig:
        out["E_in_gate"] = int(((net.gtu[net.alive] == 1) & (net.wu[net.alive] != 0)).sum())
        out["in_flips"] = net.cnt_in_flip
    # fwd_plain: development forward with the plain 8-flop HN, the denominator of --max-learn (a dearer HN model must not relax the limit)
    out.update(N=net.N, E=net.edges(), fwd_dev=net.cnt["fwd"], fwd_plain=net.cnt["fwd"] - net.cnt["fwd_hn"], obs=net.cnt["obs"],
               pol=net.cnt["pol"], learn=net.cnt["obs"] + net.cnt["pol"], calls=net.cnt["calls"],
               ops=net.cnt["ops"].tolist(), fail=net.cnt["fail"], obs_syn=net.cnt["obs_syn"],
               pol_syn=net.cnt["pol_syn"], n_syn=net.cnt["n_syn"],
               syn_ops=net.cnt["syn_ops"].tolist(),
               leak_mean=float(net.a[net.alive].mean()), n_in=int(net.inp(net.alive).sum()))
    _gate_out(net, out)
    if net.lk:
        out["look"] = LK.stats(net)
    if net.rg:
        out["reach"] = RG.stats(net)


def episode_parity(theta, spec, cfg, ep_seed, test=False):
    """As episode_dyck, on delayed n-bit parity (tasks2/parity.py): develop on concatenated parity
    episodes (own dev seed, targets unused), freeze, final-state ridge (2 classes), val accuracy.
    test=True: fixed dev stream PARITY_DEV_TEST_SEED, fixed episodes Q.PARITY_SEED; reports test
    accuracy and the step-0 (seed net, readout only) test accuracy."""
    from evo_devo_net.tasks2 import parity as Q
    dseed, rseed = (PARITY_DEV_TEST_SEED, Q.PARITY_SEED) if test else data_seeds(ep_seed)
    nT = (cfg.par_n, cfg.par_tau, cfg.par_T)
    net = Net(cfg, ep_seed)
    out = {}
    if test:
        q0, _ = net.frozen_query()
        r0 = Q.evaluate_parity(q0, rseed, True, *nT)
        out.update(step0_acc_test=r0["acc_test"], step0_acc_val=r0["acc_val"], step0_N=net.N)
    u_dev, st_dev = Q.dev_stream(cfg.T_d, dseed, *nT, with_starts=True)
    net.develop(theta, spec, u_dev[:, 0], starts=st_dev if cfg.stf else None)  # scalar input
    net.frozen_flag = True                          # scoring: any write asserts
    q, fwd_step = net.frozen_query()
    ev = Q.evaluate_parity(q, rseed, test, *nT, fit_alpha=0.0 if test else cfg.fit_alpha)
    _common_out(net, cfg, out)
    out.update(score=ev["acc_val"], acc_val=ev["acc_val"], alpha=ev["alpha"],
               fwd=net.cnt["fwd"] + fwd_step * ev["T"], fwd_step=fwd_step,
               readout=ev["readout_flops"])
    if test:
        out.update(acc_test=ev["acc_test"], majority_test=ev["majority_test"])
    return out


# ---------------------------------------------------------------- task: food/poison foraging
FORAGE_DEV_TEST_SEED = 2030           # fixed development stream for the reported test


def episode_forage(theta, spec, cfg, ep_seed, test=False):
    """Develop on concatenated exploration-driven foraging trials (tasks2/forage.py; own dev seed,
    teacher unused), freeze, fit the ridge steering readout on exploration trials and score the
    frozen net CLOSED LOOP (each trial from x = 0). Training: trials from the episode's data seed,
    score = mean val trial score. test=True: fixed dev stream FORAGE_DEV_TEST_SEED, fixed trials
    FO.FORAGE_SEED; reports test score, fit R^2 and the step-0 (seed net, readout only) test score."""
    from evo_devo_net.tasks2 import forage as FO
    dseed, rseed = (FORAGE_DEV_TEST_SEED, FO.FORAGE_SEED) if test else data_seeds(ep_seed)
    net = Net(cfg, ep_seed)
    out = {}
    if test:
        ms0, _ = net.frozen_batch()
        r0 = FO.evaluate_forage(ms0, rseed, True, mode=cfg.forage_mode)
        out.update(step0_score_test=r0["score_test"], step0_score_val=r0["score_val"],
                   step0_r2_val=r0["r2_val"], step0_N=net.N)
    u_dev, st_dev = FO.dev_stream(cfg.T_d, dseed, with_starts=True, mode=cfg.forage_mode)
    net.develop(theta, spec, u_dev, starts=st_dev if cfg.stf else None)
    net.frozen_flag = True                          # scoring: any write asserts
    ms, fwd_step = net.frozen_batch()
    ev = FO.evaluate_forage(ms, rseed, test, fit_alpha=0.0 if test else cfg.fit_alpha,
                            mode=cfg.forage_mode)
    _common_out(net, cfg, out)
    out.update(score=ev["score_val"], score_val=ev["score_val"], r2_val=ev["r2_val"],
               r2_cl_val=ev["r2_cl_val"], teacher_val=ev["teacher_val"], blind_val=ev["blind_val"],
               alpha=ev["alpha"], fwd=net.cnt["fwd"] + fwd_step * ev["T"], fwd_step=fwd_step,
               readout=ev["readout_flops"])
    if test:
        out.update({k: ev[k] for k in ("score_test", "score_test_sd", "r2_cl_test", "teacher_test",
                                       "blind_test")})
    return out


# ---------------------------------------------------------------- task: multi-task suite
SUITE_DEV_TEST_SEED = 2029            # fixed development stream for the reported test


def _member(cfg, task):
    """-> (episode generator (n, seed) -> U, evaluate(query_fn, seed, test, fit_alpha) -> (L_val,
    L_test or None, raw dict), fixed TEST data seed)."""
    from evo_devo_net.tasks2 import dyck as D
    from evo_devo_net.tasks2 import icl as I
    from evo_devo_net.tasks2 import parity as Q
    if task == "iclreg":
        a = (cfg.icl_d, cfg.icl_k)

        def ev(q, seed, test, fa):
            r = I.evaluate_icl(q, seed, test, *a, fit_alpha=fa)
            return r["nmse_val"], r.get("nmse_test"), r
        return (lambda n, sd: I.episodes(n, sd, *a)[0]), ev, I.ICL_SEED
    if task == "dyck":
        a = (cfg.dyck_k, cfg.dyck_m, cfg.dyck_T)

        def ev(q, seed, test, fa):
            r = D.evaluate_dyck(q, seed, test, *a, fit_alpha=fa)
            return 1 - r["acc_val"], (1 - r["acc_test"]) if test else None, r
        return (lambda n, sd: D.episodes(n, sd, *a)[0]), ev, D.DYCK_SEED
    a = (cfg.par_n, cfg.par_tau, cfg.par_T)

    def ev(q, seed, test, fa):
        r = Q.evaluate_parity(q, seed, test, *a, fit_alpha=fa)
        return 1 - r["acc_val"], (1 - r["acc_test"]) if test else None, r
    return (lambda n, sd: Q.episodes(n, sd, *a)[0]), ev, Q.PARITY_SEED


def _sub_seed(seed, j):
    return int(np.random.default_rng([int(seed) & ((1 << 62) - 1), 31, j]).integers(1 << 31))


def suite_dev_stream(cfg, Td, seed, with_starts=False):
    """Development input (Td, sum of member dims): whole episodes of the member tasks interleaved
    round-robin (member j from its own sub-seed of `seed`), each on its own channels (zeros on the
    others), targets unused. starts marks every episode start."""
    ts, dims = suite_tasks(cfg), suite_dims(cfg)
    off = np.concatenate([[0], np.cumsum(dims)])
    eps = [_member(cfg, t)[0](1, 0).shape[1] for t in ts]
    n = Td // sum(eps) + 1
    Us = [_member(cfg, t)[0](n, _sub_seed(seed, j)) for j, t in enumerate(ts)]
    parts, st = [], []
    for i in range(n):
        for j in range(len(ts)):
            P_ = np.zeros((eps[j], off[-1]))
            P_[:, off[j]:off[j + 1]] = Us[j][i]
            parts.append(P_)
            s_ = np.zeros(eps[j], bool)
            s_[0] = True
            st.append(s_)
    U = np.concatenate(parts)[:Td]
    return (U, np.concatenate(st)[:Td]) if with_starts else U


def _suite_score(q, cfg, N, seeds, test, fa):
    """Score query_fn q on every member. Returns (mean s, per-task dict, fwd steps, readout fl)."""
    from evo_devo_net.tasks2 import suite_ref as SR
    ts, dims = suite_tasks(cfg), suite_dims(cfg)
    off = np.concatenate([[0], np.cumsum(dims)])
    per, T, ro = {}, 0, 0.0
    for j, t in enumerate(ts):
        _, ev, _ = _member(cfg, t)

        def qj(U, j=j):
            Up = np.zeros(U.shape[:2] + (off[-1],))
            Up[..., off[j]:off[j + 1]] = U
            return q(Up)
        Lv, Lt, r = ev(qj, seeds[j], test, fa)
        key = SR.task_key(cfg, t)
        d = dict(L_val=Lv, s_val=SR.s_norm(key, N, Lv), L_rand=SR.l_rand(key, N),
                 L_gru=SR.L_REF[key], alpha=r["alpha"])
        if test:
            d.update(L_test=Lt, s_test=SR.s_norm(key, N, Lt))
        per[t] = d
        T += r["T"]
        ro += r["readout_flops"]
    return float(np.mean([per[t]["s_val"] for t in ts])), per, T, ro


def episode_suite(theta, spec, cfg, ep_seed, test=False):
    """One development on the interleaved suite stream (own dev seed; test: SUITE_DEV_TEST_SEED),
    freeze, score every member task with its own readout (training: val data from sub-seeds of the
    episode's data seed; test: each member's fixed TEST seed). score = mean per-task s (val).
    test=True also reports test losses / s and the step-0 (seed net, readout only) test losses."""
    dseed, rseed = (SUITE_DEV_TEST_SEED, None) if test else data_seeds(ep_seed)
    ts = suite_tasks(cfg)
    seeds = ([_member(cfg, t)[2] for t in ts] if test
             else [_sub_seed(rseed, 100 + j) for j in range(len(ts))])
    net = Net(cfg, ep_seed)
    out = {}
    if test:
        q0, _ = net.frozen_query()
        m0, p0, _, _ = _suite_score(q0, cfg, net.N, seeds, True, 0.0)
        out.update(step0_per={t: (p0[t]["L_test"], p0[t]["s_test"]) for t in ts},
                   step0_s_test=float(np.mean([p0[t]["s_test"] for t in ts])), step0_N=net.N)
    if cfg.stf:
        u_dev, st_dev = suite_dev_stream(cfg, cfg.T_d, dseed, with_starts=True)
        net.develop(theta, spec, u_dev, starts=st_dev)
    else:
        net.develop(theta, spec, suite_dev_stream(cfg, cfg.T_d, dseed))
    net.frozen_flag = True                          # scoring: any write asserts
    q, fwd_step = net.frozen_query()
    m, per, T, ro = _suite_score(q, cfg, net.N, seeds, test, 0.0 if test else cfg.fit_alpha)
    _common_out(net, cfg, out)
    out.update(score=m, s_val=m, per=per, fwd=net.cnt["fwd"] + fwd_step * T, fwd_step=fwd_step,
               readout=ro)
    if test:
        out["s_test"] = float(np.mean([per[t]["s_test"] for t in ts]))
    return out
