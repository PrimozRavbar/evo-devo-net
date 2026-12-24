"""One Genome episode: regrow the net from the fixed seed, growth phase (policy decides, not scored),
then scoring phase (net frozen, forward only). Score = scoring return - c_axon * n_axons."""
from __future__ import annotations

from dataclasses import dataclass, asdict

import time

import numpy as np

from .body import CMD_OBS, CRIP_OPS, CRIP_SEG, Body, cmd_targets, cripple_schedule, push_schedule
from .net import (CONTACT_NEVER, CONTACT_REF, contact_trigger)
from .net import (SENSOR, SF_HEADS, HNID_DIM, HNID_T, N_OPS_RF, RF_RADII, RF_RMAX, RF_WIRE, lat_obs, rf_wire_apply)
from .net import (BUNDLE, ELIG_OBS, ELIG_RATE, EV_BIRTH, KEY_DIM, M_DIM, MULTI_CAP, N_OPS, N_OPS_ALL, N_OPS_TOT, N_SLOTS, OBS_DIM,
                  OBS_MORPH, SLEEP, Net, apply_ops, birth1e_trigger, build_obs, elig_obs, elig_update, ema_update, wake_events)
from .policy import PolicySpec, hash_uniform
from .iotag import check_newborn, check_no_child_tag


@dataclass
class GameConfig:
    H: int = 16                    # grid rows (sensor row 0 -> motor row H-1)
    W: int = 1024                  # grid columns  (N cap = H * W)
    R: int = 2                     # neighbourhood radius (wire / divide / local stats)
    FI: int = 32                   # fan-in cap
    FO: int = 32                   # fan-out cap
    n_hidden0: int = 16            # hidden HNs in the seed
    T_g: int = 500                 # growth steps (body runs, not scored)
    T_s: int = 1000                # scoring steps (frozen net)
    K: int = 40                    # each HN decides every K steps, staggered by place index
    hidden: int = 12               # policy trunk width
    c_axon: float = 1e-5           # fixed cost per axon in the score
    c_dec: float = 1e-5            # fixed cost per policy decision in the score
    ema_rate: float = 0.2          # HN activity stats (observation only), updated every ema_stride steps
    ema_stride: int = 5
    dopa_rate: float = 0.01        # reward EMA for dopamine (fixed, reset each episode)
    det: int = 0                   # 1: deterministic development (argmax op/slot/dir, no amount noise); exploration only via ES perturbation
                                   # 2: Gumbel uniforms keyed on (run_seed, cell, t) only (same every episode and pair), no amount noise
    run_seed: int = -1             # det=2 key; -1: set to --seed by train_genome
    pools: int = 0                 # 1: sensor/motor rows with body map (role by row at birth; motor j = mean of its block)
    sensor_span: int = 272         # pools: columns of the sensor map (17 blocks)
    motor_span: int = 96           # pools: columns of the motor pools (6 blocks)
    norm: int = 0                  # 1: hidden x = tanh(sum w x / sqrt(max(k, 1)) + b), k = fan-in
    motor_mean: int = 0            # 1: motor x = clip(mean of w x over its inputs, -1, 1); motor fan-in cap FI_motor
    FI_motor: int = 256            # motor fan-in cap (used with motor_mean)
    motor_units: int = 0           # 1: every live HN in the motor row is a motor unit of its column block; torque_j = clip(sum x / MU_SCALE)
    mu_span: int = 3072            # motor_units: columns of the 6 motor blocks (centred)
    unit_noise: float = 0.0        # S > 0: hidden/motor outputs + S N(0,1) every step (episode-seed keyed; pair shares)
    rf_sensors: int = 0            # 1: live row-0 HNs in the rf span are sensors of block i: exp(-(o_i - c)^2 / 0.02)
    rf_span: int = 1088            # rf_sensors: 17 blocks of 64 columns, centred
    morph: int = 0                 # 1: position + 2-chemical field (SECRETE), type state m (SET_STATE, child m = decision output), key-ranked WIRE
    pop: int = 0                   # 1: row 0 = sensor units (column c reads sensor (c-cx+8) mod 17), row H-1 = motor units ((c-cx+3) mod 6); torque_j = clip(mean x of block j)
    pop_noise: float = 0.0         # pop: every HN output + S N(0,1) (episode-seed keyed; pair shares); train_genome sets pop=1 if S > 0
    multi_divide: int = 0          # 1: DIVIDE makes ceil(12 (amount + 1)) children (cap 24), fixed fill order
    sleep: int = 0                 # 1: extra op SLEEP(amount): next decision after round(K * 2^(3 (amount + 1))) steps (K..64K);
                                   #    early wake (next step) on local events only; event-driven bucket scheduler
    sched: str = "k"               # "k": every K steps, staggered; "birth2": each HN decides at its first step (seed: t=0,
                                   #    child: birth step + 1) and t2 steps later, then never again (bucket queue)
    t2: int = 100                  # birth2: gap between an HN's two decisions ("birth1": one decision only, at that first step)
    syn_fail: float = 0.0          # q > 0: at scoring start each live axon is silenced for the whole scoring phase with prob q
                                   #    (hash(ep_seed, src, dst, born_src, born_dst); pair shares; still counted in fan-in divisors)
    hn_fail: float = 0.0           # p > 0: at scoring start each hidden-role HN outputs 0 for the scoring phase with prob p
                                   #    (hash(ep_seed, cell, born); all its outgoing axons gated); gate ops in rule_fl (learning side)
    dr: float = 0.0                # D > 0: per-episode body randomization (body.py DR_RANGE, log-range x D/0.3), keyed on
                                   #    [ep_seed, 7] (pair-shared), growth + scoring; never observed; draws/writes in rule_fl
    push: int = 0                  # K > 0: K torso pushes per scoring phase (body.push_schedule, keyed on ep seed, pair-shared),
                                   #    xfrc for 1 body step (5 frames) then zeroed; schedule + set/clear ops in rule_fl
    bundle: int = BUNDLE           # WIRE: max axons per decision
    w_max: float = 3.0             # weight bound Wm (fixed); EDIT_W step, WIRE weight and the own-axon weight obs scale by Wm / 3
    fan_out: int = 0               # Fo > 0: fan-out cap Fo (replaces FO); 0: FO unchanged
    binary: int = 0                # 1 (needs pools): hidden x = sign(sum w x + b), sign(0)=0; sensor unit c = sign(obs_n - theta_c),
                                   #    theta_c fixed hash of cell in [-2 sd, 2 sd]; motor x = clip(mean of w x over live inputs)
    periph_noise: float = 0.0      # S > 0 (needs pools): every sensor-role and motor-role unit output + S N(0,1) each step
                                   #    (episode-seed keyed, pair shares; hidden clean); torque_j = clip(block mean, -1, 1)
    cmd: int = 0                   # 1: commanded velocity (body.cmd_targets: 250-step segments, v* ~ U[-1.5, 3], growth stream
                                   #    [ep_seed, 9, 0], scoring [ep_seed, 9, 1]); 18th sensor HN (row 0, column cx + 9) reads v*/3;
                                   #    r = 1.5 - |v_x - v*| - 0.1 |u|^2. 2: CONTROL only, same task, command-blind (17 sensors)
    cripple: int = 0               # 1: per 250-step segment one random actuator's gear x g ~ U{0, 0.3, 1} (body.cripple_schedule,
                                   #    growth [ep_seed, 10, 0], scoring [ep_seed, 10, 1], pair-shared) on the per-Body model copy
                                   #    (on top of dr); never observed; reward unchanged; schedule + gear writes in rule_fl
    op_set: str = "all"            # "divwire": the policy's op choice is restricted to DIVIDE or WIRE (other op logits masked
                                   #    to -inf before the Gumbel argmax; P and the policy cost unchanged)
    wire_R: int = 0                # r > 0: WIRE (receiver-owned, or sender-owned sector/key-ranked) scans radius r instead of R (DIVIDE, CUT,
                                   #    build_obs and the policy's dy/dx heads keep R; P unchanged); scan ops in learn_fl
    obs_lazy: int = 0              # 1 (sched birth2/birth1, no elig_obs): observation on demand. Own activity EMA (ema_m, ema_v,
                                   #    same rate/stride) is updated only for HNs with a decision still pending (from birth to their
                                   #    last scheduled decision; tracked list, ops in obs_fl); never for all live HNs. A slot shows
                                   #    the source's current activity x instead of its EMA (sensors keep no stats)
    wire_count: int = 0            # 1 (on whenever bundle > BUNDLE): extra policy head c, WIRE adds n = round((c+1)/2 * bundle)
    env: str = "cheetah"           # "minatar": Pixel Genome on MinAtar (minatar_game.py); H, W set from px_stride by train_genome
    game: str = "space_invaders"   # minatar game
    px_stride: int = 2             # minatar: sensor spacing s (pixel block 2s x 3s, grid 20s x 30s)
    wire_recv: int = 0             # 1: WIRE receiver-owned (decider adds inputs from live HNs of any role within R); CUT on own inputs
    sensor_passive: int = 0        # 1: sensor HNs never enter the decision schedule (no policy calls, no ops); clamped
    act_softmax: float = 0.0       # B > 0 (minatar): action ~ softmax(B u_motor), rng [ep_seed, 12, phase]; 0: argmax
    motor_tile: int = 0            # T > 0 (minatar): motor cells y % T == T-1, group (x // 4) % 6, group-mean readout
    ticks: int = 1                 # K >= 1 (minatar): forward hops per env step (action after the last); schedule in env steps
    sensor_code: str = "pm1"       # minatar: "pm1" sensor output 2 bit - 1; "01" sensor output = bit
    dopa_sched: int = 0            # 1 (minatar, growth only): on a step with game reward != 0 or game over, every live
                                   #    non-quiet hidden/motor HN with |x| > XCALL_X that did not decide this step and had no
                                   #    extra call in the last XCALL_GAP steps (this life) gets one extra ordinary decision
                                   #    (full op set, same obs/uniform keys); scan + calls in learn_fl
    elig_obs: int = 0              # 1 (needs wire_recv; sched k/birth2/birth1; no sleep/dopa_sched): each live hidden/motor HN with a
                                   #    future decision keeps, for the 3 input slots it will observe then, e1 = ema(pre*post) and
                                   #    e2 = ema(pre*post*(dopamine - da_bar)) (rate ELIG_RATE; da_bar one global EMA, same rate);
                                   #    reset when the slot's axon changes; the 6 values are appended to the policy obs (P grows)
    rf_wire: int = 0               # 1 (minatar, morph, wire_recv, sched birth2/birth1/birth1e, no sleep): extra op RF_WIRE (last op
                                   #    logit); r = RF_RADII[slot head] <= RF_RMAX; genome head (RF_HEAD_P params) queried once per
                                   #    candidate source (sensor or HN) in the disc: weight and keep gate (> RF_GATE_TH); fan-in/out
                                   #    caps apply; one rf-wire per HN life; all head MACs in learn_fl (net.rf_wire_apply)
    hn_id: int = 0                 # D > 0 (= HNID_DIM, sched birth2/birth1/birth1e): identity obs 2 u - 1, u = hash(ep_seed, HNID_T,
                                   #    birth index) (seed HNs 0.. in cell order, then newborns in birth order); never from the parent
    lat_sig: int = 0               # 1 (sched birth2/birth1/birth1e): obs += per op logit the fraction of neighbour cells within R whose
                                   #    live HN's last decision was that op within the last LAT_T steps (built for deciders only)
    io_fold: int = 0               # 1 (humanoid): compact I/O fold (humanoid.fold_cells): 348 sensors in a 12 x 29 block, row-major
                                   #    obs order, the 17 motors + 16 seed hidden HNs in one row through its middle; needs H >= 13
    staged_heads: int = 0          # 1 (no sleep/rf_wire): policy call evaluates hidden layer + op head (allowed op logits only),
                                   #    samples the op, then only the argument heads that op consumes (NOOP/DIE/QUIESCE: none);
                                   #    same outputs bit for bit (same uniform columns); flops counted as executed (pol_fl)
    icdf_sample: int = 0           # 1 (det 0/2): one uniform per categorical (the group's first uniform column), inverse CDF of
                                   #    the softmax instead of Gumbel-max (same distributions; +/- pair shares the uniforms)
    contact_dec: int = 0           # 1 (sched birth2/birth1, no elig_obs/dopa_sched/sleep): when an HN is born, every live non-quiet
                                   #    hidden/motor HN within R of it gets one ordinary policy decision at t + 1 (all ops), unless it
                                   #    already decides at t + 1; refractory CONTACT_REF steps per HN (from its last triggered call);
                                   #    sensors never triggered; trigger scan ops in learn_fl, the calls in pol_fl
    sf_wire: int = 0               # 1 (no rf_wire): signed-field WIRE (receiver- or sender-owned). 3 extra policy heads (b, c, d) = tanh(h Wsf + bsf),
                                   #    zero-initialised; each axon made by WIRE (other end j: source if recv, target if sender-owned) gets w_j = clip(ws (a + b x_j +
                                   #    c ey / r + d ex / r), +-wm): x_j = j's current activity, (ey, ex) = offset of j from decider i, r = scan
                                   #    radius (wire_R or R); computed only for made axons (net.SF_AXON_FL ops each, in learn_fl)
    sensor_once: int = 0           # 1 (sched birth2): sensor HNs get only their first (birth) decision, no second one at +t2;
                                   #    hidden/motor HNs unchanged (schedule rule; the policy still decides every op)
    sf_init: int = 0               # 1 (needs sf_wire): Wsf initialised like the other output heads (N(0,1)/sqrt(hidden), bias 0), from
                                   #    rng [seed, 999, 1] (separate stream: all other params identical to sf_init 0); 0: heads zero
    io_tag: int = 0                # D > 0 (cheetah/humanoid, morph): fixed public tag (iotag.py) on every seed sensor/motor HN (one-hot
                                   #    quantity type + seeded code per joint/body; hidden and children 0). Enters (1) key-ranked WIRE:
                                   #    score += kt . tag_j (policy tag-key head kt, D outputs); (2) with sf_wire: field += e . tag_j
                                   #    (policy e head, D outputs, tanh; random under sf_init, else 0); (3) own tag appended to the obs.
                                   #    All extra obs copies, head flops and dot products in learn_fl. 0: off (bitwise identical)

    def wc(self) -> int:
        return 1 if (self.wire_count or self.bundle > BUNDLE) else 0

    def fo(self) -> int:
        return self.fan_out if self.fan_out > 0 else self.FO

    def net(self) -> Net:
        n = self._net()
        if self.io_tag:
            from .iotag import attach
            attach(n, self.env, self.io_tag)
        return n

    def _net(self) -> Net:
        if self.env == "minatar":
            assert not self.io_fold, "io_fold: humanoid only"
            assert self.sensor_code in ("pm1", "01"), self.sensor_code
            lay = _px_layout(self.px_stride, self.game, self.n_hidden0, self.motor_tile)
            return Net(self.H, self.W, self.R, self.FI, self.fo(), self.n_hidden0, norm=self.norm,
                       n_obs=lay[2].size, px_layout=lay, motor_tile=self.motor_tile)
        if self.env == "humanoid":                                         # humanoid.py: 348 sensors, 17 motors, plain layout
            from .humanoid import place_io
            assert not (self.pools or self.motor_units or self.rf_sensors or self.pop or self.binary or self.cmd)
            return place_io(Net(self.H, self.W, self.R, self.FI, self.fo(), self.n_hidden0, norm=self.norm,
                                motor_mean=self.motor_mean, FI_motor=self.FI_motor, unit_noise=self.unit_noise), fold=self.io_fold)
        assert self.env == "cheetah"
        assert not self.io_fold, "io_fold: humanoid only"
        assert not (self.act_softmax or self.motor_tile or self.ticks != 1 or self.sensor_code != "pm1"), \
            "act_softmax / motor_tile / ticks / sensor_code: minatar only"
        return Net(self.H, self.W, self.R, self.FI, self.fo(), self.n_hidden0, self.pools, self.sensor_span,
                   self.motor_span, self.norm, self.motor_mean, self.FI_motor,
                   self.motor_units, self.mu_span, self.rf_sensors, self.rf_span, self.unit_noise,
                   self.pop, self.pop_noise, self.binary, self.periph_noise, n_obs=18 if self.cmd == 1 else 17)

    def n_op_logits(self) -> int:
        return (N_OPS_ALL if self.morph else N_OPS) + (1 if self.sleep else 0) + (1 if self.rf_wire else 0)

    def spec(self) -> PolicySpec:
        s = 1 if self.sleep else 0                                         # SLEEP is the last op logit
        assert not (self.sleep and self.rf_wire), "rf_wire: no sleep"
        c = self.wc()
        e = ELIG_OBS if self.elig_obs else 0                               # trace obs appended last
        assert self.hn_id in (0, HNID_DIM), f"hn_id: 0 or {HNID_DIM}"
        e += self.hn_id + (self.n_op_logits() if self.lat_sig else 0)      # then id, then lateral op histogram
        assert self.io_tag >= 0 and (not self.io_tag or (self.morph and self.env in ("cheetah", "humanoid"))), \
            "io_tag: morph, cheetah/humanoid"
        e += self.io_tag                                                   # own I/O tag last
        tg = dict(n_tag=self.io_tag, tag_e=1 if (self.io_tag and self.sf_wire) else 0)
        no = self.n_op_logits()
        rf = 1 if self.rf_wire else 0
        assert self.sf_wire in (0, 1) and (not self.sf_wire or not self.rf_wire), "sf_wire: no rf_wire"
        sf = SF_HEADS if self.sf_wire else 0
        assert self.sf_init in (0, 1) and (not self.sf_init or self.sf_wire), "sf_init: needs sf_wire"
        if self.morph:
            sp = PolicySpec(self.hidden, self.R, OBS_DIM + OBS_MORPH + e, no, M_DIM + KEY_DIM, n_count=c, rf_head=rf, n_sf=sf, **tg)
        else:
            sp = PolicySpec(self.hidden, self.R, OBS_DIM + e, no, n_count=c, rf_head=rf, n_sf=sf, **tg)
        sp.sf_init = self.sf_init
        assert self.op_set in ("all", "divwire"), self.op_set
        assert self.wire_R >= 0 and (self.wire_R == 0 or not self.motor_mean), "wire_R: no motor_mean"
        if self.op_set == "divwire":                                       # only DIVIDE / WIRE can be chosen
            from .net import DIVIDE, WIRE
            sp.op_allow = np.zeros(no, np.bool_)
            sp.op_allow[[DIVIDE, WIRE]] = True
        if self.icdf_sample:
            assert self.det in (0, 2), "icdf_sample: det 0 or 2 (det 1 is argmax)"
            sp.icdf = 1
        if self.staged_heads:
            from .policy import blas_order_ok
            assert not (self.sleep or self.rf_wire), "staged_heads: not with sleep / rf_wire"
            assert blas_order_ok(sp.hidden, sp.n_out) and (not sf or blas_order_ok(sp.hidden, sf)) and \
                (not self.io_tag or blas_order_ok(sp.hidden, self.io_tag)), \
                "staged_heads: BLAS order not reproduced at this hidden width"
            sp.staged = 1
            sp.needs = self.arg_needs(no)
        return sp

    def arg_needs(self, no: int) -> dict:
        """Argument heads each op logit consumes in apply_ops (read from net.apply_ops; flags fixed per run)."""
        from .net import CUT, DIVIDE, EDIT_W, SECRETE, SET_BIAS, SET_STATE, WIRE
        nd = {g: np.zeros(no, np.bool_) for g in ("slot", "dy", "dx", "amt")}
        if self.morph:
            nd["m"], nd["key"] = np.zeros(no, np.bool_), np.zeros(no, np.bool_)
        if self.wc():
            nd["cnt"] = np.zeros(no, np.bool_)
        if self.sf_wire:
            nd["sf"] = np.zeros(no, np.bool_)
            nd["sf"][WIRE] = True                                          # field heads read only by WIRE
        if self.io_tag:                                                    # tag heads read only by (key-ranked) WIRE
            nd["tkey"] = np.zeros(no, np.bool_)
            nd["tkey"][WIRE] = True
            if self.sf_wire:
                nd["te"] = np.zeros(no, np.bool_)
                nd["te"][WIRE] = True
        nd["slot"][[EDIT_W, CUT]] = True
        nd["amt"][[EDIT_W, WIRE, SET_BIAS]] = True
        if self.wc():
            nd["cnt"][WIRE] = True
        if self.morph:                                                     # key-ranked WIRE (sender or receiver)
            nd["key"][WIRE] = True
            nd["m"][[DIVIDE, SET_STATE]] = True                            # child's m / own m
            nd["slot"][SECRETE] = nd["amt"][SECRETE] = True
        else:                                                              # sector WIRE
            nd["dy"][WIRE] = nd["dx"][WIRE] = True
        if self.multi_divide:
            nd["amt"][DIVIDE] = True                                       # number of children
        else:
            nd["dy"][DIVIDE] = nd["dx"][DIVIDE] = True                     # child cell
        return nd

    def dict(self):
        return asdict(self)


XCALL_X = 0.5                                                              # dopa_sched: activity threshold (fixed)
XCALL_GAP = 20                                                             # dopa_sched: min env steps between extra calls of an HN (fixed)

_BODY = None
_PX = {}
_GAME = {}


def _px_layout(stride, game, n_hidden0, motor_tile=0):
    from .minatar_game import layout, n_channels
    k = (stride, game, n_hidden0, motor_tile)
    if k not in _PX:
        _PX[k] = layout(stride, n_channels(game), n_hidden0, motor_tile)
    return _PX[k]


def _game(game):
    from .minatar_game import MinAtarGame
    if game not in _GAME:
        _GAME[game] = MinAtarGame(game)
    return _GAME[game]


def _body():
    global _BODY
    if _BODY is None:
        _BODY = Body()
    return _BODY


_HBODY = None


def _hbody():
    global _HBODY
    if _HBODY is None:
        from .humanoid import HumanoidBody
        _HBODY = HumanoidBody()
    return _HBODY


def _ent(cnt) -> float:
    p = cnt[cnt > 0] / max(cnt.sum(), 1)
    return float(-(p * np.log(p)).sum())


def episode_uniforms(cfg: GameConfig, ep_seed: int, t: int, dec: np.ndarray, n_u: int) -> np.ndarray:
    """Random numbers of the decisions at step t. det 0: keyed on the episode seed (shared by a +/- pair);
    det 1: constant (argmax, no amount noise); det 2: keyed on (run_seed, cell, t) only, no amount noise.
    (0.25 gives equal Gumbel noise and a zero normal.)"""
    if cfg.det == 1:
        return np.full((len(dec), n_u), 0.25)
    if cfg.det == 2:
        assert cfg.run_seed >= 0, "det=2 needs run_seed"
        u = hash_uniform(cfg.run_seed, t, dec, n_u)
        u[:, -2:] = 0.25
        return u
    return hash_uniform(ep_seed, t, dec, n_u)


def uniform_cols(cfg: GameConfig, ep_seed: int, t: int, ids: np.ndarray, n_u: int, cols) -> tuple[np.ndarray, int]:
    """episode_uniforms(...)[:, cols] computed for these columns only; returns (u, number of hashed values)."""
    cols = np.asarray(cols)
    if cfg.det == 1:
        return np.full((len(ids), cols.size), 0.25), 0
    if cfg.det == 2:
        u = np.full((len(ids), cols.size), 0.25)
        h = cols < n_u - 2                                                 # det 2: no amount noise
        if h.any():
            u[:, h] = hash_uniform(cfg.run_seed, t, ids, n_u, cols[h])
        return u, int(h.sum()) * len(ids)
    return hash_uniform(ep_seed, t, ids, n_u, cols), cols.size * len(ids)


def sleep_steps(K: int, amt: np.ndarray) -> np.ndarray:
    """SLEEP(amount): steps to the next decision, K * 2^(6 (amount + 1) / 2), amount in [-1, 1] -> K..64K."""
    return np.maximum(np.rint(K * 2.0 ** (3.0 * (np.clip(amt, -1, 1) + 1.0))).astype(np.int64), 1)


def schedule(cfg, t, dec, op, amt, net, ev_cell, ev_kind, ev_n, buckets, wake_t, asleep, done, phase, wk) -> int:
    """Sleep scheduler after the decisions of step t (counts its ops). Deciders: next decision at t + K,
    or after SLEEP(amount). Newborns: their first phase step after t (as without sleep). Early wake: the
    sleepers near this step's local events (wake_events). Decisions only before T_g."""
    fl = 0
    live = (net.role[dec] >= 0) & ~net.quiet[dec]
    d = dec[live]
    sl = op[live] == SLEEP
    nxt = t + np.where(sl, sleep_steps(cfg.K, amt[live]), cfg.K)
    asleep[d] = sl
    done[SLEEP] += int(sl.sum())
    fl += 8 * dec.size
    n_ev = int(ev_n[0])
    born = ev_cell[:n_ev][ev_kind[:n_ev] == 2]
    born = born[net.role[born] >= 0]
    tb = t + 1 + (phase[born] - (t + 1)) % cfg.K
    asleep[born] = False
    woke = np.empty(max(n_ev, 1) * (2 * cfg.R + 1) ** 2, np.int64)
    nw, f2 = wake_events(ev_cell, ev_kind, n_ev, t, cfg.H, cfg.W, cfg.R, net.role, net.quiet, asleep, wake_t, woke)
    fl += f2 + 4 * born.size
    wk[0] += nw
    ids = np.concatenate([d, born, woke[:nw]])
    tt = np.concatenate([nxt, tb, np.full(nw, t + 1, np.int64)])
    wake_t[ids] = tt
    fl += 3 * ids.size
    for i, ti in zip(ids, tt):
        if ti < cfg.T_g:
            buckets[ti].append(int(i))
    return fl


def birth1e_push(cfg, t, net, ev_cell, ev_kind, ev_n, buckets, first, und) -> tuple[int, int]:
    """birth1e: newborns of step t decide at t + 1 if a live HN is within R, else wait (und) until a
    newborn appears within R of them; at most one decision per HN life. Returns (ops, newborn ids)."""
    n_ev = int(ev_n[0])
    born = ev_cell[:n_ev][ev_kind[:n_ev] == EV_BIRTH]
    born = born[net.role[born] >= 0]
    out = np.empty(max(born.size, 1) * (2 * cfg.R + 1) ** 2, np.int64)
    n, fl = birth1e_trigger(born, t, cfg.H, cfg.W, cfg.R, net.role, und, first, out)
    for c in out[:n]:
        if t + 1 < cfg.T_g:
            buckets[t + 1].append(int(c))
    return 2 * n_ev + 2 * born.size + fl + n, born


def birth2_push(cfg, t, net, ev_cell, ev_kind, ev_n, buckets, first) -> tuple[int, int]:
    """birth2: newborns of step t decide at t + 1 and t + 1 + t2 (if < T_g); birth1: at t + 1 only.
    Returns (ops, newborn ids)."""
    n_ev = int(ev_n[0])
    born = ev_cell[:n_ev][ev_kind[:n_ev] == EV_BIRTH]
    born = born[net.role[born] >= 0]
    first[born] = t + 1
    for c in born:
        once = cfg.sched == "birth1" or (cfg.sensor_once and net.role[c] == SENSOR)
        for tt in ((t + 1,) if once else (t + 1, t + 1 + cfg.t2)):
            if tt < cfg.T_g:
                buckets[tt].append(int(c))
    return 2 * n_ev + (5 if cfg.sensor_once else 4) * born.size, born


def run_episode(theta: np.ndarray, cfg: GameConfig, ep_seed: int, net: Net | None = None,
                trace: dict | None = None) -> dict:
    spec = cfg.spec()
    mx = cfg.env == "minatar"
    if mx:
        from .minatar_game import ACT_SOFTMAX_FL, N_ACT, act_rng, action_of, softmax_action
        assert not (cfg.pools or cfg.motor_units or cfg.rf_sensors or cfg.pop or cfg.unit_noise or cfg.periph_noise
                    or cfg.binary or cfg.motor_mean or cfg.dr or cfg.push or cfg.cmd or cfg.cripple or cfg.syn_fail
                    or cfg.hn_fail), "minatar: cheetah-only rules off"
        mg = _game(cfg.game)
        body = None
    else:
        body = _body() if cfg.env == "cheetah" else _hbody()
    hm = cfg.env == "humanoid"                                             # terminating task: growth auto-resets, scoring stops
    if hm:
        from .humanoid import N_ACT as H_ACT
        assert not (cfg.pools or cfg.motor_units or cfg.rf_sensors or cfg.pop or cfg.binary or cfg.periph_noise
                    or cfg.dr or cfg.push or cfg.cmd or cfg.cripple or cfg.syn_fail or cfg.hn_fail), "humanoid: plain rules only"
    assert cfg.ticks >= 1 and (mx or not (cfg.act_softmax or cfg.motor_tile or cfg.ticks != 1))
    extra_fl = 0                                                           # forward ops of ticks 2..K (fwd1 = fwd_fl - extra_fl)
    sp = bool(cfg.sensor_passive)
    n_reset = 0
    if net is None:
        net = cfg.net()
    phase = np.arange(net.C) % cfg.K
    n_ops_log = N_OPS_RF if cfg.rf_wire else (N_OPS_TOT if cfg.sleep else N_OPS_ALL)
    ops = np.zeros(n_ops_log, np.int64)                                    # sampled ops
    done = np.zeros(n_ops_log, np.int64)                                   # ops that changed the net
    fwd_fl = learn_fl = noise_fl = ro_fl = 0
    obs_fl = pol_fl = 0                                                    # learn_fl split (log only): observation, policy calls
    no_ev = np.zeros(0, np.int64)
    sf_none = np.zeros((0, SF_HEADS))                                      # sf_wire off: placeholder (apply_ops never reads it)
    ev_n = np.zeros(1, np.int64)
    if cfg.sleep:                                                          # bucket queue keyed by decision step
        buckets = [[] for _ in range(cfg.T_g)]
        wake_t = np.full(net.C, -1, np.int64)
        asleep = np.zeros(net.C, np.bool_)
        alive0 = np.flatnonzero((net.role >= 0) & ~(sp & (net.role == 0)))   # sensor_passive: sensors never queued
        wake_t[alive0] = phase[alive0]
        for i in alive0:
            if phase[i] < cfg.T_g:
                buckets[phase[i]].append(int(i))
        learn_fl += 2 * alive0.size
    b2 = cfg.sched in ("birth2", "birth1", "birth1e")                    # birth1: same queue, one decision per HN life
    b1 = cfg.sched in ("birth1", "birth1e")
    b1e = cfg.sched == "birth1e"                                           # birth1e: one decision, when a live HN is within R
    assert cfg.sched in ("k", "birth2", "birth1", "birth1e") and not (b2 and cfg.sleep)
    n_ever = int((net.role >= 0).sum())
    so = bool(cfg.sensor_once)
    assert cfg.sensor_once in (0, 1) and (not so or cfg.sched == "birth2"), "sensor_once: sched birth2"
    if b2:                                                                 # bucket queue: seed HNs at 0 and t2
        buckets = [[] for _ in range(cfg.T_g)]
        first = np.full(net.C, -1, np.int64)                               # step of the HN's first decision
        alive0 = np.flatnonzero((net.role >= 0) & ~(sp & (net.role == 0)))   # sensor_passive: sensors never queued
        if b1e:
            und = np.zeros(net.C, np.bool_)
            out = np.empty(max(alive0.size, 1) * (2 * cfg.R + 1) ** 2, np.int64)
            n0, f0 = birth1e_trigger(alive0, -1, cfg.H, cfg.W, cfg.R, net.role, und, first, out)
            if cfg.T_g > 0:
                buckets[0].extend(int(i) for i in out[:n0])
            learn_fl += f0 + n0
        else:
            first[alive0] = 0
            for tt in ((0,) if b1 else (0, cfg.t2)):
                q0 = alive0[net.role[alive0] != SENSOR] if (so and tt > 0) else alive0   # sensor_once: no second call
                if tt < cfg.T_g:
                    buckets[tt].extend(int(i) for i in q0)
        learn_fl += (4 if so else 3) * alive0.size
    lz = bool(cfg.obs_lazy)
    assert cfg.obs_lazy in (0, 1) and (not lz or (b2 and not b1e and not cfg.elig_obs)), "obs_lazy: sched birth2/birth1, no elig_obs"
    if lz:                                                                 # tracked list: seed deciders (queued at t = 0)
        lz_off = 0 if b1 else cfg.t2                                       # last scheduled decision = first + lz_off
        trk = alive0.astype(np.int64)
        intrk = np.zeros(net.C, np.bool_)
        intrk[trk] = True
        learn_fl += trk.size
        obs_fl += trk.size
    cd = bool(cfg.contact_dec)
    assert cfg.contact_dec in (0, 1) and (not cd or (b2 and not b1e and not cfg.elig_obs and not cfg.dopa_sched)), \
        "contact_dec: sched birth2/birth1, no elig_obs/dopa_sched"
    ctrig = np.full(net.C, CONTACT_NEVER, np.int64)                        # step of each HN's last triggered call
    n_cdec = 0
    xs = bool(cfg.dopa_sched)
    assert cfg.dopa_sched in (0, 1) and (not xs or (mx and not cfg.sleep and cfg.sched != "birth1e")), \
        "dopa_sched: minatar, sched k/birth2/birth1, no sleep"
    xlast = np.full(net.C, -(10 ** 9), np.int64)                           # step of each cell's last extra call
    n_xcall = n_xev = 0
    xops = np.zeros(n_ops_log, np.int64)                                   # ops of the extra calls
    wk = np.zeros(1, np.int64)                                             # early wakes
    el = bool(cfg.elig_obs)
    assert cfg.elig_obs in (0, 1) and (not el or (cfg.wire_recv and not cfg.sleep and not xs and cfg.sched in ("k", "birth2", "birth1"))), \
        "elig_obs: wire_recv 1, sched k/birth2/birth1, no sleep/dopa_sched"
    if el:                                                                 # traces of the observed input slots (O(N) state)
        tr_src = np.full((net.C, N_SLOTS), -1, np.int32)
        tr_born = np.full((net.C, N_SLOTS), -1, np.int64)
        e1 = np.zeros((net.C, N_SLOTS))
        e2 = np.zeros((net.C, N_SLOTS))
        nd = np.full(net.C, -1, np.int64)                                  # next decision step (birth2/birth1)
        if b2 and cfg.T_g > 0:
            pol0 = alive0[(net.role[alive0] == 1) | (net.role[alive0] == 2)]
            nd[pol0] = 0
            learn_fl += alive0.size
        da_bar = 0.0
        e_off = OBS_DIM + (OBS_MORPH if cfg.morph else 0)
    rf = bool(cfg.rf_wire)
    assert cfg.rf_wire in (0, 1) and cfg.lat_sig in (0, 1)
    assert not (rf or cfg.hn_id or cfg.lat_sig) or b2, "rf_wire / hn_id / lat_sig: sched birth2/birth1/birth1e"
    assert not rf or (mx and cfg.morph and cfg.wire_recv and not cfg.sleep and not xs), "rf_wire: minatar, morph, wire_recv, no sleep/dopa_sched"
    assert max(RF_RADII) <= RF_RMAX and len(RF_RADII) == 3
    rf_stat = np.zeros(3, np.int64)                                        # rf-wires done, head queries, axons made
    if rf:
        rf_t = np.full(net.C, -1, np.int64)                                # step of the HN's rf-wire (used iff rf_t >= born)
        hA1, ha1, hA2, ha2 = spec.head(theta)
        radii = np.array(RF_RADII, np.int64)
    off = OBS_DIM + (OBS_MORPH if cfg.morph else 0) + (ELIG_OBS if cfg.elig_obs else 0)
    id_off, lat_off = off, off + cfg.hn_id
    tag_off = lat_off + (cfg.n_op_logits() if cfg.lat_sig else 0)         # --io-tag: own tag, last obs block
    TD = cfg.io_tag
    if TD:
        assert tag_off + TD == spec.obs_dim and net.iotag.shape == (net.C, TD)
    n_lo = cfg.n_op_logits()
    if cfg.hn_id:                                                          # birth index: seed HNs 0.. in cell order (one-off)
        bidx = np.full(net.C, -1, np.int64)
        a0 = np.flatnonzero(net.role >= 0)
        bidx[a0] = np.arange(a0.size)
        n_born = a0.size
        learn_fl += 2 * a0.size
    if cfg.lat_sig:
        last_op = np.zeros(net.C, np.int64)
        last_t = np.full(net.C, -1, np.int64)
    grow_q = np.zeros(4)                                                   # growth return per quarter (log only)
    net.noise_seed = ep_seed
    net.noise_acc = 0
    net.enc_acc = 0
    act_fl = 0                                                             # humanoid action scaling ops (inside fwd_fl; log split)
    n_dec = 0
    obs_buf = np.zeros((net.C, spec.obs_dim))
    # ---- growth
    sim_w0 = body.sim_wall if not mx else 0.0
    rule_fl = 0 if mx else (body.set_params(ep_seed, cfg.dr, copy_=True) if cfg.cripple else
                            body.set_params(ep_seed, cfg.dr))              # dr = 0: the standard model (asserted nominal)
    assert cfg.cripple in (0, 1)
    if cfg.cripple:                                                        # damage schedule: game side, ops in rule_fl
        cj_g, cg_g = cripple_schedule(ep_seed, 0, cfg.T_g)
        cj_s, cg_s = cripple_schedule(ep_seed, 1, cfg.T_s)
        rule_fl += CRIP_OPS * (len(cj_g) + len(cj_s)) + cfg.T_g + cfg.T_s   # draws/writes per segment + 1 check per step
    assert cfg.cmd in (0, 1, 2)
    if cfg.cmd:                                                            # command schedule: game side, ops logged in rule_fl
        v_g, v_s = cmd_targets(ep_seed, 0, cfg.T_g), cmd_targets(ep_seed, 1, cfg.T_s)
        rule_fl += 2 * (len(v_g) + len(v_s))                               # one lookup + one subtract per step
    if mx:
        mg.start(ep_seed, 0)
        arng = act_rng(ep_seed, 0)
    else:
        body.reset(np.random.default_rng([ep_seed, 0]))
    r_ema, grow_ret = 0.0, 0.0
    t0 = time.time()
    for t in range(cfg.T_g):
        if cfg.cripple and t % CRIP_SEG == 0:
            body.set_cripple(int(cj_g[t // CRIP_SEG]), float(cg_g[t // CRIP_SEG]))
        if mx:
            obs_s = mg.sensors(cfg.sensor_code)
            for k in range(cfg.ticks):                                     # K hops on the same frame; action after the last
                f = net.step(obs_s, t)
                fwd_fl += f
                if k:
                    extra_fl += f
        else:
            fwd_fl += net.step(body.sensors() if cfg.cmd != 1 else np.append(body.sensors(), v_g[t] / CMD_OBS), t)
        if cfg.unit_noise:
            noise_fl += net.add_noise(t)
        if cfg.pop and cfg.pop_noise:
            noise_fl += net.add_pop_noise(t)
        if cfg.periph_noise:
            noise_fl += net.add_periph_noise(t)
        u_m, fl = net.motor_out()
        if cfg.pop:
            ro_fl += fl                                                    # block-mean readout: logged separately
        else:
            fwd_fl += fl
        if mx:
            if cfg.act_softmax > 0:                                        # sampled action (pair-shared rng)
                fwd_fl += ACT_SOFTMAX_FL
                a_t, _ = softmax_action(u_m, cfg.act_softmax, arng.random())
            else:
                fwd_fl += N_ACT                                            # argmax readout
                a_t = action_of(u_m)
            r, gd = mg.step(a_t)
            if gd:                                                         # growth: auto-reset on game over
                mg.reset()
                n_reset += 1
        else:
            r = body.step(u_m) if not cfg.cmd else body.step_cmd(u_m, v_g[t])
            if hm:
                fwd_fl += H_ACT                                            # action = ACT_HI * x(motor)
                act_fl += H_ACT
                gd = body.terminated
                if gd:                                                     # growth: auto-reset on fall (stream [ep_seed, 0, k])
                    n_reset += 1
                    body.reset(np.random.default_rng([ep_seed, 0, n_reset]))
        grow_ret += r
        grow_q[min(4 * t // max(cfg.T_g, 1), 3)] += r
        dopamine = r - r_ema
        r_ema += cfg.dopa_rate * (r - r_ema)
        learn_fl += 3
        if el:                                                             # global da_bar, then the slot traces
            da_c = dopamine - da_bar
            da_bar += ELIG_RATE * (dopamine - da_bar)
            learn_fl += 4 + elig_update(t, net.x, net.role, net.quiet, net.in_src, net.in_cnt, net.born, nd, cfg.K,
                                        0 if b2 else 1, cfg.T_g, da_c, ELIG_RATE, tr_src, tr_born, e1, e2)
        if t % cfg.ema_stride == 0 and lz:                                 # obs_lazy: EMA for pending deciders only
            off = np.where(net.role[trk] == SENSOR, 0, lz_off) if so else lz_off   # sensor_once: last call = first
            keep = (net.role[trk] >= 0) & ~net.quiet[trk] & ((first[trk] + off >= t) | (ctrig[trk] >= t))
            intrk[trk[~keep]] = False
            trk = trk[keep]
            dm = net.x[trk] - net.ema_m[trk]
            net.ema_m[trk] += cfg.ema_rate * dm
            net.ema_v[trk] += cfg.ema_rate * (dm * dm - net.ema_v[trk])
            f_e = (5 if so else 4) * keep.size + 6 * trk.size              # filter (3 compares + and) + update per tracked HN
            learn_fl += f_e
            obs_fl += f_e
        elif t % cfg.ema_stride == 0:
            f_e = ema_update(net.x, net.ema_m, net.ema_v, net.role, cfg.ema_rate)
            learn_fl += f_e
            obs_fl += f_e                                                  # activity stats: observation side
        dec = no_ev
        if b2:                                                             # pop this step's bucket; stale entries (died/reborn) dropped
            if buckets[t]:
                cand = np.unique(np.array(buckets[t], np.int64))
                buckets[t] = []
                learn_fl += (5 if so else 4) * cand.size
                dec = cand[(net.role[cand] >= 0) & ~net.quiet[cand] & ((first[cand] == t) | ((not b1) & (first[cand] + cfg.t2 == t)
                                                                       & ~(so & (net.role[cand] == SENSOR)))
                                                                       | (ctrig[cand] == t))]
                if cd:
                    n_cdec += int((ctrig[dec] == t).sum())                 # triggered calls (never also scheduled: see contact_trigger)
                    learn_fl += dec.size
                if sp:
                    dec = dec[net.role[dec] != 0]
                if b1e:
                    first[dec] = -2 - t                                    # decided: never again this life
        elif cfg.sleep:                                                    # pop this step's bucket (lazy deletion)
            if buckets[t]:
                cand = np.unique(np.array(buckets[t], np.int64))
                buckets[t] = []
                learn_fl += 3 * cand.size
                dec = cand[(net.role[cand] >= 0) & ~net.quiet[cand] & (wake_t[cand] == t)]
                if sp:
                    dec = dec[net.role[dec] != 0]
                if dec.size:
                    asleep[dec] = False
        else:
            awake = (net.role >= 0) & ~net.quiet
            if sp:
                awake &= net.role != 0                                     # sensors: no decision clock
            learn_fl += int(awake.sum())                                   # each awake HN's decision clock (1 op/step)
            dec = np.flatnonzero(awake & (phase == t % cfg.K))
        xdec = no_ev
        if xs and (r != 0 or gd):                                          # dopa_sched event (growth): |x| scan over live HNs
            n_xev += 1
            learn_fl += int((net.role >= 0).sum())
            cx_ = np.flatnonzero(((net.role == 1) | (net.role == 2)) & ~net.quiet & (np.abs(net.x) > XCALL_X))
            learn_fl += 3 * cx_.size                                       # cooldown + not-deciding checks
            ok = ((xlast[cx_] < net.born[cx_]) | (t - xlast[cx_] >= XCALL_GAP)) & ~np.isin(cx_, dec)
            xdec = cx_[ok]
            xlast[xdec] = t
        for dec, xc in ((dec, False), (xdec, True)):                       # regular deciders, then the extra calls
            if dec.size == 0:
                continue
            base = (t // cfg.K) * 3
            obs = obs_buf[: dec.size]
            l_o0 = learn_fl                                                # cost split: observation build
            learn_fl += build_obs(dec, obs, net.x, net.ema_m, net.ema_v, net.bias, net.born, net.role,
                                  net.in_src, net.in_w, net.in_cnt, net.out_dst, net.out_cnt,
                                  cfg.H, cfg.W, cfg.R, cfg.FI, cfg.fo(), t, cfg.T_g, base, dopamine,
                                  cfg.morph, net.m, net.chem, net.cx, net.pos_scale, cfg.w_max, cfg.wire_recv, cfg.obs_lazy)
            if el:
                learn_fl += elig_obs(dec, obs, e_off, net.in_src, net.in_cnt, net.born, base, tr_src, tr_born, e1, e2)
            if cfg.hn_id:                                                  # identity: hashed from (ep seed, birth index) only
                obs[:, id_off:id_off + cfg.hn_id] = 2.0 * hash_uniform(ep_seed, HNID_T, bidx[dec], cfg.hn_id) - 1.0
                learn_fl += dec.size * (12 * cfg.hn_id + 4)
            if cfg.lat_sig:
                learn_fl += lat_obs(dec, obs, lat_off, n_lo, t, net.role, last_op, last_t, cfg.H, cfg.W, cfg.R)
            if TD:                                                         # own fixed tag (0 for hidden): D copies per decider
                obs[:, tag_off:tag_off + TD] = net.iotag[dec]
                learn_fl += dec.size * (TD + 1)
            if trace is not None and (cfg.hn_id or cfg.lat_sig):
                trace.setdefault("obs", []).append((t, dec.copy(), obs.copy()))
            obs_fl += learn_fl - l_o0
            if spec.staged or spec.icdf:                                   # heads / uniforms as executed, flops counted per call
                acted, fl_call = spec.act_staged(theta, obs, lambda r, c, d_=dec: uniform_cols(cfg, ep_seed, t, d_[r], spec.n_u, c),
                                                 extra=bool(cfg.morph))
            else:
                u = episode_uniforms(cfg, ep_seed, t, dec, spec.n_u)
                acted = spec.act(theta, obs, u, extra=bool(cfg.morph))
                fl_call = dec.size * spec.flops
            tk = te = None
            if TD:                                                         # tag heads: last outputs (kt, then e with sf_wire)
                if spec.tag_e:
                    te = np.ascontiguousarray(acted[-1])
                    acted = acted[:-1]
                tk = np.ascontiguousarray(acted[-1])
                acted = acted[:-1]
            if spec.n_sf:                                                      # sf heads (b, c, d): last output
                sfh = np.ascontiguousarray(acted[-1])
                acted = acted[:-1]
            else:
                sfh = sf_none
            if spec.n_count:                                                   # policy's WIRE count head -> 0..bundle
                wn = np.rint((acted[-1] + 1.0) * 0.5 * cfg.bundle).astype(np.int64)
                acted = acted[:-1]
                learn_fl += 4 * dec.size
            else:
                wn = np.full(dec.size, cfg.bundle, np.int64)
            if cfg.morph:
                op, slot, dy, dx, amt, m_out, key = acted
            else:
                op, slot, dy, dx, amt = acted
                m_out, key = np.zeros((dec.size, M_DIM)), np.zeros((dec.size, KEY_DIM))
            learn_fl += fl_call
            pol_fl += fl_call + dec.size * (4 if spec.n_count else 0)      # cost split: policy calls (incl. count head)
            n_dec += dec.size
            op_raw = op.copy() if cfg.lat_sig else None                    # op logit index (lateral signal)
            if cfg.sleep:
                op[op == spec.n_ops - 1] = SLEEP
            if rf:
                op[op == spec.n_ops - 1] = RF_WIRE
                born0 = net.born[dec].copy()
            ops += np.bincount(op, minlength=n_ops_log)
            if xc:
                xops += np.bincount(op, minlength=n_ops_log)
                n_xcall += dec.size
                if trace is not None:
                    trace.setdefault("xdec", []).append((t, dec.copy(), op.copy()))
            if trace is not None:
                trace.setdefault("dec", []).append((t, dec.copy(), op.copy(), amt.copy()))
            if cfg.sleep or b2:
                ev_cell = np.empty(dec.size * (max(cfg.FI, MULTI_CAP) + 2), np.int64)
                ev_kind = np.empty_like(ev_cell)
                ev_n[0] = 0
            learn_fl += apply_ops(dec, op, slot, dy, dx, amt, net.x, net.ema_m, net.ema_v, net.bias, net.born, net.role,
                      net.in_src, net.in_w, net.in_cnt, net.out_dst, net.out_cnt,
                      cfg.H, cfg.W, cfg.R, cfg.FI, cfg.fo(), t, base, done, net.quiet,
                      net.birth_role, cfg.multi_divide, net.FI_m, cfg.morph, net.m, net.chem, m_out, key,
                      ev_cell, ev_kind, ev_n, wn, cfg.w_max, cfg.wire_recv, cfg.wire_R, cfg.sf_wire, sfh,
                      *((TD, net.iotag, tk, te) if TD else ())) if (cfg.sleep or b2) else \
                      apply_ops(dec, op, slot, dy, dx, amt, net.x, net.ema_m, net.ema_v, net.bias, net.born, net.role,
                      net.in_src, net.in_w, net.in_cnt, net.out_dst, net.out_cnt,
                      cfg.H, cfg.W, cfg.R, cfg.FI, cfg.fo(), t, base, done, net.quiet,
                      net.birth_role, cfg.multi_divide, net.FI_m, cfg.morph, net.m, net.chem, m_out, key,
                      no_ev, no_ev, ev_n, wn, cfg.w_max, cfg.wire_recv, cfg.wire_R, cfg.sf_wire, sfh,
                      *((TD, net.iotag, tk, te) if TD else ()))
            if rf:                                                         # receptive-field WIRE (after the other ops, id order)
                learn_fl += 2 * dec.size + rf_wire_apply(dec, born0, op, slot, t, hA1, ha1, hA2, ha2, radii, net.role, net.born, net.m,
                                                         net.sens_ch, net.in_src, net.in_w, net.in_cnt, net.out_dst, net.out_cnt,
                                                         cfg.H, cfg.W, cfg.FI, net.FI_m, cfg.fo(), cfg.w_max, rf_t, done, rf_stat)
            if cfg.lat_sig:                                                # visible to neighbours for LAT_T steps
                last_op[dec] = op_raw
                last_t[dec] = t
                learn_fl += 2 * dec.size
            if b2:
                f3, nb = (birth1e_push(cfg, t, net, ev_cell, ev_kind, ev_n, buckets, first, und) if b1e else
                          birth2_push(cfg, t, net, ev_cell, ev_kind, ev_n, buckets, first))
                learn_fl += f3
                if cd and nb.size:                                         # contact: live hidden/motor HNs within R of a newborn
                    ctrig[nb] = CONTACT_NEVER                              # fresh HN in the cell (stale record dropped)
                    c_out = np.empty(nb.size * (2 * cfg.R + 1) ** 2, np.int64)
                    n_c, f_c = contact_trigger(nb, t, cfg.H, cfg.W, cfg.R, net.role, net.quiet, first, cfg.t2,
                                               1 if b1 else 0, ctrig, CONTACT_REF, c_out)
                    learn_fl += f_c + nb.size + n_c
                    if t + 1 < cfg.T_g:
                        buckets[t + 1].extend(int(c) for c in c_out[:n_c])
                    if lz and n_c:                                         # triggered HNs rejoin the tracked list (EMA resumes)
                        c_new = c_out[:n_c][~intrk[c_out[:n_c]]]
                        intrk[c_new] = True
                        trk = np.concatenate([trk, c_new])
                        learn_fl += 2 * n_c
                        obs_fl += 2 * n_c
                    if trace is not None:
                        trace.setdefault("ctrig", []).append((t, c_out[:n_c].copy()))
                if lz and nb.size:                                         # newborns join the tracked list (pending deciders)
                    nb_new = nb[~intrk[nb]]
                    intrk[nb_new] = True
                    trk = np.concatenate([trk, nb_new])
                    learn_fl += 2 * nb.size
                    obs_fl += 2 * nb.size
                n_ever += nb.size
                if TD and nb.size:                                         # children never carry a tag (assert, not a game op)
                    check_newborn(net, nb)
                if cfg.hn_id:                                              # newborns: next birth indices (never the parent's)
                    bidx[nb] = n_born + np.arange(nb.size)
                    n_born += nb.size
                    learn_fl += 2 * nb.size
                if cfg.lat_sig:
                    last_t[nb] = -1
                    learn_fl += nb.size
                if el:                                                     # next decision: t + t2 after the first, else none; newborns t + 1
                    nxt = t + cfg.t2
                    nd[dec] = np.where((first[dec] == t) & (not b1) & (nxt < cfg.T_g), nxt, -1)
                    nd[nb] = t + 1 if t + 1 < cfg.T_g else -1
                    learn_fl += 2 * dec.size + nb.size
                if trace is not None:
                    trace.setdefault("born", []).append((t, nb.copy()))
            if cfg.sleep:
                learn_fl += schedule(cfg, t, dec, op, amt, net, ev_cell, ev_kind, ev_n, buckets, wake_t, asleep, done, phase, wk)
    n_end, ax_end = net.n_alive(), net.n_axons()
    rcv = (net.role == 1) | (net.role == 2)
    fanin = float(net.in_cnt[rcv].mean()) if rcv.any() else 0.0           # mean fan-in over hidden + motor HNs
    snd = (net.role == 0) | (net.role == 2)
    fanout = float(net.out_cnt[snd].mean()) if snd.any() else 0.0         # mean fan-out over sensor + hidden HNs
    n_motor = int((net.role == 1).sum())
    n_srow = int((net.role[: net.W] >= 0).sum())
    t1 = time.time()
    if TD:                                                                 # tags only on the seed I/O cells (assert)
        check_no_child_tag(net)
    # ---- scoring: frozen net, forward only, fresh body (no policy calls, no net writes)
    snap = net.snapshot()
    n_ax_fail = 0
    learn_fl += rule_fl                                                    # dr draws/writes: counted on the learning side
    if cfg.syn_fail > 0 or cfg.hn_fail > 0:                                # failure gate: drawn after growth (never observed)
        f_g = net.fail_gate(ep_seed, cfg.syn_fail, cfg.hn_fail, cfg.T_g + 1)
        n_ax_fail = net.fail_n[1]
        rule_fl += f_g
        learn_fl += f_g                                                    # counted on the learning side
    pushes = push_schedule(ep_seed, cfg.push, cfg.T_s)
    if cfg.push:
        f_p = 16 * len(pushes) + cfg.T_s                                   # draws + set/clear per push, 1 check per step
        rule_fl += f_p
        learn_fl += f_p
    act_cnt = np.zeros(6, np.int64)
    ent_sum = 0.0
    if mx:
        mg.start(ep_seed, 1)
        arng = act_rng(ep_seed, 1)
    else:
        body.reset(np.random.default_rng([ep_seed, 1]))
        assert not body.d.xfrc_applied.any()                               # no force left over (reset zeroes it)
    net.x[:] = 0.0
    ret = 0.0
    n_s = cfg.T_s
    for t in range(cfg.T_s if not mx else 0):
        if cfg.cripple and t % CRIP_SEG == 0:
            body.set_cripple(int(cj_s[t // CRIP_SEG]), float(cg_s[t // CRIP_SEG]))
        fwd_fl += net.step(body.sensors() if cfg.cmd != 1 else np.append(body.sensors(), v_s[t] / CMD_OBS), cfg.T_g + t)
        if cfg.unit_noise:
            noise_fl += net.add_noise(cfg.T_g + t)
        if cfg.pop and cfg.pop_noise:
            noise_fl += net.add_pop_noise(cfg.T_g + t)
        if cfg.periph_noise:
            noise_fl += net.add_periph_noise(cfg.T_g + t)
        u_m, fl = net.motor_out()
        if cfg.pop:
            ro_fl += fl
        else:
            fwd_fl += fl
        f_push = pushes.get(t) if cfg.push else None
        if f_push is not None:
            body.set_push(f_push)                                          # 5 frames (1 body step), then zeroed
        ret += body.step(u_m) if not cfg.cmd else body.step_cmd(u_m, v_s[t])
        if f_push is not None:
            body.set_push(None)
        if hm:
            fwd_fl += H_ACT
            act_fl += H_ACT
            if body.terminated:                                            # scoring: stop at the fall
                n_s = t + 1
                break
    if mx:                                                                 # frozen scoring to game over or the T_s cap
        for t in range(cfg.T_s):
            obs_s = mg.sensors(cfg.sensor_code)
            for k in range(cfg.ticks):
                f = net.step(obs_s, cfg.T_g + t)
                fwd_fl += f
                if k:
                    extra_fl += f
            u_m, fl = net.motor_out()
            fwd_fl += fl
            if cfg.act_softmax > 0:
                fwd_fl += ACT_SOFTMAX_FL
                a_t, ent = softmax_action(u_m, cfg.act_softmax, arng.random())
                ent_sum += ent
            else:
                fwd_fl += N_ACT
                a_t = action_of(u_m)
            act_cnt[a_t] += 1
            r, gd = mg.step(a_t)
            ret += r
            if gd:
                n_s = t + 1
                break
    t2 = time.time()
    net.in_w_fwd = None
    for a, b in zip(snap, net.snapshot()):
        assert np.array_equal(a, b), "net changed during scoring"
    if trace is not None:
        trace["net"] = net
        if cfg.hn_id:
            trace["bidx"] = bidx
    return dict(score=ret - cfg.c_axon * ax_end - cfg.c_dec * n_dec, ret=ret,
                ax_cost=cfg.c_axon * ax_end, n_ever=n_ever, fanin=fanin, fanout=fanout, dec_cost=cfg.c_dec * n_dec, n_wake=int(wk[0]), n_motor=n_motor, n_srow=n_srow, noise_fl=noise_fl + net.noise_acc, ro_fl=ro_fl, rule_fl=rule_fl, n_ax_fail=n_ax_fail, n_push=len(pushes), sim_wall=(body.sim_wall - sim_w0) if not mx else 0.0, grow_ret=grow_ret, N=n_end, axons=ax_end,
                ops=ops, done=done, steps=cfg.T_g + n_s, grow_q=grow_q, len_s=n_s, n_reset=n_reset,
                fwd1_fl=fwd_fl - extra_fl, act_H=ent_sum / max(n_s, 1) if mx else 0.0,
                act_Hemp=_ent(act_cnt) if mx else 0.0, n_policy=int(((net.role == 1) | (net.role == 2)).sum()),
                n_hidden=int((net.role == 2).sum()), n_wired_s=int((net.out_cnt[net.sensors] > 0).sum()), fwd_fl=fwd_fl, learn_fl=learn_fl, obs_fl=obs_fl, pol_fl=pol_fl,
                fwd_net_fl=fwd_fl - net.enc_acc - act_fl, enc_fl=net.enc_acc, act_fl=act_fl, n_dec=n_dec,
                wall_g=t1 - t0, wall_s=t2 - t1,
                n_xcall=n_xcall, n_xev=n_xev, xops=xops,
                n_cdec=n_cdec, n_rf=int(rf_stat[0]), rf_q=int(rf_stat[1]), rf_ax=int(rf_stat[2]))
