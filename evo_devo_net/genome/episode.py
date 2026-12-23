"""One Genome episode: regrow the net from the fixed seed, growth phase (policy decides, not scored),
then scoring phase (net frozen, forward only). Score = scoring return - c_axon * n_axons."""
from __future__ import annotations

from dataclasses import dataclass, asdict

import time

import numpy as np

from .body import CMD_OBS, CRIP_OPS, CRIP_SEG, Body, cmd_targets, cripple_schedule, push_schedule
from .net import (BUNDLE, ELIG_OBS, ELIG_RATE, EV_BIRTH, KEY_DIM, M_DIM, MULTI_CAP, N_OPS, N_OPS_ALL, N_OPS_TOT, N_SLOTS, OBS_DIM,
                  OBS_MORPH, SLEEP, Net, apply_ops, birth1e_trigger, build_obs, elig_obs, elig_update, ema_update, wake_events)
from .policy import PolicySpec, hash_uniform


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

    def wc(self) -> int:
        return 1 if (self.wire_count or self.bundle > BUNDLE) else 0

    def fo(self) -> int:
        return self.fan_out if self.fan_out > 0 else self.FO

    def net(self) -> Net:
        if self.env == "minatar":
            assert self.sensor_code in ("pm1", "01"), self.sensor_code
            lay = _px_layout(self.px_stride, self.game, self.n_hidden0, self.motor_tile)
            return Net(self.H, self.W, self.R, self.FI, self.fo(), self.n_hidden0, norm=self.norm,
                       n_obs=lay[2].size, px_layout=lay, motor_tile=self.motor_tile)
        assert self.env == "cheetah"
        assert not (self.act_softmax or self.motor_tile or self.ticks != 1 or self.sensor_code != "pm1"), \
            "act_softmax / motor_tile / ticks / sensor_code: minatar only"
        return Net(self.H, self.W, self.R, self.FI, self.fo(), self.n_hidden0, self.pools, self.sensor_span,
                   self.motor_span, self.norm, self.motor_mean, self.FI_motor,
                   self.motor_units, self.mu_span, self.rf_sensors, self.rf_span, self.unit_noise,
                   self.pop, self.pop_noise, self.binary, self.periph_noise, n_obs=18 if self.cmd == 1 else 17)

    def spec(self) -> PolicySpec:
        s = 1 if self.sleep else 0                                         # SLEEP is the last op logit
        c = self.wc()
        e = ELIG_OBS if self.elig_obs else 0                               # trace obs appended last
        if self.morph:
            return PolicySpec(self.hidden, self.R, OBS_DIM + OBS_MORPH + e, N_OPS_ALL + s, M_DIM + KEY_DIM, n_count=c)
        if s:
            return PolicySpec(self.hidden, self.R, OBS_DIM + e, N_OPS + 1, n_count=c)
        return PolicySpec(self.hidden, self.R, OBS_DIM + e, n_count=c)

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
        for tt in ((t + 1,) if cfg.sched == "birth1" else (t + 1, t + 1 + cfg.t2)):
            if tt < cfg.T_g:
                buckets[tt].append(int(c))
    return 2 * n_ev + 4 * born.size, born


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
        body = _body()
    assert cfg.ticks >= 1 and (mx or not (cfg.act_softmax or cfg.motor_tile or cfg.ticks != 1))
    extra_fl = 0                                                           # forward ops of ticks 2..K (fwd1 = fwd_fl - extra_fl)
    sp = bool(cfg.sensor_passive)
    n_reset = 0
    if net is None:
        net = cfg.net()
    phase = np.arange(net.C) % cfg.K
    n_ops_log = N_OPS_TOT if cfg.sleep else N_OPS_ALL
    ops = np.zeros(n_ops_log, np.int64)                                    # sampled ops
    done = np.zeros(n_ops_log, np.int64)                                   # ops that changed the net
    fwd_fl = learn_fl = noise_fl = ro_fl = 0
    no_ev = np.zeros(0, np.int64)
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
                if tt < cfg.T_g:
                    buckets[tt].extend(int(i) for i in alive0)
        learn_fl += 3 * alive0.size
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
    grow_q = np.zeros(4)                                                   # growth return per quarter (log only)
    net.noise_seed = ep_seed
    net.noise_acc = 0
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
        if t % cfg.ema_stride == 0:
            learn_fl += ema_update(net.x, net.ema_m, net.ema_v, net.role, cfg.ema_rate)
        dec = no_ev
        if b2:                                                             # pop this step's bucket; stale entries (died/reborn) dropped
            if buckets[t]:
                cand = np.unique(np.array(buckets[t], np.int64))
                buckets[t] = []
                learn_fl += 4 * cand.size
                dec = cand[(net.role[cand] >= 0) & ~net.quiet[cand] & ((first[cand] == t) | ((not b1) & (first[cand] + cfg.t2 == t)))]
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
            learn_fl += build_obs(dec, obs, net.x, net.ema_m, net.ema_v, net.bias, net.born, net.role,
                                  net.in_src, net.in_w, net.in_cnt, net.out_dst, net.out_cnt,
                                  cfg.H, cfg.W, cfg.R, cfg.FI, cfg.fo(), t, cfg.T_g, base, dopamine,
                                  cfg.morph, net.m, net.chem, net.cx, net.pos_scale, cfg.w_max, cfg.wire_recv)
            if el:
                learn_fl += elig_obs(dec, obs, e_off, net.in_src, net.in_cnt, net.born, base, tr_src, tr_born, e1, e2)
            u = episode_uniforms(cfg, ep_seed, t, dec, spec.n_u)
            acted = spec.act(theta, obs, u, extra=bool(cfg.morph))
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
            learn_fl += dec.size * spec.flops
            n_dec += dec.size
            if cfg.sleep:
                op[op == spec.n_ops - 1] = SLEEP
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
                      ev_cell, ev_kind, ev_n, wn, cfg.w_max, cfg.wire_recv) if (cfg.sleep or b2) else \
                      apply_ops(dec, op, slot, dy, dx, amt, net.x, net.ema_m, net.ema_v, net.bias, net.born, net.role,
                      net.in_src, net.in_w, net.in_cnt, net.out_dst, net.out_cnt,
                      cfg.H, cfg.W, cfg.R, cfg.FI, cfg.fo(), t, base, done, net.quiet,
                      net.birth_role, cfg.multi_divide, net.FI_m, cfg.morph, net.m, net.chem, m_out, key,
                      no_ev, no_ev, ev_n, wn, cfg.w_max, cfg.wire_recv)
            if b2:
                f3, nb = (birth1e_push(cfg, t, net, ev_cell, ev_kind, ev_n, buckets, first, und) if b1e else
                          birth2_push(cfg, t, net, ev_cell, ev_kind, ev_n, buckets, first))
                learn_fl += f3
                n_ever += nb.size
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
    return dict(score=ret - cfg.c_axon * ax_end - cfg.c_dec * n_dec, ret=ret,
                ax_cost=cfg.c_axon * ax_end, n_ever=n_ever, fanin=fanin, fanout=fanout, dec_cost=cfg.c_dec * n_dec, n_wake=int(wk[0]), n_motor=n_motor, n_srow=n_srow, noise_fl=noise_fl + net.noise_acc, ro_fl=ro_fl, rule_fl=rule_fl, n_ax_fail=n_ax_fail, n_push=len(pushes), sim_wall=(body.sim_wall - sim_w0) if not mx else 0.0, grow_ret=grow_ret, N=n_end, axons=ax_end,
                ops=ops, done=done, steps=cfg.T_g + n_s, grow_q=grow_q, len_s=n_s, n_reset=n_reset,
                fwd1_fl=fwd_fl - extra_fl, act_H=ent_sum / max(n_s, 1) if mx else 0.0,
                act_Hemp=_ent(act_cnt) if mx else 0.0, n_policy=int(((net.role == 1) | (net.role == 2)).sum()),
                n_hidden=int((net.role == 2).sum()), n_wired_s=int((net.out_cnt[net.sensors] > 0).sum()), fwd_fl=fwd_fl, learn_fl=learn_fl, n_dec=n_dec,
                wall_g=t1 - t0, wall_s=t2 - t1,
                n_xcall=n_xcall, n_xev=n_xev, xops=xops)
