"""Closed-loop exploration tasks for game G1 (design C, coordinator 2026-12-27; env side tasks2/closedloop.py).

The animal lives in the real environment for the whole ES evaluation; no trained head, no post-dev training.
I/O layout (fixed game rules): input-wired HNs as in every task (column < in_cols, --in-vec layout);
motor HNs = alive HNs in the motor region (column >= W - out_cols); motor group of HN i = row(i) % n_out;
motor readout y_j = mean x over the alive motor HNs of group j (0 if none); the env takes argmax(y)
(discrete) or clip(y, -1, 1) (continuous); --motor-temp T > 0 (discrete): the action is sampled from
softmax(y / T) with one CRN hash uniform per step (stream MOTOR_STREAM, net seed, global step t), counted
in readout flops. --n-seed-out seeds that many motor HNs at column W-1 (rows
centred, like the input/hidden seeds). Global dopamine da = EMA of the env reward (rate DA_RATE, fixed,
0 at the start of the evaluation, never reset by env episodes); it is an obs-bank entry only (visible to
the policy through --obs-proj, as every bank feature) and never touches the net.
Episode structure: development = T_d env steps in env episodes from the dev seed (the net's state x [X, c]
is reset to 0 at every env episode start; structure kept), policy calls every K steps per HN exactly as
Net.develop (stagger, --gate). Scoring = n_val fresh env episodes from the readout seed (state reset per
episode). --lifelong 0: frozen (frozen_flag, any write asserts; no policy calls; history writes not
counted). --lifelong 1: the policy keeps its K-step calls during scoring (all its obs/pol counted).
Score = mean scored-episode return. Step-0 (TEST only): the seed net scored frozen, no development.
Cost: fwd = all forward flops (dev + scoring, Net.step counts) + motor readout; fwd_dev = dev only;
learn = obs + pol (dev, plus scoring when lifelong); readout = motor readout flops.
"""
import numpy as np

from evo_devo_net.genome.policy import hash_uniform
from evo_devo_net.tasks2 import closedloop as CLP
from evo_devo_net.tasks2 import loco as LO

from . import game as G

MOTOR_STREAM = 991_000_003           # hash stream of the --motor-temp action draws
SOFTMAX_FL = 14                       # per output: subtract max, divide, exp ~10, sum, cumsum
HASH_FL = 12                          # one hash uniform
DA_RATE = 0.01                        # dopamine EMA rate per env step (fixed)
CLOSED_DEV_TEST_SEED = 2031           # fixed dev env seed of the reported TEST
CLOSED_TEST_SEED = 7272               # fixed scoring env seed of the reported TEST
N_TEST = 50                           # TEST scored episodes


def motor_groups(net, n_out):
    """(motor HN ids, their group) of the alive HNs in the motor region."""
    c = net.cfg
    A = np.flatnonzero(net.alive)
    m = A[net.pos[A, 1] >= c.W - c.out_cols]
    return m, net.pos[m, 0] % n_out


def readout(net, n_out):
    if not net.sc_on:
        m, g = motor_groups(net, n_out)
    else:                                                   # the same HNs until the next policy call
        if net.mg is None:
            net.mg = motor_groups(net, n_out)
        m, g = net.mg
    s = np.bincount(g, weights=net.x[m], minlength=n_out)
    k = np.bincount(g, minlength=n_out)
    return np.where(k > 0, s / np.maximum(k, 1), 0.0), CLP.readout_flops(len(m), n_out)


def act(net, y, t, discrete):
    """Env action input from the motor readout: argmax / clip in the env (motor_temp 0), or (discrete,
    motor_temp > 0) a one-hot action sampled from softmax(y / motor_temp) with one CRN hash uniform of
    the game stream (net seed, step t). Returns (env input, flops)."""
    T = net.cfg.motor_temp
    if not discrete or T <= 0:
        return y, 0
    p = np.exp((y - y.max()) / T)
    p /= p.sum()
    u = hash_uniform(net.seed + MOTOR_STREAM, t, np.array([0]), 1)[0, 0]
    a = min(int(np.searchsorted(np.cumsum(p), u)), len(y) - 1)
    return np.eye(len(y))[a], SOFTMAX_FL * len(y) + HASH_FL


def reset_state(net):
    """Episode start: zero the dynamic state (not the structure / parameters)."""
    if net.tk:
        net.tk_ep = 0                                       # no history pair across episodes
    net.x[:] = 0.0
    if net.cell:
        net.cx[:] = 0.0
    if net.nm:
        net.X[:] = 0.0
    if net.tc:
        net.cv[:] = 0.0


def _calls(net, theta, spec, t):
    """One step of policy scheduling, exactly as Net.develop."""
    ids = np.flatnonzero(net.alive & (net.next_call == t))
    if net.cfg.gate:
        net.cnt["hn_steps"] += net.N
    if len(ids):
        net.next_call[ids] += net.cfg.K
        if net.cfg.gate:
            ids = net._gate(ids, theta, spec, t)
        if len(ids):
            net.policy_call(ids, theta, spec, t)
        net.keep_arrays(True)


def live(net, env, n_steps, n_eps, n_out, theta=None, spec=None, t0=0):
    """Run the net in env for n_steps steps (n_eps=None) or n_eps whole episodes. theta given: policy
    calls at the global step t (from t0). Returns (returns of finished episodes, steps, readout flops, t)."""
    discrete = CLP.TASKS[net.cfg.task]["discrete"]
    rets, ro, t, steps = [], 0.0, t0, 0
    u = env.reset()
    reset_state(net)
    R = 0.0
    net.keep_arrays(True)
    while True:
        net.step(u)
        y, fl = readout(net, n_out)
        y, fa = act(net, y, t, discrete)
        ro += fl + fa
        u, r, done = env.step(y)
        net.da += DA_RATE * (r - net.da)
        if net.tk and not net.frozen_flag:                  # dopamine is an HN obs: 3 per step
            net.cnt["obs"] += 3
        R += r
        steps += 1
        if theta is not None:
            _calls(net, theta, spec, t)
        t += 1
        if done:
            rets.append(R)
            R = 0.0
            if n_eps is not None and len(rets) >= n_eps:
                break
            u = env.reset()
            reset_state(net)
        if n_eps is None and steps >= n_steps:
            break
    net.keep_arrays(False)
    return rets, steps, ro, t


def episode_closed(theta, spec, cfg, ep_seed, test=False):
    T = CLP.TASKS[cfg.task]
    n_out = T["n_out"]
    assert cfg.n_seed_out >= 0 and cfg.W - cfg.out_cols > cfg.in_cols, "motor region must not overlap input"
    assert not cfg.stf and cfg.delay == 0 and not cfg.obs_ema, "closed loop: no stf / delay / obs-ema"
    dseed, rseed = (CLOSED_DEV_TEST_SEED, CLOSED_TEST_SEED) if test else G.data_seeds(ep_seed)
    n_sc = N_TEST if test else cfg.n_val
    kw = {}
    if cfg.task in LO.TASKS:                            # forward / backward pairs; one body per evaluation, dev and scoring alike
        assert n_sc % 2 == 0, "locomotion is scored on forward / backward pairs: --n-val must be even"
        kw = dict(body=LO.draw_body(cfg.task, CLOSED_TEST_SEED if test else ep_seed), ep_len=cfg.loco_len)
    out = {}
    if test:                                            # step 0: seed net, frozen, no development
        net0 = G.Net(cfg, ep_seed)
        net0.frozen_flag = True
        r0, _, _, _ = live(net0, CLP.make(cfg.task, rseed, **kw), 0, n_sc, n_out)
        out.update(step0_ret_test=float(np.mean(r0)), step0_N=net0.N)
    net = G.Net(cfg, ep_seed)
    dev_rets, _, ro_dev, t = live(net, CLP.make(cfg.task, dseed, **kw), cfg.T_d, None, n_out, theta, spec)
    G._common_out(net, cfg, out)                        # dev counts (fwd_dev, obs, pol, learn, ...)
    obs0, pol0, fwd0 = net.cnt["obs"], net.cnt["pol"], net.cnt["fwd"]
    if not cfg.lifelong:
        net.frozen_flag = True                          # scoring: any write asserts
    rets, steps, ro_sc, _ = live(net, CLP.make(cfg.task, rseed, **kw), 0, n_sc, n_out,
                                 theta if cfg.lifelong else None, spec, t)
    if not cfg.lifelong:
        assert net.cnt["pol"] == pol0
        net.cnt["obs"] = obs0                           # frozen: history writes are not needed
    else:
        out.update(obs=net.cnt["obs"], pol=net.cnt["pol"], learn=net.cnt["obs"] + net.cnt["pol"],
                   calls=net.cnt["calls"], N_end=net.N, E_end=net.edges())
    m, _ = motor_groups(net, n_out)
    out.update(score=float(np.mean(rets)), ret_val=float(np.mean(rets)), ret_sd=float(np.std(rets)),
               dev_ret=float(np.mean(dev_rets)) if dev_rets else float("nan"), dev_eps=len(dev_rets),
               n_motor=len(m), fwd=net.cnt["fwd"] + ro_dev + ro_sc, fwd_score=net.cnt["fwd"] - fwd0,
               score_steps=steps, readout=ro_dev + ro_sc,
               fwd_step=(net.cnt["fwd"] - fwd0 + ro_sc) / max(steps, 1), alpha=0.0)
    if net.tk:                                          # log only
        from .paths import path_stats
        out["paths"] = path_stats(net, m)
    if test:
        out.update(ret_test=out["ret_val"], ret_test_sd=out["ret_sd"])
    return out
