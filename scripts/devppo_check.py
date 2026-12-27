"""Regime A pre-check: develop -> PPO on gymnasium MuJoCo (Ant-v5 27-dim obs, Hopper-v5).

1. DEVELOP (framework): an existing genome theta, unchanged, develops a net with the devnet game
   (evo_devo_net/devnet/game.py) on an H x W grid. Game flags come from the genome's run log config;
   only H, W, in_cols, T_d are set (16x16: in_cols 16, T_d 2000; 32x32: in_cols 32, T_d 8000, the
   genome run's scale-fit grids). The input dimension is the env obs size (the policy never sees
   din; --in-vec gives each input-wired HN one input synapse per obs channel). Development stream
   (fixed): T_d obs of random-action episodes of the env (own seed), standardised with the stats of
   that stream, clipped to +-5, presented in a random time order (iid stream). Declared choice: it
   matches the input distribution the reused genome was trained on (iid ICL stream). Claim limited
   to: development sees the env's obs statistics, not its dynamics. (Measured, not used: in time
   order the genome barely divides, Hopper 16x16 N 26 E 11, 32x32 N 89 E 17; Ant N 19 / 49.)
2. EXPORT: the developed frozen net (W, sources, gate types, w_u, input gate types, b, leak) ->
   torch module with the same forward (checked against Net.frozen_batch, float64).
3. PPO (post-development learner, allowed in regime A by user direction): recurrent PPO with
   truncated BPTT over chunks; actor mean and critic are linear readouts of the net state.
   Arms (same PPO hyperparams, same env steps):
     dev  : developed net, all its weights trainable (topology mask kept, developed values = init)
     rand : CONTROL random net, same N, same in-degree multiset, same #gate synapses, same
            input-synapse mask (rows permuted), ESN init (spectral radius 0.9), newborn leaks/w_u.
            It inherits these topology statistics (in-degrees, input mask) from development.
     mlp  : CONTROL standard PPO MLP (--hidden, default 64) x2 tanh actor + same-size critic.
FLOPs (analytic): rollout fwd per env step F, training epochs * 3F per sample (bwd ~ 2x fwd), Adam
~10 flops / param / minibatch step; dev arm also reports development fwd and learn (obs + policy).
PPO obs normaliser: every arm starts from the stats of the same 8000-step random-action stream
(prior count 8000).
ES cost of the genome (reused unchanged, trained on ICL d2; logged as ES_COST): whole chain =
G1synGgsIGall_icld2_screen_s0 up to it 58 (4306 logged episodes + 64 rs-init) + SFIG2_icld2_screen_s0
(40 it, 1594 logged episodes, half 16x16 / half 32x32), times the measured per-episode cost
(fwd + learn + ridge readout) of one ICL episode of the final genome: 16x16 1.038e9, 32x32 2.058e10
(upper bound: early generations had smaller N). Amortisation: reuses needed
k >= ES_COST / (S_scratch * c_scratch - (S_dev * c_dev + D_dev)), S = env steps to a threshold,
c = PPO flops per env step, D_dev = development flops per developed net.
--env minatar:<game> (space_invaders, asterix): obs = flattened (C,10,10) binary screen as input
channels (din 600 / 400), 6 discrete actions (categorical head), sticky 0.1, cap 1000; --arm cnn is
the CONTROL net of baselines/ppo_minatar.py. Measured: with din >= 50 the genome barely divides
(SI 16x16 N 18, 32x32 N 42-48, raw or standardised obs; Gaussian iid din 50/100/600 -> N 47/20/18 vs
din 4/11/27 -> 256/256/248). --in-layout retino (game rule, see game.py): each input HN reads the C
channels of one pixel (C = 6 SI, 4 Asterix); the rand CONTROL keeps the same rows (permuted).
Example: python scripts/devppo_check.py --env Ant-v5 --arm dev --grid 16 --steps 20480 --seed 0
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from evo_devo_net.devnet import game as G  # noqa: E402

GENOME_LOG = "runs/devnet/SFIG2_icld2_screen_s0.log"
GENOME_THETA = "runs/devnet/SFIG2_icld2_screen_s0_theta.npy"
GRIDS = {16: dict(H=16, W=16, in_cols=16, T_d=2000), 32: dict(H=32, W=32, in_cols=32, T_d=8000)}
OBS_CLIP = 5.0
OBS_PRIOR = 8000                      # obs-normaliser prior stream length / count (every arm)
EP_COST = {16: 1.038e9, 32: 2.058e10}  # measured ICL episode cost of the genome (fwd + learn + readout)
ES_COST = (4306 + 64) * EP_COST[16] + 797 * EP_COST[16] + 797 * EP_COST[32]
TIME_ORDER_NOTE = "time-ordered dev stream (not used): Hopper N/E 26/11 (16x16), 89/17 (32x32)"
MINATAR_NOTE = ("in-layout full on MinAtar (not used): genome stalls, SI N 18 (16x16) / 42-48 (32x32), "
                "Asterix 18 / 48; Gaussian din 50/100/600 -> N 47/20/18")


MINATAR_CAP = 1000                    # episode cap (truncation), as baselines/ppo_minatar.py
MINATAR_STICKY = 0.1


def _minatar_cls():
    import gymnasium as gym

    class MinAtarGym(gym.Env):
        """MinAtar game as a gymnasium env: obs = flattened (C, 10, 10) binary screen (float),
        6 discrete actions, sticky 0.1, cap 1000 steps (truncation). Same protocol as the CONTROL
        baselines/ppo_minatar.py runs."""

        def __init__(self, game):
            from minatar import Environment
            self.env = Environment(game, sticky_action_prob=MINATAR_STICKY)
            Hs, Ws, C = self.env.state_shape()
            self.shape = (C, Hs, Ws)
            self.observation_space = gym.spaces.Box(0.0, 1.0, (C * Hs * Ws,), np.float64)
            self.action_space = gym.spaces.Discrete(6)
            self.n = 0

        def _obs(self):
            return np.transpose(self.env.state(), (2, 0, 1)).astype(np.float64).ravel()

        def reset(self, seed=None, options=None):
            if seed is not None:
                self.env.seed(int(seed))
            self.env.reset()
            self.n = 0
            return self._obs(), {}

        def step(self, act):
            r, term = self.env.act(int(act))
            self.n += 1
            return self._obs(), float(r), bool(term), (not term) and self.n >= MINATAR_CAP, {}

    return MinAtarGym


def is_minatar(env_id):
    return env_id.startswith("minatar:")


def make_env(env_id, **kw):
    import gymnasium as gym
    if is_minatar(env_id):
        return _minatar_cls()(env_id.split(":", 1)[1])
    if env_id.startswith("Ant"):
        kw.setdefault("include_cfrc_ext_in_observation", False)
    return gym.make(env_id, **kw)


def rand_action(env, rng):
    sp = env.action_space
    if hasattr(sp, "n"):
        return int(rng.integers(sp.n))
    return rng.uniform(-1, 1, sp.shape)


# ---------------------------------------------------------------- development
def random_obs_stream(env_id, T, seed):
    """T obs of concatenated random-action episodes (own seed) + episode-start flags."""
    env = make_env(env_id)
    rng = np.random.default_rng(seed)
    o, _ = env.reset(seed=int(seed))
    O, st = [], []
    start = True
    for _ in range(T):
        O.append(o)
        st.append(start)
        o, _, term, trunc, _ = env.step(rand_action(env, rng))
        start = term or trunc
        if start:
            o, _ = env.reset(seed=int(rng.integers(1 << 30)))
    return np.asarray(O, np.float64), np.asarray(st)


def develop(env_id, grid, seed, log=GENOME_LOG, theta_path=GENOME_THETA, obs_norm=True,
            in_layout="full", in_C=1):
    """Returns (net, info dict, obs mean, obs std). Fixed iid dev stream (random time order)."""
    with open(log) as fh:
        conf = next(json.loads(ln[7:]) for ln in fh if ln.startswith("config "))
    keys = G.Cfg().dict()
    kw = {k: type(keys[k])(conf[k]) for k in keys if k in conf}
    kw.update(GRIDS[grid])
    kw.update(fit_alpha=0.0, in_layout=in_layout, in_C=in_C)
    cfg = G.Cfg(**kw)
    spec = G.spec_for(cfg)
    theta = np.load(theta_path)
    assert theta.shape == (spec.P,), (theta.shape, spec.P)
    O, _ = random_obs_stream(env_id, cfg.T_d, 10_000 + seed)
    mu, sd = O.mean(0), O.std(0) + 1e-8
    U = np.clip((O - mu) / sd, -OBS_CLIP, OBS_CLIP) if obs_norm else O
    U = U[np.random.default_rng(20_000 + seed).permutation(len(U))]
    din = U.shape[1]
    orig = G.input_dim_for
    G.input_dim_for = lambda c: din                 # env obs size (I/O layout only)
    try:
        net = G.Net(cfg, seed)
    finally:
        G.input_dim_for = orig
    t0 = time.time()
    net.develop(theta, spec, U)
    net.frozen_flag = True
    c = net.cnt
    info = dict(N=net.N, E=net.edges(), P=spec.P, E_in=int((net.wu[net.alive] != 0).sum()),
                fwd_dev=c["fwd"], learn_dev=c["obs"] + c["pol"], dev_s=round(time.time() - t0, 1),
                ops=c["ops"].tolist(), T_d=cfg.T_d)
    if in_layout == "retino":
        info["retino_coverage"] = net.retino_coverage()
        info["n_pix"] = din // in_C
    if net.ig:
        info["E_in_gate"] = int(((net.gtu[net.alive] == 1) & (net.wu[net.alive] != 0)).sum())
    if cfg.gate_syn:
        Af = net.alive[:, None] & (net.src < net.cap)
        info["E_gate"] = int((net.gt[Af] == 1).sum())
    return net, info, mu, sd


def export(net):
    """Frozen net -> arrays: S (n, FI) source index (n = empty), W, G (gate syn), a, b, wu (n, din),
    GI (gate input syn)."""
    A = np.flatnonzero(net.alive)
    n = len(A)
    idx = np.full(net.cap + 1, -1)
    idx[A] = np.arange(n)
    S = idx[net.src[A]]
    fill = S >= 0
    out = dict(S=np.where(fill, S, n), W=np.where(fill, net.w[A], 0.0), fill=fill,
               G=((net.gt[A] == 1) & fill) if net.cfg.gate_syn else np.zeros_like(fill),
               a=net.a[A].copy(), b=net.b[A].copy(), wu=net.wu[A].copy())
    out["GI"] = ((net.gtu[A] == 1) & (out["wu"] != 0)) if net.ig else np.zeros(out["wu"].shape, bool)
    if getattr(net, "mi", False):                   # --mi: branch tags (drive synapses) and g
        out["TB"] = (net.tg[A] == 1) & fill & ~out["G"]
        out["TBI"] = (net.tgu[A] == 1) & (out["wu"] != 0) & ~out["GI"]
        out["g"] = net.gm[A].copy()
    if getattr(net, "tc", False):                   # --twocomp: x/c tags (recurrent) and r per HN
        out["TC"] = (net.tct[A] == 1) & fill
        out["r"] = net.rr[A].copy()
    return out


def tc_twin(ex, seed, p=0.5, rlo=0.005, rhi=0.5):
    """CONTROL (pre-check): the same net (same mask, values, gates) with TWO-COMP slow traces: every
    recurrent DRIVE synapse c-tagged with prob p (rng seed 4000 + seed), r ~ log-uniform [rlo, rhi] per HN."""
    rng = np.random.default_rng(4000 + seed)
    out = dict(ex)
    out["TC"] = (rng.random(ex["fill"].shape) < p) & ex["fill"] & ~ex["G"]
    out["r"] = np.exp(rng.uniform(np.log(rlo), np.log(rhi), len(ex["a"])))
    return out


def mi_twin(ex, seed, p=0.5, g=1.0):
    """CONTROL (pre-check): the same net (same mask, values, gates) with MI-DEND dendrites: every
    drive synapse (recurrent and input) tagged B with prob p (rng seed 3000 + seed), g for every HN."""
    rng = np.random.default_rng(3000 + seed)
    out = dict(ex)
    out["TB"] = (rng.random(ex["fill"].shape) < p) & ex["fill"] & ~ex["G"]
    out["TBI"] = (rng.random(ex["wu"].shape) < p) & (ex["wu"] != 0) & ~ex["GI"]
    out["g"] = np.full(len(ex["a"]), float(g))
    return out


def random_like(ex, seed, rho=0.9, IN0=0.5):
    """CONTROL random net: same n, in-degree multiset, #gate synapses, input mask rows permuted
    (retino: the same per-pixel C-channel rows, same coverage), values ~U[-1,1]*IN0/sqrt(row nnz)."""
    rng = np.random.default_rng(1000 + seed)
    n, FI = ex["W"].shape
    din = ex["wu"].shape[1]
    deg = rng.permutation(ex["fill"].sum(1))
    S = np.full((n, FI), n)
    fill = np.zeros((n, FI), bool)
    for i in range(n):
        k = int(deg[i])
        if k:
            S[i, :k] = rng.choice(np.delete(np.arange(n), i), k, replace=False)
            fill[i, :k] = True
    W = np.where(fill, rng.standard_normal((n, FI)), 0.0)
    M = np.zeros((n, n))
    np.add.at(M, (np.repeat(np.arange(n), FI)[fill.ravel()], S[fill]), W[fill])
    r = np.abs(np.linalg.eigvals(M)).max()
    W *= rho / max(r, 1e-9)
    G = np.zeros((n, FI), bool)
    fi = np.flatnonzero(fill.ravel())
    G.ravel()[rng.choice(fi, int(ex["G"].sum()), replace=False)] = True
    perm = rng.permutation(n)
    mask = ex["wu"][perm] != 0
    k = np.maximum(mask.sum(1, keepdims=True), 1)
    wu = np.where(mask, rng.uniform(-1, 1, (n, din)) * IN0 / np.sqrt(k), 0.0)
    gim = np.flatnonzero(mask.ravel())
    GI = np.zeros((n, din), bool)
    GI.ravel()[rng.choice(gim, int(ex["GI"].sum()), replace=False)] = True
    out = dict(S=S, W=W, fill=fill, G=G, a=0.1 + 0.9 * rng.random(n), b=np.zeros(n), wu=wu, GI=GI)
    if "g" in ex:                                   # --mi: same #B tags (drive syns), g permuted
        TB = np.zeros((n, FI), bool)
        fd = np.flatnonzero((fill & ~G).ravel())
        TB.ravel()[rng.choice(fd, min(int(ex["TB"].sum()), len(fd)), replace=False)] = True
        TBI = np.zeros((n, din), bool)
        md = np.flatnonzero((mask & ~GI).ravel())
        TBI.ravel()[rng.choice(md, min(int(ex["TBI"].sum()), len(md)), replace=False)] = True
        out.update(TB=TB, TBI=TBI, g=rng.permutation(ex["g"]))
    if "r" in ex:                                   # --twocomp: same #c tags, r permuted
        TC = np.zeros((n, FI), bool)
        TC.ravel()[rng.choice(fi, int(ex["TC"].sum()), replace=False)] = True
        out.update(TC=TC, r=rng.permutation(ex["r"]))
    return out


def fwd_flops(ex):
    """Per-step forward flops, same counts as Net.frozen_batch: 2E + 8n + 2 E_in + 5 E_gate + 5 E_in_gate
    [+ 3n with --mi]."""
    return (2 * int(ex["fill"].sum()) + 8 * len(ex["a"]) + 2 * int((ex["wu"] != 0).sum())
            + 5 * int(ex["G"].sum()) + 5 * int(ex["GI"].sum()) + (3 * len(ex["a"]) if "g" in ex else 0)
            + (3 * len(ex["a"]) + int(ex["TC"].sum()) if "r" in ex else 0))


# ---------------------------------------------------------------- torch modules
def torch_modules():
    import torch
    import torch.nn as nn

    class RecNet(nn.Module):
        """x <- (1-a) x + a tanh((sum_drive W x_S + sum_drive_in wu u) * prod_gate sig(W x_S)
        * prod_gate_in sig(wu u) + b). Topology (S, fill, G, GI, wu mask) fixed; values trainable.
        --mi export (keys TB, TBI, g): the drive sum s = a + b becomes a + b + g a b (a, b = A-/B-tagged
        drive sums incl. input synapses); tags and g are fixed buffers."""

        def __init__(self, ex, dtype=torch.float32):
            super().__init__()
            t = lambda v, dt=dtype: torch.as_tensor(np.asarray(v), dtype=dt)  # noqa: E731
            self.n, self.FI = ex["W"].shape
            self.register_buffer("S", torch.as_tensor(ex["S"], dtype=torch.long))
            self.register_buffer("fill", t(ex["fill"]))
            self.register_buffer("G", torch.as_tensor(ex["G"], dtype=torch.bool))
            self.register_buffer("umask", t(ex["wu"] != 0))
            self.register_buffer("GI", torch.as_tensor(ex["GI"], dtype=torch.bool))
            self.W = nn.Parameter(t(ex["W"]))
            self.wu = nn.Parameter(t(ex["wu"]))
            self.b = nn.Parameter(t(ex["b"]))
            self.a = nn.Parameter(t(ex["a"]))
            self.has_g, self.has_gi = bool(ex["G"].any()), bool(ex["GI"].any())
            gi_r, gi_c = np.nonzero(ex["GI"])                       # gate input synapses (sparse)
            self.register_buffer("gi_r", torch.as_tensor(gi_r, dtype=torch.long))
            self.register_buffer("gi_c", torch.as_tensor(gi_c, dtype=torch.long))
            self.register_buffer("dmask", t((ex["wu"] != 0) & ~ex["GI"]))
            self.mi = "g" in ex                                     # --mi: s = a + b + g a b
            if self.mi:                                             # tags, g fixed (buffers)
                self.register_buffer("TB", torch.as_tensor(ex["TB"], dtype=torch.bool))
                self.register_buffer("bimask", t(ex["TBI"]))
                self.register_buffer("g", t(ex["g"]))
            self.tc = "r" in ex                                     # --twocomp: state [x, c]
            if self.tc:                                             # tags, r fixed (buffers)
                self.register_buffer("TC", torch.as_tensor(ex["TC"], dtype=torch.bool))
                self.register_buffer("r", t(ex["r"]))

        def n_params(self):
            return int(self.fill.sum() + self.umask.sum()) + 2 * self.n

        def init_state(self, B):
            return torch.zeros(B, 2 * self.n if self.tc else self.n, dtype=self.W.dtype)

        def xof(self, h):
            """Fast state x of a state h (--twocomp state is [x, c]; readout reads x only)."""
            return h[..., :self.n] if self.tc else h

        def forward(self, x, u):
            W = self.W * self.fill
            if self.tc:
                x, c = x[:, :self.n], x[:, self.n:]
            xp = torch.cat([x, torch.zeros_like(x[:, :1])], 1)
            if self.tc:                                             # c-tagged synapses read c_src
                cp = torch.cat([c, torch.zeros_like(c[:, :1])], 1)
                wx = W * torch.where(self.TC, cp[:, self.S], xp[:, self.S])
            else:
                wx = W * xp[:, self.S]                              # (B, n, FI)
            dr = u @ (self.wu * self.dmask).T                       # drive-type input synapses
            if self.has_g:
                dr = dr + torch.where(self.G, 0.0, wx).sum(2)
                gg = torch.where(self.G, torch.sigmoid(wx), 1.0).prod(2)
            else:
                dr = dr + wx.sum(2)
                gg = 1.0
            if self.mi:                                             # B-tagged drive sum
                bs = torch.where(self.TB, wx, 0.0).sum(2) + u @ (self.wu * self.bimask).T
                dr = dr + self.g * (dr - bs) * bs
            if self.has_gi:                                         # prod sigmoid over gate inputs
                z = self.wu[self.gi_r, self.gi_c] * u[:, self.gi_c]  # (B, E_in_gate)
                lg = torch.zeros_like(x).index_add_(1, self.gi_r, torch.nn.functional.logsigmoid(z))
                gg = gg * lg.exp()
            a = self.a.clamp(0.01, 1.0)
            xn = (1 - a) * x + a * torch.tanh(dr * gg + self.b)
            if self.tc:                                             # c += r (x - c)
                return torch.cat([xn, c + self.r * (xn - c)], 1)
            return xn

    def ortho(layer, std, bias=0.0):
        nn.init.orthogonal_(layer.weight, std)
        nn.init.constant_(layer.bias, bias)
        return layer

    class RecAgent(nn.Module):
        def __init__(self, ex, nact, discrete=False):
            super().__init__()
            self.discrete = discrete
            self.core = RecNet(ex)
            n = self.core.n
            self.actor = ortho(nn.Linear(n, nact), 0.01)
            self.critic = ortho(nn.Linear(n, 1), 1.0)
            self.logstd = nn.Parameter(torch.zeros(nact))

        def n_eff(self):
            """Trainable parameters (masked-out input/recurrent entries not counted)."""
            return self.core.n_params() + sum(q.numel() for q in (*self.actor.parameters(),
                                                                   *self.critic.parameters(), self.logstd))

        def init_state(self, B):
            return self.core.init_state(B)

        def step(self, h, o):
            h = self.core(h, o)
            hx = self.core.xof(h)
            return self.actor(hx), self.critic(hx)[:, 0], h

    def mlp(din, H, layers, out, std):
        mods, d = [], din
        for _ in range(layers):
            mods += [ortho(nn.Linear(d, H), 2 ** .5), nn.Tanh()]
            d = H
        return nn.Sequential(*mods, ortho(nn.Linear(d, out), std))

    class MLPAgent(nn.Module):
        def __init__(self, din, nact, H=64, layers=2, discrete=False):
            super().__init__()
            self.discrete = discrete
            self.pi = mlp(din, H, layers, nact, 0.01)
            self.v = mlp(din, H, layers, 1, 1.0)
            self.logstd = nn.Parameter(torch.zeros(nact))

        def init_state(self, B):
            return torch.zeros(B, 1)

        def step(self, h, o):
            return self.pi(o), self.v(o)[:, 0], h

    class CNNAgent(MLPAgent):
        """CONTROL: the MinAtar-paper net of baselines/ppo_minatar.py (Conv 3x3 x16, ReLU, FC 128,
        ReLU, head), separate actor and critic."""

        def __init__(self, shape, nact, discrete=True):
            nn.Module.__init__(self)
            self.discrete, self.shape = discrete, shape
            C, Hs, Ws = shape

            def net(out):
                return nn.Sequential(nn.Unflatten(1, shape), nn.Conv2d(C, 16, 3, 1), nn.ReLU(),
                                     nn.Flatten(), nn.Linear(16 * (Hs - 2) * (Ws - 2), 128),
                                     nn.ReLU(), nn.Linear(128, out))
            self.pi, self.v = net(nact), net(1)
            self.logstd = nn.Parameter(torch.zeros(nact))

    return RecNet, RecAgent, MLPAgent, CNNAgent


def check_export(net, ex, T=50, B=4, seed=0):
    """max |torch - numpy frozen_batch| over T steps of random inputs (float64)."""
    import torch
    RecNet = torch_modules()[0]
    ms, _ = net.frozen_batch()
    step = ms(B)
    m = RecNet(ex, dtype=torch.float64)
    rng = np.random.default_rng(seed)
    x = m.init_state(B)
    err = 0.0
    with torch.no_grad():
        for _ in range(T):
            u = rng.standard_normal((B, ex["wu"].shape[1]))
            xn = step(u)
            x = m(x, torch.as_tensor(u))
            err = max(err, float(np.abs(m.xof(x).numpy() - xn).max()))
    return err


# ---------------------------------------------------------------- PPO
class RunStat:
    def __init__(self, shape, mean=None, var=None, count=1e-4):
        self.mean = np.zeros(shape) if mean is None else np.array(mean, np.float64)
        self.var = np.ones(shape) if var is None else np.array(var, np.float64)
        self.count = count

    def update(self, x):
        bm, bv, bc = x.mean(0), x.var(0), x.shape[0]
        d = bm - self.mean
        tot = self.count + bc
        self.mean = self.mean + d * bc / tot
        self.var = (self.var * self.count + bv * bc + d ** 2 * self.count * bc / tot) / tot
        self.count = tot


def policy_dist(agent, mu):
    import torch
    if agent.discrete:
        return torch.distributions.Categorical(logits=mu)
    return torch.distributions.Normal(mu, agent.logstd.exp())


def logp(dist, act):
    lp = dist.log_prob(act)
    return lp if lp.dim() == 1 else lp.sum(1)


def ppo(agent, env_id, steps, seed, obs_init, a, log, fwd):
    import gymnasium as gym
    import torch
    torch.manual_seed(seed)
    np.random.seed(seed)
    ne, T, L = a.num_envs, a.rollout, a.chunk
    envs = gym.vector.SyncVectorEnv([lambda: make_env(env_id) for _ in range(ne)],
                                    autoreset_mode=gym.vector.AutoresetMode.SAME_STEP)
    disc = hasattr(envs.single_action_space, "n")
    nact = envs.single_action_space.n if disc else envs.single_action_space.shape[0]
    ostat = RunStat(None, obs_init[0], obs_init[1] ** 2, obs_init[2])
    rstat, ret_acc = RunStat(()), np.zeros(ne)
    norm = ((lambda o: np.clip((o - ostat.mean) / np.sqrt(ostat.var + 1e-8), -OBS_CLIP, OBS_CLIP))
            if a.obs_norm else (lambda o: o))
    opt = torch.optim.Adam(agent.parameters(), lr=a.lr, eps=1e-5)
    n_upd = max(1, steps // (ne * T))
    o, _ = envs.reset(seed=seed)
    ostat.update(o)
    on = torch.as_tensor(norm(o), dtype=torch.float32)
    h = agent.init_state(ne)
    done_prev = torch.ones(ne)
    ep_ret, rets = np.zeros(ne), []
    tstep, marks, t0 = 0, {}, time.time()
    thr = [float(v) for v in a.thresholds.split(",")]
    nP = agent.n_eff() if hasattr(agent, "n_eff") else sum(p.numel() for p in agent.parameters())
    t_roll = t_train = 0.0
    for upd in range(n_upd):
        for g in opt.param_groups:
            g["lr"] = a.lr * (1 - upd / n_upd)
        tr0 = time.time()
        bo = torch.zeros(T, ne, on.shape[1])
        ba = torch.zeros(T, ne, dtype=torch.long) if disc else torch.zeros(T, ne, nact)
        blp, bv = torch.zeros(T, ne), torch.zeros(T, ne)
        br, bd, bh0 = torch.zeros(T, ne), torch.zeros(T, ne), []
        with torch.no_grad():
            for t in range(T):
                h = h * (1 - done_prev)[:, None]
                if t % L == 0:
                    bh0.append(h.clone())
                bo[t], bd[t] = on, done_prev
                mu, v, h = agent.step(h, on)
                dist = policy_dist(agent, mu)
                act = dist.sample()
                ba[t], blp[t], bv[t] = act, logp(dist, act), v
                o, r, term, trunc, _ = envs.step(act.numpy() if disc else np.clip(act.numpy(), -1, 1))
                ep_ret += r
                ret_acc = ret_acc * a.gamma + r
                rstat.update(ret_acc)
                br[t] = torch.as_tensor(np.clip(r / np.sqrt(rstat.var + 1e-8), -10, 10)
                                        if a.reward_norm else r)
                dn = term | trunc
                for e in np.flatnonzero(dn):
                    rets.append(ep_ret[e])
                    ep_ret[e] = 0
                    ret_acc[e] = 0
                ostat.update(o)
                on = torch.as_tensor(norm(o), dtype=torch.float32)
                done_prev = torch.as_tensor(dn, dtype=torch.float32)   # trunc treated as term
            _, v_last, _ = agent.step(h * (1 - done_prev)[:, None], on)
        tstep += ne * T
        adv = torch.zeros(T, ne)
        last = 0
        for t in reversed(range(T)):
            nnt = 1 - (done_prev if t == T - 1 else bd[t + 1])
            nv = v_last if t == T - 1 else bv[t + 1]
            delta = br[t] + a.gamma * nv * nnt - bv[t]
            last = delta + a.gamma * a.lam * nnt * last
            adv[t] = last
        retn = adv + bv
        tr1 = time.time()
        H0 = torch.stack(bh0)                                    # (nch, ne, n)
        nch = T // L
        seqs = np.array([(c, e) for c in range(nch) for e in range(ne)])
        mb = len(seqs) // a.minibatches
        for _ in range(a.epochs):
            perm = np.random.permutation(len(seqs))
            for k in range(a.minibatches):
                sel = seqs[perm[k * mb:(k + 1) * mb]]
                cs, es = torch.as_tensor(sel[:, 0]), torch.as_tensor(sel[:, 1])
                hh = H0[cs, es]
                lps, vs, ents = [], [], []
                for t in range(L):
                    tt = cs * L + t
                    if t:
                        hh = hh * (1 - bd[tt, es])[:, None]
                    mu, v, hh = agent.step(hh, bo[tt, es])
                    dist = policy_dist(agent, mu)
                    lps.append(logp(dist, ba[tt, es]))
                    ents.append(dist.entropy() if disc else dist.entropy().sum(1))
                    vs.append(v)
                tt = cs[None] * L + torch.arange(L)[:, None]          # (L, mb)
                lp, v = torch.stack(lps), torch.stack(vs)
                A_ = adv[tt, es[None]]
                A_ = (A_ - A_.mean()) / (A_.std() + 1e-8)
                ratio = (lp - blp[tt, es[None]]).exp()
                pl = torch.max(-A_ * ratio, -A_ * ratio.clamp(1 - a.clip, 1 + a.clip)).mean()
                vl = 0.5 * ((v - retn[tt, es[None]]) ** 2).mean()
                opt.zero_grad()
                (pl + a.vf * vl - a.ent * torch.stack(ents).mean()).backward()
                torch.nn.utils.clip_grad_norm_(agent.parameters(), 0.5)
                opt.step()
        t_roll += tr1 - tr0
        t_train += time.time() - tr1
        recent = float(np.mean(rets[-20:])) if rets else float("nan")
        for th in thr:
            if th not in marks and rets and recent >= th:
                marks[th] = tstep
        if upd % a.log_every == 0 or upd == n_upd - 1:
            line = (f"upd {upd} steps {tstep} ret20 {recent:.1f} eps {len(rets)} "
                    f"{'ent' if disc else 'std'} {(torch.stack(ents).mean() if disc else agent.logstd.exp().mean()).item():.3f} pl {pl.item():.4f} vl {vl.item():.4f} "
                    f"roll {t_roll:.0f}s train {t_train:.0f}s")
            print(line, flush=True)
            log.write(line + "\n")
            log.flush()
    train_fl = fwd * (1 + a.epochs * 3) + 10 * nP * a.epochs * a.minibatches / (ne * T)
    envs.close()
    return dict(final_ret20=float(np.mean(rets[-20:])) if rets else float("nan"),
                marks={str(k): v for k, v in marks.items()}, eps=len(rets), steps=tstep,
                wall=round(time.time() - t0, 1), roll_s=round(t_roll, 1), train_s=round(t_train, 1),
                ppo_flops_per_step=train_fl, n_params=nP), ostat


def eval_det(agent, env_id, ostat, n_ep, seed, obs_norm=True):
    """Deterministic (mean / argmax action) return of the current policy, n_ep episodes. MinAtar:
    held-out seeds 10^6 + 1000 seed + k as baselines/ppo_minatar.py's greedy eval."""
    import torch
    env = make_env(env_id)
    rs = []
    for k in range(n_ep):
        o, _ = env.reset(seed=(10 ** 6 + 1000 * seed + k) if is_minatar(env_id) else 50_000 + seed * 100 + k)
        h = agent.init_state(1)
        R, done = 0.0, False
        while not done:
            on = np.clip((o - ostat.mean) / np.sqrt(ostat.var + 1e-8), -OBS_CLIP, OBS_CLIP) if obs_norm else o
            with torch.no_grad():
                mu, _, h = agent.step(h, torch.as_tensor(on[None], dtype=torch.float32))
            o, r, term, trunc, _ = env.step(int(mu[0].argmax()) if agent.discrete
                                            else np.clip(mu[0].numpy(), -1, 1))
            R += r
            done = term or trunc
        rs.append(R)
    return float(np.mean(rs))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--env", default="Ant-v5")
    p.add_argument("--arm", choices=["dev", "rand", "mlp", "cnn"], required=True)
    p.add_argument("--grid", type=int, default=16, choices=[16, 32])
    p.add_argument("--hidden", type=int, default=64, help="mlp arm width (size check)")
    p.add_argument("--in-layout", dest="in_layout", default="full", choices=["full", "retino"],
                   help="dev/rand arms: game input layout (retino: C channels of one pixel per input HN)")
    p.add_argument("--layers", type=int, default=2, help="mlp arm hidden layers")
    p.add_argument("--ent", type=float, default=0.0, help="entropy coefficient")
    p.add_argument("--reward-norm", dest="reward_norm", type=int, default=1)
    p.add_argument("--obs-norm", dest="obs_norm", type=int, default=1,
                   help="1: standardise obs (8000-step prior, running); 0: raw obs (dev stream too)")
    p.add_argument("--steps", type=int, default=20480)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--num-envs", dest="num_envs", type=int, default=8)
    p.add_argument("--rollout", type=int, default=256)
    p.add_argument("--chunk", type=int, default=32)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--minibatches", type=int, default=4)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--lam", type=float, default=0.95)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--vf", type=float, default=0.5)
    p.add_argument("--thresholds", default="0,500,1000,2000")
    p.add_argument("--eval-eps", dest="eval_eps", type=int, default=5)
    p.add_argument("--log-every", dest="log_every", type=int, default=5)
    p.add_argument("--log", default="")
    a = p.parse_args()
    import torch
    torch.set_num_threads(1)
    tag = {"mlp": f"mlp{a.hidden}" + (f"L{a.layers}" if a.layers != 2 else ""), "cnn": "cnn"}.get(
        a.arm, f"{a.arm}{a.grid}")
    label = "DEV" if a.arm == "dev" else "CONTROL"
    a.log = a.log or f"runs/devppo/{'' if label == 'DEV' else 'CONTROL_'}{a.env.replace(':', '_')}_{tag}_s{a.seed}.log"
    os.makedirs(os.path.dirname(a.log), exist_ok=True)
    log = open(a.log, "a")
    log.write("config " + json.dumps(dict(vars(a), label=label, dev_stream="iid (time-shuffled)",
                                          note=TIME_ORDER_NOTE, ES_COST=ES_COST,
                                          **({"minatar_note": MINATAR_NOTE} if is_minatar(a.env) else {})))
              + "\n")
    _, RecAgent, MLPAgent, CNNAgent = torch_modules()
    env = make_env(a.env)
    disc = hasattr(env.action_space, "n")
    din = env.observation_space.shape[0]
    nact = env.action_space.n if disc else env.action_space.shape[0]
    head = {}
    O, _ = random_obs_stream(a.env, OBS_PRIOR, 10_000 + a.seed)
    obs_init = (O.mean(0), O.std(0) + 1e-8, float(OBS_PRIOR))   # same in every arm
    if a.arm == "mlp":
        H = a.hidden
        Ly = a.layers
        agent = MLPAgent(din, nact, H, Ly, disc)
        lay = 2 * (din * H + (Ly - 1) * H * H) + 8 * H * Ly            # one net, tanh 8 per unit
        fwd = 2 * lay + 2 * H * (nact + 1)
    elif a.arm == "cnn":
        agent = CNNAgent(env.shape, nact, disc)
        C, Hs, Ws = env.shape
        one = 2 * C * 9 * 16 * (Hs - 2) * (Ws - 2) + 2 * 16 * (Hs - 2) * (Ws - 2) * 128 + 16 * (Hs - 2) * (Ws - 2) + 128
        fwd = 2 * one + 2 * 128 * (nact + 1)
    else:
        net, info, _, _ = develop(a.env, a.grid, a.seed, obs_norm=bool(a.obs_norm), in_layout=a.in_layout,
                                  in_C=env.shape[0] if is_minatar(a.env) else 1)
        ex = export(net)
        head.update(info, export_err=check_export(net, ex))
        if a.arm == "rand":
            ex = random_like(ex, a.seed)
        agent = RecAgent(ex, nact, disc)
        fwd = fwd_flops(ex) + 2 * ex["W"].shape[0] * (nact + 1)
        head.update(fwd_net=fwd_flops(ex), n_core=agent.core.n_params())
    ostat0 = RunStat(None, obs_init[0], obs_init[1] ** 2, obs_init[2])
    head["step0_det_ret"] = eval_det(agent, a.env, ostat0, a.eval_eps, a.seed, a.obs_norm)
    head["fwd_per_step"] = fwd
    head["arm"] = f"{label} {tag}"
    if a.arm == "rand":
        head["note"] = "CONTROL: inherits in-degree multiset, #gate syn, input mask from development"
    line = "HEAD " + json.dumps(head, default=float)
    print(line, flush=True)
    log.write(line + "\n")
    res, ostat = ppo(agent, a.env, a.steps, a.seed, obs_init, a, log, fwd)
    res["final_det_ret"] = eval_det(agent, a.env, ostat, a.eval_eps, a.seed, a.obs_norm)
    if a.arm == "dev":
        res["dev_flops_total"] = head["fwd_dev"] + head["learn_dev"]
        res["dev_flops_per_ppo_step"] = res["dev_flops_total"] / max(res["steps"], 1)
        res["learn_dev/fwd_dev"] = head["learn_dev"] / head["fwd_dev"]
        res["ES_COST"] = ES_COST
        res["amortise"] = "k >= ES_COST / (S_scratch*c_scratch - (S_dev*c_dev + D_dev))"
    res["arm"] = f"{label} {tag}"
    line = "RESULT " + json.dumps(res, default=float)
    print(line, flush=True)
    log.write(line + "\n")
    log.close()


if __name__ == "__main__":
    main()
