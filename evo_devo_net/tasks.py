"""What the grown network has to do ("the final net's game").

A task runs a batch of grown networks and returns a differentiable score, so the same
code gives G, the D_i ablations, lifetime learning and the gradient features.

    BooleanTask  : a Boolean function of the input bits (copy, xor, majority3, parity3)
    ForageTask   : the network is the brain of an animal that has to find food (closed loop)

Every evaluate() call gets M = B * rep networks (rep = N+1 for the ablations), stacked
env-major, so per-environment data (e.g. food positions) is repeated with repeat_interleave.
"""
from __future__ import annotations

import itertools
import math

import torch


class Task:
    n_inputs: int
    n_outputs: int
    P: int                      # length of each agent's activity pattern (observation feature)
    fresh_trials = False        # True: new trial conditions at every evaluation (no overfitting to them)

    def resample(self, B: int, gen: torch.Generator):
        """New random trial conditions for each of the B environments (called at reset)."""

    def evaluate(self, env, W, bias, alive=None, rep: int = 1) -> dict:
        """-> {"score": (M,), "acts": (M,P,N), "acc": (M,)}; differentiable in W and bias."""
        raise NotImplementedError

    def learn_loss(self, env, W, bias, alive=None, rep: int = 1) -> torch.Tensor:
        """(M,) loss per network, minimized by lifetime learning."""
        return -self.evaluate(env, W, bias, alive, rep)["score"]

    def features(self, env, acts):
        """Per-agent (corr, rescorr) features (B,N) and the target pattern (P,)."""
        z = torch.zeros(acts.shape[:2], device=acts.device)
        return z, z, torch.zeros(self.P, device=acts.device)


def propagate(env, x, W, bias, alive3, clamp, steps: int):
    """Synchronous tanh updates with input agents clamped. x, clamp (M,P,N)."""
    inp = env.is_input[None, None, :]
    for _ in range(steps):
        x = torch.where(inp, clamp, x)
        x = torch.tanh(torch.bmm(x, W) + bias[:, None, :]) * alive3
    return torch.where(inp, clamp, x)


# ----------------------------------------------------------------------------- Boolean
class BooleanTask(Task):
    def __init__(self, name: str, cfg, device):
        n = cfg.n_inputs
        bits = torch.tensor(list(itertools.product([0, 1], repeat=n)), dtype=torch.float32)
        if name == "copy":
            y = bits[:, 0]
        elif name == "xor":
            y = (bits[:, 0] + bits[:, 1]) % 2
        elif name == "majority3":
            y = (bits[:, :3].sum(1) >= 2).float()
        elif name == "parity3":
            y = bits[:, :3].sum(1) % 2
        else:
            raise ValueError(f"unknown task {name}")
        self.X = (2 * bits - 1).to(device)
        self.Y = (2 * y - 1).to(device)
        self.n_inputs, self.n_outputs, self.P = n, 1, self.X.shape[0]
        self.steps = cfg.prop_steps

    def run(self, env, W, bias, alive=None):
        M, N = W.shape[0], env.N
        if alive is None:
            alive = torch.ones(M, N, device=W.device)
        x = torch.zeros(M, self.P, N, device=W.device)
        clamp = torch.zeros_like(x)
        clamp[:, :, : self.n_inputs] = self.X[None] * alive[:, None, : self.n_inputs]
        return propagate(env, x, W, bias, alive[:, None, :], clamp, self.steps)

    def evaluate(self, env, W, bias, alive=None, rep=1):
        x = self.run(env, W, bias, alive)
        out = x[..., env.out_idx]
        return {"score": (out * self.Y).mean(-1),          # in [-1, 1], 0 for a constant output
                "acts": x,
                "acc": ((out > 0) == (self.Y > 0)).float().mean(-1)}

    def learn_loss(self, env, W, bias, alive=None, rep=1):
        out = self.run(env, W, bias, alive)[..., env.out_idx]
        return (out - self.Y).pow(2).mean(-1)

    def features(self, env, acts):
        corr = (acts * self.Y).mean(-1)                                    # match to the target
        # cascade-correlation style: does my centered activity match the remaining error?
        resid = self.Y - acts[:, env.out_idx]
        centered = acts - acts.mean(-1, keepdim=True)
        rescorr = (centered * resid[:, None, :]).mean(-1)
        return corr, rescorr, self.Y


# ----------------------------------------------------------------------------- Foraging
class ForageTask(Task):
    """The grown network is an animal's brain.

    World: the unit square with food spread as a Gaussian concentration field
    c(p) = exp(-|p - food|^2 / (2 sigma^2)). Each trial puts the animal and the food at random places.
    Inputs: a small patch of sensors around the animal (centre + 4 compass points at distance r),
    clamped to 2*c - 1 (sensor_mode "absolute"), or, by default ("weber"), the centre reports 2*c - 1
    and each compass sensor adapts to it: tanh(gain * (log c_k - log c_centre)), a signal linear in
    the direction to the food anywhere in the world. Outputs: 9 agents = 8 directions + "stay". Every world step the
    network runs net_steps propagation steps (its state carries over: cycles can act as memory),
    then the animal moves by step_size * sum_k softmax(beta * out)_k * dir_k (a soft, differentiable
    choice, so lifetime learning can backprop through the whole trajectory).
    Food eaten per step = c(animal position). Score = mean food eaten per step minus the food at the
    start position, so standing still scores 0. A trial counts as "found" if the animal ends within
    found_radius of the food.
    """

    fresh_trials = True

    DIRS = [(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1), (0, 0)]

    def __init__(self, cfg, device):
        self.n_inputs, self.n_outputs = 5, 9
        self.P = cfg.forage_trials
        self.K = cfg.forage_steps
        self.net_steps = cfg.forage_net_steps
        self.sigma = cfg.food_sigma
        self.step_size = cfg.forage_step_size
        self.beta = cfg.forage_beta
        self.found_radius = cfg.found_radius
        self.sensor_mode, self.sensor_gain = cfg.sensor_mode, cfg.sensor_gain
        self.n_phasic = cfg.local_phasic if cfg.sensor_mode == "local" else 0
        assert 0 <= self.n_phasic <= 5
        assert self.sensor_mode in ("local", "weber", "absolute"), self.sensor_mode
        self.ego = cfg.motor_frame == "ego"
        self.drive = cfg.forage_drive
        self.drive_vec = torch.zeros(9, device=device)
        self.drive_vec[0] = cfg.forage_drive                               # index 0 = forward (ego) / east
        assert cfg.motor_frame in ("ego", "world"), cfg.motor_frame
        r = cfg.local_patch if self.sensor_mode == "local" else cfg.sensor_offset
        self.offsets = torch.tensor([[0, 0], [r, 0], [0, r], [-r, 0], [0, -r]], dtype=torch.float32, device=device)
        d = torch.tensor(self.DIRS, dtype=torch.float32, device=device)
        self.dirs = d / d.norm(dim=-1, keepdim=True).clamp(min=1)          # unit steps, stay = 0
        self.device = device

    def resample(self, B, gen):
        # test trials (score, observations) and separate experience trials (lifetime learning only)
        r = torch.rand(4, B, self.P, 2, generator=gen, device=self.device)
        self.start, self.food, self.train_start, self.train_food = r
        h = 2 * math.pi * torch.rand(2, B, self.P, generator=gen, device=self.device)
        self.heading, self.train_heading = h                               # initial headings (ego frame)

    def log_conc(self, p, food):
        return -(p - food).pow(2).sum(-1) / (2 * self.sigma ** 2)

    def conc(self, p, food):
        return torch.exp(self.log_conc(p, food))

    def sense(self, a, food, prev=None):
        """(M,P,5) sensor inputs at animal positions a (M,P,2), and the state for the next call.

        local: tonic sensors report the level, tanh(1 + log c / 3); the last n_phasic sensors
        of the patch adapt and report the change since the previous step, tanh(gain * d log c)."""
        p, f = a[:, :, None, :] + self.offsets, food[:, :, None, :]
        if self.sensor_mode == "absolute":
            return 2 * self.conc(p, f) - 1, None
        if self.sensor_mode == "local":
            lc = self.log_conc(p, f)                                       # (M,P,5)
            s = torch.tanh(1 + lc / 3)
            if self.n_phasic:
                k = self.n_phasic
                d = torch.zeros_like(lc[..., -k:]) if prev is None else lc[..., -k:] - prev[..., -k:]
                s = torch.cat([s[..., :-k], torch.tanh(self.sensor_gain * d)], -1)
            return s, lc
        lc = self.log_conc(p, f)                                           # (M,P,5)
        centre = 2 * lc[..., :1].exp() - 1                                 # absolute level at the body
        rel = torch.tanh(self.sensor_gain * (lc[..., 1:] - lc[..., :1]))   # adapted compass sensors
        return torch.cat([centre, rel], -1), None

    def simulate(self, env, W, bias, alive=None, rep=1, record=False, train=False):
        M, N = W.shape[0], env.N
        if alive is None:
            alive = torch.ones(M, N, device=W.device)
        alive3 = alive[:, None, :]
        food, start, head = ((self.train_food, self.train_start, self.train_heading) if train
                             else (self.food, self.start, self.heading))
        food = food.repeat_interleave(rep, 0)                              # (M,P,2)
        a = start.repeat_interleave(rep, 0)
        th = head.repeat_interleave(rep, 0)                                # (M,P)
        c0 = self.conc(a, food)
        x = torch.zeros(M, self.P, N, device=W.device)
        out_sl = env.out_slice
        eaten, path, sstate = 0.0, [a], None
        for _ in range(self.K):
            clamp = torch.zeros_like(x)
            s, sstate = self.sense(a, food, sstate)
            clamp[:, :, : self.n_inputs] = s * alive3[:, :, : self.n_inputs]
            x = propagate(env, x, W, bias, alive3, clamp, self.net_steps)
            logits = self.beta * x[:, :, out_sl]
            if self.drive:
                logits = logits + self.drive_vec                           # innate forward drive
            probs = torch.softmax(logits, dim=-1)                          # (M,P,9)
            v = self.step_size * probs @ self.dirs                         # (M,P,2)
            if self.ego:
                # moves are relative to the heading; the heading follows the actual movement
                cos, sin = th.cos(), th.sin()
                v = torch.stack([cos * v[..., 0] - sin * v[..., 1], sin * v[..., 0] + cos * v[..., 1]], -1)
                moving = v.pow(2).sum(-1) > 1e-8
                vx = torch.where(moving, v[..., 0], torch.ones_like(th))      # safe inputs: no inf/NaN
                vy = torch.where(moving, v[..., 1], torch.zeros_like(th))     # gradients when not moving
                th = torch.where(moving, torch.atan2(vy, vx), th)
            a = (a + v).clamp(0, 1)
            eaten = eaten + self.conc(a, food)
            if record:
                path.append(a)
        score = (eaten / self.K - c0).mean(-1)
        found = ((a - food).norm(dim=-1) < self.found_radius).float().mean(-1)
        res = {"score": score, "acts": x, "acc": found}
        if record:
            res["path"] = torch.stack(path, 2)                             # (M,P,K+1,2)
            res["food"] = food
        return res

    def evaluate(self, env, W, bias, alive=None, rep=1):
        return self.simulate(env, W, bias, alive, rep)

    def learn_loss(self, env, W, bias, alive=None, rep=1):
        # learn from experience trials, never from the trials that are scored
        return -self.simulate(env, W, bias, alive, rep, train=True)["score"]


def make_task(cfg, device) -> Task:
    if cfg.task == "forage":
        return ForageTask(cfg, device)
    return BooleanTask(cfg.task, cfg, device)
