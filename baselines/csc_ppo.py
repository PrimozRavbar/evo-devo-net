"""CONTROL ONLY, not part of the system: PPO (backprop) on the Cued-Switching Cheetah.

Actor and critic: MLP 2 x 64 tanh on the 21 observations (17 body + 4 cue), or with --gru H a GRU(H) trunk
followed by one tanh layer of 64 (memory: needed for variant B, where the cue is shown only 20 steps after a
switch or body reset). Gaussian policy with a state-independent log std. Running observation normalisation and
reward scaling by the running std of the discounted return; GAE; clipped surrogate. Episode ends (1000 steps)
are treated as terminal. Same env and reward as the hypernet world (evo_devo_net/scale/csc.py, raw MuJoCo).
Logs per-task mean return (reward per step x 1000) over the last 100k env steps.
"""
from __future__ import annotations

import argparse
import collections
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from evo_devo_net.scale.csc import CSCEnv, N_TASKS, TASKS  # noqa: E402


class RunningStat:
    def __init__(self, shape):
        self.n, self.mean, self.var = 1e-4, np.zeros(shape), np.ones(shape)

    def update(self, x):
        x = np.asarray(x, dtype=np.float64)
        bn, bm, bv = x.shape[0], x.mean(0), x.var(0)
        n = self.n + bn
        d = bm - self.mean
        self.mean = self.mean + d * bn / n
        self.var = (self.var * self.n + bv * bn + d ** 2 * self.n * bn / n) / n
        self.n = n


def layer(i, o, std=np.sqrt(2)):
    lin = nn.Linear(i, o)
    nn.init.orthogonal_(lin.weight, std)
    nn.init.zeros_(lin.bias)
    return lin


class Net(nn.Module):
    """One trunk (MLP or GRU) and a linear head; out = mean torques (actor) or value (critic)."""

    def __init__(self, d, out, gru=0, h=64, head_std=1.0):
        super().__init__()
        self.gru = nn.GRU(d, gru, batch_first=False) if gru else None
        i = gru if gru else d
        self.body = nn.Sequential(layer(i, h), nn.Tanh(), *( [] if gru else [layer(h, h), nn.Tanh()]))
        self.head = layer(h, out, head_std)
        self.H = gru

    def forward(self, x, hx=None, starts=None):
        """x (T, B, d). GRU: hx (B, H) the state before x[0]; starts (T, B) 1 where a new episode begins (state reset).
        Returns out (T, B, o) and the final state."""
        if self.gru is None:
            return self.head(self.body(x)), hx
        outs = []
        for t in range(x.shape[0]):
            hx = hx * (1.0 - starts[t])[:, None]
            o, h1 = self.gru(x[t:t + 1], hx[None])
            hx = h1[0]
            outs.append(o[0])
        return self.head(self.body(torch.stack(outs))), hx


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--steps", type=int, default=1_000_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--variant", choices=["A", "B"], default="A")
    ap.add_argument("--gru", type=int, default=0, help="GRU hidden size (0: MLP 2x64)")
    ap.add_argument("--n-envs", type=int, default=16)
    ap.add_argument("--n-steps", type=int, default=128, help="rollout length per env (batch = n_envs x n_steps)")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--minibatches", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--ent", type=float, default=0.0)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--window", type=int, default=100_000)
    ap.add_argument("--csc-mean", type=int, default=1000)
    ap.add_argument("--csc-min", type=int, default=300)
    ap.add_argument("--csc-cue-steps", type=int, default=20)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    print(f"CONTROL csc_ppo variant {a.variant} seed {a.seed} steps {a.steps} {'gru ' + str(a.gru) if a.gru else 'mlp 2x64'}",
          flush=True)
    E, T = a.n_envs, a.n_steps
    env = CSCEnv(E, a.seed, a.variant, a.csc_mean, a.csc_min, a.csc_cue_steps)
    D, A = env.obs_dim, env.act_dim
    actor, critic = Net(D, A, a.gru, head_std=0.01), Net(D, 1, a.gru, head_std=1.0)
    log_std = nn.Parameter(torch.zeros(A))
    params = list(actor.parameters()) + list(critic.parameters()) + [log_std]
    opt = torch.optim.Adam(params, lr=a.lr, eps=1e-5)
    ostat, rstat = RunningStat(D), RunningStat(())
    ret_run = np.zeros(E)
    H = max(a.gru, 1)
    ha, hc = torch.zeros(E, H), torch.zeros(E, H)
    raw = env.reset()
    start = np.ones(E)                                                     # a new episode starts at this step
    win = collections.deque()
    steps, upd, t0 = 0, 0, time.time()
    n_upd = a.steps // (E * T)
    for upd in range(1, n_upd + 1):
        frac = 1.0 - (upd - 1) / n_upd
        for g in opt.param_groups:
            g["lr"] = a.lr * frac
        ha0, hc0 = ha.clone(), hc.clone()
        obs_b = torch.zeros(T, E, D); act_b = torch.zeros(T, E, A); logp_b = torch.zeros(T, E)
        rew_b = torch.zeros(T, E); val_b = torch.zeros(T, E); st_b = torch.zeros(T, E); done_b = torch.zeros(T, E)
        ts, tn = np.zeros(N_TASKS), np.zeros(N_TASKS)
        for t in range(T):
            ostat.update(raw)
            o = torch.as_tensor(np.clip((raw - ostat.mean) / np.sqrt(ostat.var + 1e-8), -10, 10), dtype=torch.float32)
            st = torch.as_tensor(start, dtype=torch.float32)
            with torch.no_grad():
                mu, ha = actor(o[None], ha, st[None])
                v, hc = critic(o[None], hc, st[None])
                dist = torch.distributions.Normal(mu[0], log_std.exp())
                u = dist.sample()
            raw, r, done, task = env.step(u.numpy())
            np.add.at(ts, task, r)
            np.add.at(tn, task, 1)
            ret_run = ret_run * a.gamma + r
            rstat.update(ret_run)
            ret_run[done] = 0.0
            obs_b[t], act_b[t], logp_b[t] = o, u, dist.log_prob(u).sum(-1)
            rew_b[t] = torch.as_tensor(r / np.sqrt(rstat.var + 1e-8), dtype=torch.float32)
            val_b[t], st_b[t], done_b[t] = v[0, :, 0], st, torch.as_tensor(done, dtype=torch.float32)
            start = done.astype(np.float64)
        steps += E * T
        win.append((E * T, ts, tn))
        while sum(w[0] for w in win) - win[0][0] >= a.window:
            win.popleft()
        with torch.no_grad():
            o = torch.as_tensor(np.clip((raw - ostat.mean) / np.sqrt(ostat.var + 1e-8), -10, 10), dtype=torch.float32)
            v_last = critic(o[None], hc, torch.as_tensor(start, dtype=torch.float32)[None])[0][0, :, 0]
        adv = torch.zeros(T, E)
        last = torch.zeros(E)
        for t in reversed(range(T)):
            nv = v_last if t == T - 1 else val_b[t + 1]
            nonterm = 1.0 - done_b[t]
            delta = rew_b[t] + a.gamma * nv * nonterm - val_b[t]
            last = delta + a.gamma * a.lam * nonterm * last
            adv[t] = last
        ret_b = adv + val_b
        for _ in range(a.epochs):
            if a.gru:                                                      # minibatches of whole env sequences
                groups = torch.randperm(E).chunk(a.minibatches)
            else:
                groups = torch.randperm(T * E).chunk(a.minibatches)
            for g in groups:
                if a.gru:
                    mu, _ = actor(obs_b[:, g], ha0[g], st_b[:, g])
                    v, _ = critic(obs_b[:, g], hc0[g], st_b[:, g])
                    sl = (slice(None), g)
                    mu, v = mu, v[..., 0]
                    ab, lb, ad, rb = act_b[sl], logp_b[sl], adv[sl], ret_b[sl]
                else:
                    fo = obs_b.reshape(T * E, D)[g]
                    mu, _ = actor(fo)
                    v = critic(fo)[0][..., 0]
                    ab, lb = act_b.reshape(T * E, A)[g], logp_b.reshape(-1)[g]
                    ad, rb = adv.reshape(-1)[g], ret_b.reshape(-1)[g]
                ad = (ad - ad.mean()) / (ad.std() + 1e-8)
                dist = torch.distributions.Normal(mu, log_std.exp())
                ratio = (dist.log_prob(ab).sum(-1) - lb).exp()
                pl = -torch.min(ratio * ad, ratio.clamp(1 - a.clip, 1 + a.clip) * ad).mean()
                vl = 0.5 * (v - rb).pow(2).mean()
                loss = pl + 0.5 * vl - a.ent * dist.entropy().sum(-1).mean()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(params, 0.5)
                opt.step()
        if upd % 5 == 0 or upd == n_upd:
            S_, N_ = sum(w[1] for w in win), sum(w[2] for w in win)
            per = "  ".join(f"ret_{t} {1000 * S_[i] / N_[i] if N_[i] else float('nan'):+8.1f}" for i, t in enumerate(TASKS))
            print(f"upd {upd:4d}  steps {steps:8d}  {per}  std {log_std.exp().mean().item():.2f}  t {time.time() - t0:.0f}s",
                  flush=True)


if __name__ == "__main__":
    main()
