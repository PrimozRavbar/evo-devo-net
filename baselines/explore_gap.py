"""CONTROL gap check on exploration benchmarks (baselines/tasks/explore_envs.py). Not the system.
Arms (1 torch thread each, wall-clock budget --minutes):
  gru     : PPO, obs -> Linear 64 tanh -> GRUCell 64 -> actor/critic linear heads, full BPTT over the
            128-step rollout (hidden state stored at rollout start, reset at episode end).
  esn     : CONTROL "random net": fixed random leaky tanh reservoir N (fan-in 16 recurrent, spectral radius
            0.95, leak 0.5, dense input weights N(0, 1/d), bias N(0, 0.1^2)), state reset at episode end;
            only linear actor/critic heads on [x, obs] trained by PPO.
  random  : uniform random actions.
PPO: 16 envs x 128 steps, 4 epochs, 4 minibatches (by env for gru), Adam, clip 0.2, ent 0.01, vf 0.5,
gamma 0.99, lambda 0.95, grad clip 0.5. Continuous (waterworld): Gaussian, state-independent log-std,
reward / 10 for training only (returns logged raw).
Log: steps, minutes, cumulative FLOPs (forward rollout + 3x forward per sample per epoch for trained parts),
mean raw return of the last 50 finished episodes.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from collections import deque

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from baselines.tasks.explore_envs import crafter_score, make  # noqa: E402

torch.set_num_threads(1)


class Head(nn.Module):
    def __init__(self, f, env):
        super().__init__()
        self.disc = env.discrete
        k = env.n_act if env.discrete else env.act_dim
        self.pi = nn.Linear(f, k)
        self.v = nn.Linear(f, 1)
        nn.init.orthogonal_(self.pi.weight, 0.01); nn.init.zeros_(self.pi.bias)
        nn.init.orthogonal_(self.v.weight, 1.0); nn.init.zeros_(self.v.bias)
        if not self.disc:
            self.logstd = nn.Parameter(torch.full((k,), -0.5))

    def dist(self, z):
        m = self.pi(z)
        if self.disc:
            return torch.distributions.Categorical(logits=m)
        return torch.distributions.Normal(m, self.logstd.exp().expand_as(m))

    def lp(self, d, a):
        return d.log_prob(a) if self.disc else d.log_prob(a).sum(-1)

    def ent(self, d):
        return d.entropy() if self.disc else d.entropy().sum(-1)


class GRUNet(nn.Module):
    def __init__(self, env, H=64):
        super().__init__()
        self.H = H
        self.enc = nn.Linear(env.obs_dim, H)
        self.cell = nn.GRUCell(H, H)
        self.head = Head(H, env)
        d, k = env.obs_dim, (env.n_act if env.discrete else env.act_dim)
        self.fwd_flops = 2 * d * H + 2 * 3 * 2 * H * H + 2 * H * (k + 1)

    def seq(self, obs, h0, done_prev):
        """obs (T, B, d); done_prev (T, B): episode ended before step t (reset h)."""
        e = torch.tanh(self.enc(obs))
        h, out = h0, []
        for t in range(obs.shape[0]):
            h = h * (1 - done_prev[t]).unsqueeze(-1)
            h = self.cell(e[t], h)
            out.append(h)
        return torch.stack(out), h


class ESN:
    def __init__(self, env, N, rng, k=16, rho=0.95, leak=0.5):
        d = env.obs_dim
        W = np.zeros((N, N), np.float32)
        for i in range(N):
            W[i, rng.choice(N, k, replace=False)] = rng.standard_normal(k)
        W *= rho / np.max(np.abs(np.linalg.eigvals(W)))
        self.W = torch.from_numpy(W.T.copy())
        self.Win = torch.from_numpy((rng.standard_normal((d, N)) / np.sqrt(d)).astype(np.float32))
        self.b = torch.from_numpy((0.1 * rng.standard_normal(N)).astype(np.float32))
        self.leak, self.N = leak, N
        kk = env.n_act if env.discrete else env.act_dim
        self.res_flops = 2 * N * k + 2 * d * N  # sparse recurrent + dense input
        self.head_flops = 2 * (N + d) * (kk + 1)

    def step(self, x, o):
        return (1 - self.leak) * x + self.leak * torch.tanh(x @ self.W + o @ self.Win + self.b)


def run(args):
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    B, T = args.envs, args.steps
    env = make(args.task, B, args.seed)
    o = torch.from_numpy(env.reset())
    t0 = time.time()
    ep_ret, rets = np.zeros(B), deque(maxlen=50)
    n_ep, steps, flops = 0, 0, 0.0
    log_every = 0

    def cscore():
        return f" crafter_score100 {crafter_score(env.ach[-100:])[0]:.3f} n {len(env.ach[-100:])}" if hasattr(env, "ach") else ""

    def log(final=False):
        m = np.mean(rets) if rets else float("nan")
        tag = "FINAL" if final else "LOG"
        print(f"{tag} task {args.task} arm {args.arm} seed {args.seed} steps {steps} min {(time.time()-t0)/60:.2f} "
              f"flops {flops:.3e} episodes {n_ep} ret50 {m:.4f}{cscore()}", flush=True)
        if final and hasattr(env, "ach"):
            print("ACH last100 rates", " ".join(f"{k}:{v:.2f}" for k, v in crafter_score(env.ach[-100:])[1].items()), flush=True)

    if args.arm == "random":
        while time.time() - t0 < args.minutes * 60 and n_ep < args.max_episodes:
            a = rng.integers(0, env.n_act, B) if env.discrete else rng.uniform(-1, 1, (B, env.act_dim))
            _, r, d = env.step(a)
            ep_ret += r; steps += B
            for i in np.where(d)[0]:
                rets.append(ep_ret[i]); ep_ret[i] = 0; n_ep += 1
        log(True)
        return

    if args.arm == "gru":
        net = GRUNet(env)
        params = list(net.parameters())
        h = torch.zeros(B, net.H)
        fwd = net.fwd_flops
        train_fwd = net.fwd_flops
    else:
        esn = ESN(env, args.N, rng)
        net = Head(args.N + env.obs_dim, env)
        params = list(net.parameters())
        x = torch.zeros(B, args.N)
        fwd = esn.res_flops + esn.head_flops
        train_fwd = esn.head_flops
    opt = torch.optim.Adam(params, lr=args.lr, eps=1e-5)
    head = net.head if args.arm == "gru" else net
    done_prev = torch.zeros(B)
    t0 = time.time()  # budget starts after net construction (ESN eigvals not counted in env time)
    marks = [25_000, 50_000, 100_000, 200_000, 500_000, 1_000_000, 2_000_000]
    while time.time() - t0 < args.minutes * 60:
        OB, Z, A, LP, V, R, DP = [], [], [], [], [], [], []
        if args.arm == "gru":
            h_start = h.clone()
        with torch.no_grad():
            for t in range(T):
                if args.arm == "gru":
                    hs, h = net.seq(o.unsqueeze(0), h, done_prev.unsqueeze(0)); z = hs[0]
                else:
                    x = x * (1 - done_prev).unsqueeze(-1)
                    x = esn.step(x, o); z = torch.cat([x, o], -1)
                dist = head.dist(z)
                a = dist.sample()
                OB.append(o); Z.append(z); A.append(a); LP.append(head.lp(dist, a)); V.append(head.v(z)[:, 0]); DP.append(done_prev)
                on, r, d = env.step(a.numpy())
                ep_ret += r; steps += B
                for i in np.where(d)[0]:
                    rets.append(ep_ret[i]); ep_ret[i] = 0; n_ep += 1
                R.append(torch.tensor(r / args.rscale, dtype=torch.float32))
                done_prev = torch.tensor(d, dtype=torch.float32)
                o = torch.from_numpy(on)
            if args.arm == "gru":
                zl = net.seq(o.unsqueeze(0), h, done_prev.unsqueeze(0))[0][0]
            else:
                zl = torch.cat([esn.step(x * (1 - done_prev).unsqueeze(-1), o), o], -1)
            vlast = head.v(zl)[:, 0] * (1 - done_prev)
        flops += fwd * B * T
        OB, Z, A, LP, V, R, DP = map(torch.stack, (OB, Z, A, LP, V, R, DP))
        # GAE: DP[t+1] = episode ended at step t
        adv = torch.zeros(T, B); last = torch.zeros(B)
        for t in reversed(range(T)):
            nd = 1 - (DP[t + 1] if t + 1 < T else done_prev)
            nv = V[t + 1] if t + 1 < T else vlast
            delta = R[t] + args.gamma * nv * nd - V[t]
            last = delta + args.gamma * args.lam * nd * last
            adv[t] = last
        ret = adv + V
        mb = B // args.minibatches
        for _ in range(args.epochs):
            perm = torch.randperm(B)
            for k in range(args.minibatches):
                idx = perm[k * mb:(k + 1) * mb]
                if args.arm == "gru":
                    zz, _ = net.seq(OB[:, idx], h_start[idx], DP[:, idx])
                else:
                    zz = Z[:, idx]
                dist = head.dist(zz)
                nlp = head.lp(dist, A[:, idx])
                ad = adv[:, idx]; ad = (ad - ad.mean()) / (ad.std() + 1e-8)
                ratio = (nlp - LP[:, idx]).exp()
                pl = -torch.min(ratio * ad, ratio.clamp(1 - args.clip, 1 + args.clip) * ad).mean()
                vl = 0.5 * ((head.v(zz)[..., 0] - ret[:, idx]) ** 2).mean()
                loss = pl + args.vf * vl - args.ent * head.ent(dist).mean()
                opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(params, 0.5); opt.step()
        flops += args.epochs * 3 * train_fwd * B * T
        log_every += 1
        while marks and steps >= marks[0]:
            m = np.mean(rets) if rets else float("nan")
            print(f"MARK task {args.task} arm {args.arm} N {args.N if args.arm == 'esn' else 64} seed {args.seed} "
                  f"budget {marks[0]} steps {steps} min {(time.time()-t0)/60:.2f} flops {flops:.3e} ret50 {m:.4f}{cscore()}", flush=True)
            marks.pop(0)
        if log_every % args.log_every == 0:
            log()
    log(True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", required=True)
    p.add_argument("--arm", required=True, choices=["gru", "esn", "random"])
    p.add_argument("--N", type=int, default=256)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--minutes", type=float, default=15)
    p.add_argument("--envs", type=int, default=16)
    p.add_argument("--steps", type=int, default=128)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--minibatches", type=int, default=4)
    p.add_argument("--lr", type=float, default=7e-4)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--ent", type=float, default=0.01)
    p.add_argument("--vf", type=float, default=0.5)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--lam", type=float, default=0.95)
    p.add_argument("--rscale", type=float, default=1.0)
    p.add_argument("--max-episodes", type=int, default=500)
    p.add_argument("--log-every", type=int, default=5)
    a = p.parse_args()
    print("ARGS", vars(a), flush=True)
    run(a)


if __name__ == "__main__":
    main()
