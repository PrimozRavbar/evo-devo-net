"""BASELINE / CONTROL ONLY: PPO (backprop) on MuJoCo Humanoid-v5 (gymnasium; 348 obs, 17 actions in [-0.4, 0.4]),
task pre-check A. CleanRL ppo_continuous style: 4 envs x 512 steps (batch 2048), 10 epochs, 32 minibatches, Adam 3e-4
annealed, clip 0.2, ent 0, vf 0.5, gamma 0.99, lambda 0.95, grad clip 0.5, running obs normalisation (clip 10) and
return-based reward scaling (clip 10). Policy: tanh MLP (--hidden H --layers L) -> action mean, state-independent
log std; Gaussian action clipped to the bounds. Critic: 256x256 tanh for every policy size (only the policy varies).
Training env seeds: SeedSequence([seed, 31337, b, j]). End: deterministic (mean action, obs stats frozen) eval on
held-out seeds 9_000_000 + k, k < 16; --random: uniform random actions on the same held-out seeds (no training)."""
from __future__ import annotations

import argparse
import time

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn

ENV = "Humanoid-v5"
HELDOUT = [9_000_000 + k for k in range(16)]


class RMS:
    def __init__(self, shape):
        self.mean, self.var, self.n = np.zeros(shape), np.ones(shape), 1e-4

    def update(self, x):
        bm, bv, bn = x.mean(0), x.var(0), x.shape[0]
        d, tot = bm - self.mean, self.n + bn
        self.mean = self.mean + d * bn / tot
        self.var = (self.var * self.n + bv * bn + d ** 2 * self.n * bn / tot) / tot
        self.n = tot


def mlp(i, o, h, L, std_last=0.01):
    mods, d = [], i
    for _ in range(L):
        lin = nn.Linear(d, h); nn.init.orthogonal_(lin.weight, np.sqrt(2)); nn.init.zeros_(lin.bias)
        mods += [lin, nn.Tanh()]; d = h
    last = nn.Linear(d, o); nn.init.orthogonal_(last.weight, std_last); nn.init.zeros_(last.bias)
    return nn.Sequential(*mods, last)


def heldout_eval(policy_fn, tag):
    env = gym.make(ENV)
    lo, hi = env.action_space.low, env.action_space.high
    R, Ls = [], []
    for s in HELDOUT:
        o, _ = env.reset(seed=s); ret, t, done = 0.0, 0, False
        while not done:
            o, r, te, tr, _ = env.step(np.clip(policy_fn(o), lo, hi)); ret += r; t += 1; done = te or tr
        R.append(ret); Ls.append(t)
    R = np.array(R)
    print("EVAL rets", " ".join(f"{r:.0f}" for r in R), "lens", " ".join(str(x) for x in Ls), flush=True)
    print(f"EVAL {tag} heldout16 mean {R.mean():.2f} sd {R.std(ddof=1):.2f} min {R.min():.1f} max {R.max():.1f}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--total-steps", type=int, default=5_000_000)
    p.add_argument("--envs", type=int, default=4)
    p.add_argument("--steps", type=int, default=512)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--minibatches", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--random", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(1)
    print("ARGS", vars(a), flush=True)
    if a.random:
        rng = np.random.default_rng([a.seed, 4040])
        heldout_eval(lambda o: rng.uniform(-0.4, 0.4, 17), "random")
        return
    torch.manual_seed(a.seed)
    B, T = a.envs, a.steps
    envs = [gym.make(ENV) for _ in range(B)]
    lo, hi = envs[0].action_space.low, envs[0].action_space.high
    nO, nA = envs[0].observation_space.shape[0], envs[0].action_space.shape[0]
    ep_j = np.zeros(B, int)
    seed_of = lambda b, j: int(np.random.SeedSequence([a.seed, 31337, b, j]).generate_state(1)[0])  # noqa: E731
    raw = np.stack([envs[b].reset(seed=seed_of(b, 0))[0] for b in range(B)])
    orms, rrms = RMS(nO), RMS(())
    retacc = np.zeros(B)
    actor = mlp(nO, nA, a.hidden, a.layers)
    log_std = nn.Parameter(torch.zeros(nA))
    critic = mlp(nO, 1, 256, 2, 1.0)
    params = list(actor.parameters()) + [log_std] + list(critic.parameters())
    opt = torch.optim.Adam(params, lr=a.lr, eps=1e-5)
    print(f"PARAMS actor {sum(q.numel() for q in actor.parameters()) + nA} critic {sum(q.numel() for q in critic.parameters())}", flush=True)
    norm = lambda x: np.clip((x - orms.mean) / np.sqrt(orms.var + 1e-8), -10, 10).astype(np.float32)  # noqa: E731
    n_it = a.total_steps // (B * T)
    t0, done_rets, ep_ret = time.time(), [], np.zeros(B)
    for it in range(n_it):
        for g in opt.param_groups:
            g["lr"] = a.lr * (1 - it / n_it)
        O = np.zeros((T, B, nO), np.float32); U = np.zeros((T, B, nA), np.float32)
        LP = np.zeros((T, B), np.float32); Rw = np.zeros((T, B), np.float32); D = np.zeros((T, B), np.float32)
        V = np.zeros((T + 1, B), np.float32); TV = np.zeros((T, B), np.float32)   # TV: bootstrap value on truncation
        for t in range(T):
            orms.update(raw)
            o = norm(raw); O[t] = o
            with torch.no_grad():
                ot = torch.from_numpy(o)
                mu = actor(ot); dist = torch.distributions.Normal(mu, log_std.exp())
                u = dist.sample(); LP[t] = dist.log_prob(u).sum(-1).numpy(); V[t] = critic(ot).squeeze(-1).numpy()
            U[t] = u.numpy()
            nraw = np.zeros_like(raw); r = np.zeros(B)
            for b in range(B):
                ob, rb, te, tr, _ = envs[b].step(np.clip(U[t, b], lo, hi))
                r[b] = rb; ep_ret[b] += rb
                if te or tr:
                    if tr and not te:
                        with torch.no_grad():
                            TV[t, b] = critic(torch.from_numpy(norm(ob[None]))).item()
                    D[t, b] = 1.0; done_rets.append(ep_ret[b]); ep_ret[b] = 0.0
                    ep_j[b] += 1; ob, _ = envs[b].reset(seed=seed_of(b, ep_j[b]))
                nraw[b] = ob
            retacc = retacc * 0.99 + r; rrms.update(retacc); retacc[D[t] > 0] = 0.0
            Rw[t] = np.clip(r / np.sqrt(rrms.var + 1e-8), -10, 10)
            raw = nraw
        with torch.no_grad():
            V[T] = critic(torch.from_numpy(norm(raw))).squeeze(-1).numpy()
        adv = np.zeros((T, B), np.float32); last = np.zeros(B, np.float32)
        for t in reversed(range(T)):
            nv = np.where(D[t] > 0, TV[t], V[t + 1])
            delta = Rw[t] + 0.99 * nv - V[t]
            last = delta + 0.99 * 0.95 * (1 - D[t]) * last
            adv[t] = last
        ret = adv + V[:T]
        bO, bU, bLP, bA, bR = (torch.from_numpy(z.reshape(T * B, *z.shape[2:])) for z in (O, U, LP, adv, ret))
        N, mb = T * B, T * B // a.minibatches
        for _ in range(a.epochs):
            perm = torch.randperm(N)
            for i in range(0, N, mb):
                idx = perm[i:i + mb]
                dist = torch.distributions.Normal(actor(bO[idx]), log_std.exp())
                lp = dist.log_prob(bU[idx]).sum(-1)
                A = bA[idx]; A = (A - A.mean()) / (A.std() + 1e-8)
                ratio = (lp - bLP[idx]).exp()
                pl = -torch.min(ratio * A, ratio.clamp(0.8, 1.2) * A).mean()
                vl = (critic(bO[idx]).squeeze(-1) - bR[idx]).pow(2).mean()
                opt.zero_grad(); (pl + 0.5 * vl).backward()
                nn.utils.clip_grad_norm_(params, 0.5); opt.step()
        if it % 20 == 0 or it == n_it - 1:
            last_r = np.mean(done_rets[-20:]) if done_rets else float("nan")
            print(f"it {it} steps {(it + 1) * B * T} ep_ret(last20) {last_r:.1f} n_eps {len(done_rets)} std {log_std.exp().mean().item():.3f} "
                  f"t {time.time() - t0:.0f}s", flush=True)
    actor.eval()
    with torch.no_grad():
        heldout_eval(lambda o: actor(torch.from_numpy(norm(o[None])))[0].numpy(), "deterministic")
    print(f"DONE steps {n_it * B * T} wall {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
