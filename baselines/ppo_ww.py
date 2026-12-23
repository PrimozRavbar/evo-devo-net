"""BASELINE / CONTROL ONLY: PPO (backprop) on the retina WaterWorld task (baselines/tasks/waterworld.py), pre-check A.
Same structure and hyperparams as baselines/ppo_minatar.py (16 envs x 128 steps, 4 epochs, 8 minibatches, Adam 2.5e-4
annealed, clip 0.1, ent 0.01, vf 0.5, gamma 0.99, lambda 0.95, grad clip 0.5, separate critic of the same type).
obs = 2x16x16 retina (or (1+K)x16x16 with --variant). --policy cnn: Conv2d(2, 16, 3) ReLU, flatten (16*14*14), FC 128 ReLU, head (MinAtar-paper style).
--policy mlp --hidden H: flatten 512 -> H tanh -> head (h8, mlp256).
Episodes are 1000 steps with no termination: truncation bootstraps gamma * V(last obs). Training episode seeds:
SeedSequence([seed, 31337, env b, episode j]). End: greedy (argmax) eval on held-out seeds 9_000_000 + k, k < 16."""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from baselines.tasks.waterworld import HELDOUT, N_ACT, WaterWorld  # noqa: E402
from baselines.tasks.waterworld_typed import TypedWaterWorld  # noqa: E402

VARIANT = None


def make_env(B):
    return WaterWorld(B) if VARIANT is None else TypedWaterWorld(B, VARIANT)


def make_net(kind, out, hidden, C=2):
    if kind == "cnn":
        return nn.Sequential(nn.Conv2d(C, 16, 3, 1), nn.ReLU(), nn.Flatten(),
                             nn.Linear(16 * 14 * 14, 128), nn.ReLU(), nn.Linear(128, out))
    return nn.Sequential(nn.Flatten(), nn.Linear(C * 256, hidden), nn.Tanh(), nn.Linear(hidden, out))


def greedy_eval(actor):
    env = make_env(len(HELDOUT))
    o = env.reset(HELDOUT); R = np.zeros(len(HELDOUT)); done = False
    with torch.no_grad():
        while not done:
            o, r, done = env.step(actor(torch.from_numpy(o)).argmax(-1).numpy()); R += r
    print("EVAL rets", " ".join(f"{r:.0f}" for r in R), flush=True)
    print(f"EVAL greedy heldout16 mean {R.mean():.3f} sd {R.std(ddof=1):.3f} min {R.min():.0f} max {R.max():.0f}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--policy", default="cnn", choices=["cnn", "mlp"])
    p.add_argument("--hidden", type=int, default=8)
    p.add_argument("--total-steps", type=int, default=5_000_000)
    p.add_argument("--envs", type=int, default=16)
    p.add_argument("--steps", type=int, default=128)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--minibatches", type=int, default=8)
    p.add_argument("--lr", type=float, default=2.5e-4)
    p.add_argument("--clip", type=float, default=0.1)
    p.add_argument("--ent", type=float, default=0.01)
    p.add_argument("--vf", type=float, default=0.5)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--lam", type=float, default=0.95)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--variant", default=None, help="typed WaterWorld variant (baselines/tasks/waterworld_typed.py)")
    p.add_argument("--max-iters", type=int, default=0)
    a = p.parse_args()
    torch.set_num_threads(1)
    global VARIANT
    VARIANT = a.variant
    print("ARGS", vars(a), flush=True)
    torch.manual_seed(a.seed)
    B, T = a.envs, a.steps
    env = make_env(B)
    ep_j = 0
    seeds = lambda j: [int(np.random.SeedSequence([a.seed, 31337, b, j]).generate_state(1)[0]) for b in range(B)]  # noqa: E731
    obs = env.reset(seeds(ep_j))
    C = obs.shape[1]
    actor, critic = make_net(a.policy, N_ACT, a.hidden, C), make_net(a.policy, 1, a.hidden, C)
    params = list(actor.parameters()) + list(critic.parameters())
    print(f"PARAMS actor {sum(q.numel() for q in actor.parameters())} critic {sum(q.numel() for q in critic.parameters())}", flush=True)
    opt = torch.optim.Adam(params, lr=a.lr, eps=1e-5)
    n_iter = a.total_steps // (B * T)
    ep_ret = np.zeros(B)
    steps, t0 = 0, time.time()
    for it in range(n_iter):
        if a.max_iters and it >= a.max_iters:
            break
        for g in opt.param_groups:
            g["lr"] = a.lr * (1 - it / n_iter)
        O = np.zeros((T, B) + obs.shape[1:], np.float32)
        A = np.zeros((T, B), np.int64); LP = np.zeros((T, B), np.float32)
        V = np.zeros((T + 1, B), np.float32); R = np.zeros((T, B), np.float32); D = np.zeros((T, B), np.float32)
        done_rets = []
        with torch.no_grad():
            for t in range(T):
                o = torch.from_numpy(obs)
                dist = torch.distributions.Categorical(logits=actor(o))
                act = dist.sample()
                O[t], A[t], LP[t] = obs, act.numpy(), dist.log_prob(act).numpy()
                V[t] = critic(o).squeeze(-1).numpy()
                obs, r, done = env.step(A[t])
                R[t] = r; ep_ret += r
                if done:                                                   # truncation for all envs at once
                    R[t] += a.gamma * critic(torch.from_numpy(obs)).squeeze(-1).numpy()
                    D[t] = 1.0
                    done_rets += ep_ret.tolist(); ep_ret[:] = 0
                    ep_j += 1
                    obs = env.reset(seeds(ep_j))
            V[T] = critic(torch.from_numpy(obs)).squeeze(-1).numpy()
        steps += B * T
        adv = np.zeros((T, B), np.float32); last = np.zeros(B, np.float32)
        for t in reversed(range(T)):
            nt = 1.0 - D[t]
            last = R[t] + a.gamma * V[t + 1] * nt - V[t] + a.gamma * a.lam * nt * last
            adv[t] = last
        ret = adv + V[:T]
        fO = torch.from_numpy(O.reshape((T * B,) + obs.shape[1:]))
        fA, fLP = torch.from_numpy(A.reshape(-1)), torch.from_numpy(LP.reshape(-1))
        fADV, fRET = torch.from_numpy(adv.reshape(-1)), torch.from_numpy(ret.reshape(-1))
        mb = T * B // a.minibatches
        for _ in range(a.epochs):
            perm = torch.randperm(T * B)
            for k in range(a.minibatches):
                idx = perm[k * mb:(k + 1) * mb]
                dist = torch.distributions.Categorical(logits=actor(fO[idx]))
                ratio = torch.exp(dist.log_prob(fA[idx]) - fLP[idx])
                ad = fADV[idx]; ad = (ad - ad.mean()) / (ad.std() + 1e-8)
                pl = -torch.min(ratio * ad, torch.clamp(ratio, 1 - a.clip, 1 + a.clip) * ad).mean()
                vl = ((critic(fO[idx]).squeeze(-1) - fRET[idx]) ** 2).mean()
                loss = pl + a.vf * vl - a.ent * dist.entropy().mean()
                opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(params, 0.5); opt.step()
        if done_rets:
            print(f"it {it} steps {steps} episodes {len(done_rets)} return {np.mean(done_rets):.3f} wall {time.time() - t0:.1f}", flush=True)
    greedy_eval(actor)
    print(f"DONE steps {steps} wall {time.time() - t0:.1f}", flush=True)


if __name__ == "__main__":
    main()
