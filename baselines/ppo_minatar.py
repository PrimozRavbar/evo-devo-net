"""BASELINE / CONTROL ONLY, not part of the system: standard PPO (backprop, discrete categorical) on MinAtar.

Capacity pre-check for the Pixel Genome game: does a big net beat a tiny one on this game?
--game space_invaders | asterix (MinAtar 1.0.15) | tetris (baselines/tasks/tetris.py: 21x10x2 obs, own sticky 0, default
cap 5000), sticky actions --sticky 0.1 (default), all 6 actions,
obs = the 10x10xC binary screen (float 0/1).
--policy cnn: the MinAtar-paper network: Conv2d(C, 16, 3x3, stride 1, no padding), ReLU, flatten (16*8*8), FC 128, ReLU, head.
--policy mlp --hidden H --layers L: flatten (100*C) -> L tanh layers of H -> head (h8: H=8 L=1; mlp256: H=256 L=1).
Critic: a separate network of the same type and size as the actor (no shared torso), scalar value head.
PPO hyperparams (CleanRL-Atari style): --envs 16, --steps 128 per env per iteration (2048 env steps/iter),
4 epochs, 8 minibatches, Adam lr 2.5e-4 (eps 1e-5) linearly annealed to 0, clip 0.1, entropy 0.01, value coef 0.5,
gamma 0.99, GAE lambda 0.95, grad-norm clip 0.5, advantage normalization per minibatch.
Env b is seeded with seed * 1000 + b; torch with seed. Logged return = undiscounted game return of episodes that
completed in that iteration (MinAtar reward, no clipping). --random EPISODES: uniform-random policy instead of PPO.
Episode protocol = the genome game's: sticky 0.1 and a --cap 1000-step episode cap (truncation; PPO bootstraps the
truncated step with gamma * V(last obs)). capped = episodes that hit the cap.
End of run: frozen greedy (argmax) eval on 16 held-out episode seeds (env RNG incl. sticky keyed on 10^6 + 1000*seed + k).
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import torch
import torch.nn as nn
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from baselines.tasks.tetris import default_cap, make_env as Environment  # noqa: E402  (MinAtar or --game tetris)


def make_net(kind, C, out, hidden, layers, Hs=10, Ws=10):
    if kind == "cnn":
        return nn.Sequential(nn.Conv2d(C, 16, 3, 1), nn.ReLU(), nn.Flatten(),
                             nn.Linear(16 * (Hs - 2) * (Ws - 2), 128), nn.ReLU(), nn.Linear(128, out))
    mods, d = [nn.Flatten()], Hs * Ws * C
    for _ in range(layers):
        mods += [nn.Linear(d, hidden), nn.Tanh()]
        d = hidden
    mods.append(nn.Linear(d, out))
    return nn.Sequential(*mods)


def obs_of(env):
    return np.transpose(env.state(), (2, 0, 1)).astype(np.float32)   # (C,H,W)


def run_episode(env, pick, cap):
    env.reset()
    R, done, n = 0.0, False, 0
    while not done and n < cap:
        r, done = env.act(pick(obs_of(env)))
        R += r
        n += 1
    return R, n


def summary(tag, rets, lens, cap):
    rets = np.array(rets)
    print(f"{tag} mean {rets.mean():.3f} sd {rets.std(ddof=1):.3f} min {rets.min():.1f} max {rets.max():.1f} "
          f"capped {int(np.sum(np.array(lens) >= cap))}/{len(rets)} mean_len {np.mean(lens):.1f}", flush=True)


def random_eval(game, episodes, seed, sticky, cap):
    env = Environment(game, sticky_action_prob=sticky)
    env.seed(seed)
    rng = np.random.default_rng(seed)
    out = [run_episode(env, lambda o: int(rng.integers(6)), cap) for _ in range(episodes)]
    summary(f"RANDOM game {game} episodes {episodes}", [x[0] for x in out], [x[1] for x in out], cap)


def greedy_eval(game, actor, seed, sticky, cap, n=16):
    rets, lens = [], []
    pick = lambda o: int(actor(torch.from_numpy(o)[None]).argmax(-1))
    with torch.no_grad():
        for k in range(n):
            env = Environment(game, sticky_action_prob=sticky)
            env.seed(10**6 + 1000 * seed + k)
            R, L = run_episode(env, pick, cap)
            rets.append(R)
            lens.append(L)
    print("EVAL rets", " ".join(f"{r:.0f}" for r in rets), flush=True)
    summary(f"EVAL greedy heldout{n}", rets, lens, cap)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--game", default="space_invaders")
    p.add_argument("--policy", default="cnn", choices=["cnn", "mlp"])
    p.add_argument("--hidden", type=int, default=8)
    p.add_argument("--layers", type=int, default=1)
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
    p.add_argument("--sticky", type=float, default=0.1)
    p.add_argument("--cap", type=int, default=0, help="0: 1000 (MinAtar), 5000 (tetris)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--max-iters", type=int, default=0, help="stop after this many iterations (timing)")
    p.add_argument("--random", type=int, default=0, help="random-policy episodes instead of PPO")
    a = p.parse_args()
    a.cap = default_cap(a.game, a.cap)
    torch.set_num_threads(a.threads)
    print("ARGS", vars(a), flush=True)
    if a.random:
        random_eval(a.game, a.random, a.seed, a.sticky, a.cap)
        return
    torch.manual_seed(a.seed)
    envs = [Environment(a.game, sticky_action_prob=a.sticky) for _ in range(a.envs)]
    for b, e in enumerate(envs):
        e.seed(a.seed * 1000 + b)
        e.reset()
    Hs, Ws, C = envs[0].state_shape()
    actor = make_net(a.policy, C, 6, a.hidden, a.layers, Hs, Ws)
    critic = make_net(a.policy, C, 1, a.hidden, a.layers, Hs, Ws)
    params = list(actor.parameters()) + list(critic.parameters())
    print(f"PARAMS actor {sum(q.numel() for q in actor.parameters())} critic {sum(q.numel() for q in critic.parameters())}", flush=True)
    opt = torch.optim.Adam(params, lr=a.lr, eps=1e-5)
    B, T = a.envs, a.steps
    n_iter = a.total_steps // (B * T)
    obs = np.stack([obs_of(e) for e in envs])
    ep_ret = np.zeros(B)
    ep_len = np.zeros(B, np.int64)
    steps, t0 = 0, time.time()
    for it in range(n_iter):
        if a.max_iters and it >= a.max_iters:
            break
        for g in opt.param_groups:
            g["lr"] = a.lr * (1 - it / n_iter)
        O = np.zeros((T, B, C, Hs, Ws), np.float32)
        A = np.zeros((T, B), np.int64)
        LP = np.zeros((T, B), np.float32)
        V = np.zeros((T + 1, B), np.float32)
        R = np.zeros((T, B), np.float32)
        D = np.zeros((T, B), np.float32)
        done_rets, n_capped = [], 0
        with torch.no_grad():
            for t in range(T):
                o = torch.from_numpy(obs)
                dist = torch.distributions.Categorical(logits=actor(o))
                act = dist.sample()
                O[t], A[t], LP[t] = obs, act.numpy(), dist.log_prob(act).numpy()
                V[t] = critic(o).squeeze(-1).numpy()
                for b, e in enumerate(envs):
                    r, term = e.act(int(A[t, b]))
                    R[t, b] = r
                    ep_ret[b] += r
                    ep_len[b] += 1
                    trunc = (not term) and ep_len[b] >= a.cap
                    if trunc:
                        R[t, b] += a.gamma * float(critic(torch.from_numpy(obs_of(e))[None]))
                        n_capped += 1
                    if term or trunc:
                        D[t, b] = 1.0
                        done_rets.append(ep_ret[b])
                        ep_ret[b] = 0.0
                        ep_len[b] = 0
                        e.reset()
                    obs[b] = obs_of(e)
            V[T] = critic(torch.from_numpy(obs)).squeeze(-1).numpy()
        steps += B * T
        adv = np.zeros((T, B), np.float32)
        last = np.zeros(B, np.float32)
        for t in reversed(range(T)):
            nonterm = 1.0 - D[t]
            delta = R[t] + a.gamma * V[t + 1] * nonterm - V[t]
            last = delta + a.gamma * a.lam * nonterm * last
            adv[t] = last
        ret = adv + V[:T]
        fO = torch.from_numpy(O.reshape(T * B, C, Hs, Ws))
        fA = torch.from_numpy(A.reshape(-1))
        fLP = torch.from_numpy(LP.reshape(-1))
        fADV = torch.from_numpy(adv.reshape(-1))
        fRET = torch.from_numpy(ret.reshape(-1))
        mb = T * B // a.minibatches
        for _ in range(a.epochs):
            perm = torch.randperm(T * B)
            for k in range(a.minibatches):
                idx = perm[k * mb:(k + 1) * mb]
                dist = torch.distributions.Categorical(logits=actor(fO[idx]))
                lp = dist.log_prob(fA[idx])
                ratio = torch.exp(lp - fLP[idx])
                ad = fADV[idx]
                ad = (ad - ad.mean()) / (ad.std() + 1e-8)
                pl = -torch.min(ratio * ad, torch.clamp(ratio, 1 - a.clip, 1 + a.clip) * ad).mean()
                vl = ((critic(fO[idx]).squeeze(-1) - fRET[idx]) ** 2).mean()
                loss = pl + a.vf * vl - a.ent * dist.entropy().mean()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(params, 0.5)
                opt.step()
        if done_rets:
            print(f"it {it} steps {steps} episodes {len(done_rets)} capped {n_capped} return {np.mean(done_rets):.3f} "
                  f"wall {time.time() - t0:.1f}", flush=True)
    greedy_eval(a.game, actor, a.seed, a.sticky, a.cap)
    print(f"DONE steps {steps} wall {time.time() - t0:.1f}", flush=True)


if __name__ == "__main__":
    main()
