"""BASELINE ONLY, not part of the system: standard PPO (backprop) on HalfCheetah.

--policy hypernet: the hypernet's own network trained end to end: the same neurons (sensors clamped to
tanh(obs/scale), x = tanh(sum w x_in + b), one hop per control step, motors are torques), the same
candidate wiring (each neuron may send to its k_near + k_far candidates; sensors are never targets;
optionally no direct sensor -> motor). Every candidate axon is trainable. Trained with BPTT over chunks.
--policy mlp: a plain 64x64 tanh MLP policy (the usual PPO reference); --hidden H --layers L change it
(e.g. --hidden 8 --layers 1: one hidden layer of 8 tanh units). The critic is always 64x64.
--task cmd: commanded velocity, the SAME schedule and reward code as the genome game
(evo_devo_net.genome.body.cmd_targets / cmd_reward, the scoring-phase stream [ep_seed, 9, 1]; 4 segments of 250 steps
in a 1000-step episode). Bodies stay scale.cheetah's (same MuJoCo model); CmdCheetah wraps _obs/_act only. The policy
and critic see tanh(v*/3) as an 18th observation. Episode seed of env b in iteration it: seed * 10^7 + it * n_envs + b.
--task cripple: the SAME damage schedule and gear code as the genome game (genome.body.cripple_schedule / Body.set_cripple,
scoring-phase stream [ep_seed, 10, 1]; 4 segments of 250 steps: one actuator's gear x g ~ U{0, 0.3, 1}) on top of the
SAME per-episode body randomization (Body.set_params(ep_seed, dr), default --dr 0.3 for this task; one genome Body,
with its own MjModel copy, per env). Standard reward; nothing about the damage or body is observed (17 obs). Reset
from [ep_seed, 1] as the genome scoring phase. Episode seeds as in cmd.
Both use the same bodies, reward, observation transform and an MLP critic on the observation.

It tells us what this architecture can reach with backprop, a yardstick for the agents.
"""
from __future__ import annotations

import argparse
import time

import torch
import torch.nn as nn

import mujoco
import numpy as np

from evo_devo_net.genome.body import CMD_OBS, CRIP_SEG, Body, cmd_reward, cmd_targets, cripple_schedule
from evo_devo_net.scale.cheetah import FRAME_SKIP, CheetahEnv
from evo_devo_net.scale.config import ScaleEnvConfig


class HyperPolicy(nn.Module):
    def __init__(self, env: CheetahEnv, init_std: float):
        super().__init__()
        N, S, M = env.N, env.S, env.M
        nbr = env.nbr[0]                                                   # (N,K) the first net's candidates
        mask = torch.zeros(N, N)
        mask.scatter_(1, nbr, 1.0)                                         # mask[j, i]: j may send to i
        mask[:, :S] = 0                                                    # sensors are clamped
        self.register_buffer("mask", mask)
        self.A = nn.Parameter(init_std * torch.randn(N, N) * mask)
        self.b = nn.Parameter(torch.zeros(N))
        self.N, self.S, self.M = N, S, M
        self.log_std = nn.Parameter(torch.full((M,), -0.5))

    def init_state(self, B):
        return torch.zeros(B, self.N)

    def step(self, x, s):
        """x: the previous net state (B,N); s: sensors (B,S). Returns motor means and the new state."""
        xh = torch.cat([s, x[:, self.S:]], -1)
        pre = xh @ (self.A * self.mask) + self.b
        x = torch.cat([s, torch.tanh(pre[:, self.S:])], -1)
        return x[:, self.S:self.S + self.M], x


class CmdCheetah(CheetahEnv):
    """--task cmd: per-episode command schedules; reward cmd_reward(v_x, v*, u), v_x = (x1 - x0) / dt.
    Before the first new_cmd (inside env.reset, the scale env's own setup) it behaves as CheetahEnv."""
    vstar = None

    def new_cmd(self, ep_seeds, T):
        self.vstar = np.stack([cmd_targets(int(e), 1, T) for e in ep_seeds])   # (B, T)
        self.t_cmd = 0

    def _obs(self):
        o = super()._obs()
        if self.vstar is None:
            return o
        c = torch.as_tensor(np.tanh(self.vstar[:, min(self.t_cmd, self.vstar.shape[1] - 1)] / CMD_OBS), dtype=torch.float32, device=self.device)
        return torch.cat([o, c[:, None]], -1)

    def _act(self, u):
        if self.vstar is None:
            return super()._act(u)
        u = u.detach().cpu().numpy().astype(np.float64)
        r = np.empty(self.B)
        self.vx = np.empty(self.B)
        for b, d in enumerate(self.data):
            x0 = d.qpos[0]
            d.ctrl[:] = u[b]
            mujoco.mj_step(self.mj, d, FRAME_SKIP)
            self.vx[b] = (d.qpos[0] - x0) / self.dt
            r[b] = cmd_reward(self.vx[b], self.vstar[b, self.t_cmd], u[b])
        self.t_cmd += 1
        return torch.as_tensor(r, dtype=torch.float32, device=self.device)


class CrippleCheetah(CheetahEnv):
    """--task cripple: one genome Body (own MjModel copy) per env; per-episode dr + per-segment crippled gear.
    Before the first new_task (inside env.reset, the scale env's own setup) it behaves as CheetahEnv."""
    bodies = None

    def new_task(self, ep_seeds, T, dr):
        if self.bodies is None:
            self.bodies = [Body() for _ in range(self.B)]
        self.crip = []
        for b, e in enumerate(ep_seeds):
            body = self.bodies[b]
            body.set_params(int(e), dr, copy_=True)
            body.reset(np.random.default_rng([int(e), 1]))
            self.data[b] = body.d
            self.crip.append(cripple_schedule(int(e), 1, T))
        self.t_cmd = 0

    def _act(self, u):
        if self.bodies is None:
            return super()._act(u)
        u = u.detach().cpu().numpy().astype(np.float64)
        r = np.empty(self.B)
        for b, body in enumerate(self.bodies):
            if self.t_cmd % CRIP_SEG == 0:
                j, g = self.crip[b]
                body.set_cripple(int(j[self.t_cmd // CRIP_SEG]), float(g[self.t_cmd // CRIP_SEG]))
            r[b] = body.step(u[b])
        self.t_cmd += 1
        return torch.as_tensor(r, dtype=torch.float32, device=self.device)


class MLPPolicy(nn.Module):
    def __init__(self, S, M, h=64, layers=2):
        super().__init__()
        mods, d = [], S
        for _ in range(layers):
            mods += [nn.Linear(d, h), nn.Tanh()]
            d = h
        self.net = nn.Sequential(*mods, nn.Linear(d, M))
        self.log_std = nn.Parameter(torch.full((M,), -0.5))

    def init_state(self, B):
        return torch.zeros(B, 1)

    def step(self, x, s):
        return self.net(s), x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", choices=["hypernet", "mlp"], default="hypernet")
    ap.add_argument("--task", choices=["plain", "cmd", "cripple"], default="plain")
    ap.add_argument("--dr", type=float, default=None, help="cripple: body randomization (default 0.3)")
    ap.add_argument("--hidden", type=int, default=64, help="mlp: units per hidden layer")
    ap.add_argument("--layers", type=int, default=2, help="mlp: hidden layers")
    ap.add_argument("--n-agents", type=int, default=512)
    ap.add_argument("--no-direct", action="store_true")
    ap.add_argument("--n-envs", type=int, default=16)
    ap.add_argument("--steps", type=int, default=1000, help="control steps per episode (= rollout length)")
    ap.add_argument("--iterations", type=int, default=100)
    ap.add_argument("--chunk", type=int, default=20, help="BPTT length")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--minibatch", type=int, default=64, help="chunks per minibatch")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--init-std", type=float, default=0.2)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    dev = torch.device("cpu")
    cfg = ScaleEnvConfig(n_agents=a.n_agents, n_sensors=17, world="cheetah", learn_steps=0, grad_features=False,
                         no_direct=a.no_direct)
    assert a.task == "plain" or a.policy == "mlp", "--task cmd/cripple: mlp only"
    dr = (0.3 if a.dr is None else a.dr) if a.task == "cripple" else 0.0
    env = {"cmd": CmdCheetah, "cripple": CrippleCheetah}.get(a.task, CheetahEnv)(cfg, a.n_envs, dev, seed=a.seed)
    env.reset(layout_seed=a.seed)                                          # the wiring candidates of a hypernet
    S, M, B, T, L = env.S, env.M, a.n_envs, a.steps, a.chunk
    S = S + (1 if a.task == "cmd" else 0)
    assert T % L == 0, "steps must be a multiple of chunk"
    pi = HyperPolicy(env, a.init_std) if a.policy == "hypernet" else MLPPolicy(S, M, a.hidden, a.layers)
    vf = nn.Sequential(nn.Linear(S, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 1))
    opt = torch.optim.Adam(list(pi.parameters()) + list(vf.parameters()), lr=a.lr)
    n_par = sum(int(p.numel()) for p in pi.parameters()) if a.policy == "mlp" else int(pi.mask.sum()) + pi.N + M
    print(f"policy {a.policy}" + (f" hidden {a.hidden} layers {a.layers}" if a.policy == "mlp" else "")
          + f" task {a.task}" + (f" dr {dr}" if a.task == "cripple" else "") + f": {n_par} trainable parameters", flush=True)
    gamma, lam, clip = 0.99, 0.95, 0.2
    t0 = time.time()
    for it in range(1, a.iterations + 1):
        env._new_bodies()
        if a.task == "cmd":
            env.new_cmd([a.seed * 10 ** 7 + it * B + b for b in range(B)], T)
        if a.task == "cripple":
            env.new_task([a.seed * 10 ** 7 + it * B + b for b in range(B)], T, dr)
        x = pi.init_state(B)
        ss, xs, acts, logps, rs, vs = [], [], [], [], [], []
        with torch.no_grad():
            for t in range(T):
                s = env._obs()
                xs.append(x)
                mean, x = pi.step(x, s)
                dist = torch.distributions.Normal(mean, pi.log_std.exp())
                u = dist.sample()
                r = env._act(u.clamp(-1, 1))
                ss.append(s), acts.append(u), logps.append(dist.log_prob(u).sum(-1)), rs.append(r)
                vs.append(vf(s).squeeze(-1))
            v_last = vf(env._obs()).squeeze(-1)                            # bootstrap: the episode is time-limited
        S_, X_, U_, LP_, R_, V_ = (torch.stack(z) for z in (ss, xs, acts, logps, rs, vs))   # (T,B,...)
        adv = torch.zeros(T, B)
        last = torch.zeros(B)
        for t in reversed(range(T)):
            nv = v_last if t == T - 1 else V_[t + 1]
            delta = R_[t] + gamma * nv - V_[t]
            last = delta + gamma * lam * last
            adv[t] = last
        ret = adv + V_
        # chunks: (n_chunks, L, ...)
        def chunks(z):
            z = z.reshape(T // L, L, B, *z.shape[2:]).transpose(1, 2)      # (T/L, B, L, ...)
            return z.reshape(-1, L, *z.shape[3:])
        cS, cU, cLP, cA, cR = chunks(S_), chunks(U_), chunks(LP_), chunks(adv), chunks(ret)
        cX0 = X_.reshape(T // L, L, B, -1)[:, 0].reshape(-1, X_.shape[-1])  # the state each chunk starts from
        nC = cS.shape[0]
        for _ in range(a.epochs):
            perm = torch.randperm(nC)
            for i in range(0, nC, a.minibatch):
                idx = perm[i:i + a.minibatch]
                x = cX0[idx]
                means = []
                for k in range(L):
                    mean, x = pi.step(x, cS[idx, k])
                    means.append(mean)
                mean = torch.stack(means, 1)
                dist = torch.distributions.Normal(mean, pi.log_std.exp())
                lp = dist.log_prob(cU[idx]).sum(-1)
                A = cA[idx]
                A = (A - A.mean()) / (A.std() + 1e-8)
                ratio = (lp - cLP[idx]).exp()
                pl = -torch.min(ratio * A, ratio.clamp(1 - clip, 1 + clip) * A).mean()
                vl = (vf(cS[idx]).squeeze(-1) - cR[idx]).pow(2).mean()
                ent = dist.entropy().sum(-1).mean()
                opt.zero_grad()
                (pl + 0.5 * vl - 0.0 * ent).backward()
                nn.utils.clip_grad_norm_(list(pi.parameters()) + list(vf.parameters()), 0.5)
                opt.step()
        ep_ret = R_.sum(0).mean().item()
        if a.task == "cmd":                                                # mean |v_x - v*| over the episode
            vel = (1.5 - R_ - 0.1 * U_.clamp(-1, 1).pow(2).sum(-1)).mean().item()
        else:
            vel = (R_ + 0.1 * U_.clamp(-1, 1).pow(2).sum(-1)).mean().item()
        print(f"it {it:4d}  steps {it * T * B / 1e6:5.2f}M  ret {ep_ret:+8.1f}  {'verr' if a.task == 'cmd' else 'vel'} {vel:+.2f}  "
              f"std {pi.log_std.exp().mean().item():.2f}  ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
