"""MAPPO: rollouts with shared parameters, per-component GAE, clipped PPO update.

Rewards have two components, each with its own value head:
    G   : global objective (same for every agent)
    D_i : difference reward of agent i  (G - G without agent i)
Advantages are mixed: A_i = alpha * A_G + (1 - alpha) * A_D,i
so alpha slides from fully cooperative (1) to "compete for credit" (0).
"""
from __future__ import annotations

import time

import torch
import torch.nn as nn

from .config import Config
from .env import HyperNeuronEnv
from .model import ActorCritic

OBS_KEYS = ("own", "cand", "node", "adj", "glob", "op_mask", "set_mask", "prune_mask")
AGENT_KEYS = ("own", "cand", "op_mask", "set_mask", "prune_mask")   # indexed by acting agent


def gae(rewards, values, gamma, lam):
    """rewards, values: (T, ...). Episode ends after the last step (no bootstrap)."""
    T = rewards.shape[0]
    adv = torch.zeros_like(rewards)
    last = torch.zeros_like(rewards[0])
    for t in reversed(range(T)):
        next_v = values[t + 1] if t + 1 < T else torch.zeros_like(values[0])
        delta = rewards[t] + gamma * next_v - values[t]
        last = delta + gamma * lam * last
        adv[t] = last
    return adv, adv + values


class MAPPO:
    def __init__(self, cfg: Config, device: torch.device):
        self.cfg = cfg
        self.device = device
        self.env = HyperNeuronEnv(cfg.env, cfg.ppo.n_envs, device, seed=cfg.seed)
        self.model = ActorCritic(self.env.own_dim, self.env.cand_dim, self.env.node_dim, cfg.model).to(device)
        self.opt = torch.optim.Adam(self.model.parameters(), lr=cfg.ppo.lr, eps=1e-5)
        self.obs_keys = OBS_KEYS + (("hx",) if cfg.model.use_gru else ())
        self.agent_keys = AGENT_KEYS + (("hx",) if cfg.model.use_gru else ())

    @torch.no_grad()
    def play(self, deterministic: bool = True, layout_seed: int | None = None):
        """Grow one episode in every environment with the current policy (no training)."""
        env = self.env
        obs = env.reset(layout_seed=layout_seed)
        hx = self.model.init_hidden(env.B, env.N, self.device)
        for _ in range(self.cfg.env.growth_steps):
            if hx is not None:
                obs["hx"] = hx
            op, target, u, _, _ = self.model.act(obs, deterministic=deterministic)
            hx = self.model.next_hx
            obs, *_ = env.step(op, target, *self.model.decode(u, env.cfg.w_max))
        return env

    # ---------------------------------------------------------------- rollout
    def rollout(self) -> tuple[dict, dict]:
        env, T = self.env, self.cfg.env.growth_steps
        obs = env.reset()
        buf = {k: [] for k in self.obs_keys + ("op", "target", "u", "logp", "values", "rG", "rD")}
        hx = self.model.init_hidden(env.B, env.N, self.device)
        for _ in range(T):
            if hx is not None:
                obs["hx"] = hx
            op, target, u, logp, values = self.model.act(obs)
            hx = self.model.next_hx
            value, move = self.model.decode(u, env.cfg.w_max)
            for k in self.obs_keys:
                buf[k].append(obs[k])
            obs, rG, rD, done, info = env.step(op, target, value, move)
            for k, v in (("op", op), ("target", target), ("u", u), ("logp", logp),
                         ("values", values), ("rG", rG), ("rD", rD)):
                buf[k].append(v)
        batch = {k: torch.stack(v) for k, v in buf.items()}               # (T, B, ...)
        stats = {
            "G": info["G"].mean().item(),
            "score": info["score"].mean().item(),
            "acc": info["acc"].mean().item(),
            "solved": (info["acc"] == 1).float().mean().item(),
            "cost": info["cost"].mean().item(),
            "conns": env.E.sum((1, 2)).float().mean().item(),
            "D_hidden": env.D[:, env.cfg.n_inputs + env.cfg.n_outputs :].mean().item(),
            "ops": torch.bincount(batch["op"].flatten(), minlength=5).float().div(batch["op"].numel()).tolist(),
        }
        return batch, stats

    # ------------------------------------------------------------------ update
    def update(self, batch: dict) -> dict:
        p, e = self.cfg.ppo, self.cfg.env
        T, B, N = batch["op"].shape
        rG = batch["rG"][:, :, None].expand(T, B, N)
        vals = batch["values"]
        advG, retG = gae(rG, vals[..., 0], p.gamma, p.gae_lambda)
        advD, retD = gae(batch["rD"], vals[..., 1], p.gamma, p.gae_lambda)
        adv = e.alpha * advG + (1 - e.alpha) * advD
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        ret = torch.stack([retG, retD], -1)

        # flatten time and env into one batch dimension (agents stay grouped by env,
        # because the critic needs the whole environment's state)
        flat = {k: v.reshape(T * B, *v.shape[2:]) for k, v in batch.items()}
        flat["adv"] = adv.reshape(T * B, N)
        flat["ret"] = ret.reshape(T * B, N, 2)
        n = T * B
        mb = n // p.minibatches
        logs = {"pi_loss": 0.0, "v_loss": 0.0, "entropy": 0.0, "clipfrac": 0.0}
        count = 0
        for _ in range(p.epochs):
            perm = torch.randperm(n, device=self.device)
            for s in range(0, n, mb):
                idx = perm[s : s + mb]
                obs = {k: flat[k][idx] for k in self.obs_keys}
                sel = lambda x: x[idx]
                k_sub = p.agent_subsample
                if k_sub and k_sub < N and not self.cfg.model.signal_dim:
                    # without signalling an agent's action depends only on its own rows, so a random
                    # subset of agents gives an unbiased, much cheaper policy/value gradient
                    ag = torch.randperm(N, device=self.device)[:k_sub]
                    for key in self.agent_keys:
                        obs[key] = obs[key][:, ag]
                    sel = lambda x: x[idx][:, ag]
                logp, ent, v = self.model.evaluate(obs, sel(flat["op"]), sel(flat["target"]), sel(flat["u"]))
                ratio = (logp - sel(flat["logp"])).exp()
                a = sel(flat["adv"])
                pi_loss = -torch.min(ratio * a, ratio.clamp(1 - p.clip, 1 + p.clip) * a).mean()
                v_loss = (v - sel(flat["ret"])).pow(2).mean()
                ent = ent.mean()
                loss = pi_loss + p.value_coef * v_loss - p.entropy_coef * ent
                self.opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), p.max_grad_norm)
                self.opt.step()
                logs["pi_loss"] += pi_loss.item()
                logs["v_loss"] += v_loss.item()
                logs["entropy"] += ent.item()
                logs["clipfrac"] += ((ratio - 1).abs() > p.clip).float().mean().item()
                count += 1
        return {k: v / count for k, v in logs.items()}

    # ------------------------------------------------------------------- train
    def train(self, iterations: int | None = None, callback=None) -> list[dict]:
        iterations = iterations or self.cfg.ppo.iterations
        history = []
        for it in range(1, iterations + 1):
            t0 = time.time()
            batch, stats = self.rollout()
            t1 = time.time()
            logs = self.update(batch)
            t2 = time.time()
            rec = {"iter": it, **stats, **logs, "t_rollout": t1 - t0, "t_update": t2 - t1}
            history.append(rec)
            if callback is not None:
                callback(rec)
        return history
