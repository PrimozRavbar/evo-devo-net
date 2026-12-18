"""Shared actor-critic for phase 2. Every agent's decision depends only on its own observation:
its own features, its K candidates, and a pooled summary of its environment (critic context).
So any subset of agents can be evaluated on its own (the update stores a sample of agents)."""
from __future__ import annotations

import torch
import torch.nn as nn
from torch.distributions import Categorical, Normal

from .config import ScaleModelConfig
from .env import N_OPS, OP_CUT, OP_EDIT, OP_PLAST, OP_PRICE, OP_PRUNE, OP_SET_W

NEG = -1e9


class LocalActorCritic(nn.Module):
    def __init__(self, own_dim: int, cand_dim: int, glob_dim: int, cfg: ScaleModelConfig):
        super().__init__()
        E, C = cfg.enc_hidden, cfg.cand_hidden
        self.trunk = nn.Sequential(nn.Linear(own_dim, E), nn.ReLU(), nn.Linear(E, E), nn.ReLU())
        self.linear = cfg.edit_head == "linear"
        self.cand_dim = cand_dim
        if self.linear:                                                    # hypernetwork: the trunk writes P (cand_dim x 4);
            self.P_head = nn.Linear(E, cand_dim * 4)                       # per-candidate outputs = cand @ P + b
            self.P_bias = nn.Parameter(torch.zeros(4))
            self.op_head = nn.Sequential(nn.Linear(E, E), nn.ReLU(), nn.Linear(E, N_OPS))   # own features only
            with torch.no_grad():
                self.P_head.weight.mul_(0.1)
                self.P_head.weight.view(cand_dim, 4, E)[:, 3].zero_()      # w mean starts at 0
                self.P_head.bias.view(cand_dim, 4)[:, 3].zero_()
        else:
            self.cand_in = nn.Linear(cand_dim, C)
            self.cand_ctx = nn.Linear(E, C)
            self.cand_out = nn.Sequential(nn.ReLU(), nn.Linear(C, C), nn.ReLU(), nn.Linear(C, 4))  # set, prune, cut, w
            self.op_head = nn.Sequential(nn.Linear(E + 2 * C, E), nn.ReLU(), nn.Linear(E, N_OPS))
        self.bias_head = nn.Linear(E, 1)
        self.log_std = nn.Parameter(torch.full((2,), cfg.init_log_std))   # [weight, bias]
        self.ctx = nn.Sequential(nn.Linear(2 * own_dim + glob_dim, E), nn.ReLU())
        self.critic = nn.Sequential(nn.Linear(2 * E, E), nn.ReLU(), nn.Linear(E, 2))  # [V_G, V_own]
        self.mean_bound, self.log_std_range = cfg.mean_bound, cfg.log_std_range
        # start with zero means for weights and biases (quiet networks)
        with torch.no_grad():
            if not self.linear:
                self.cand_out[-1].weight[3].zero_()
                self.cand_out[-1].bias[3].zero_()
            self.bias_head.weight.zero_()
            self.bias_head.bias.zero_()

    def _actor(self, obs):
        h = self.trunk(obs["own"])                                         # (...,E)
        if self.linear:                                                    # one trunk pass, then K x cand_dim x 4
            P = self.P_head(h).view(*h.shape[:-1], self.cand_dim, 4)
            out = torch.matmul(obs["cand"], P) + self.P_bias               # (...,K,4)
            op_logits = self.op_head(h)
        else:
            c = self.cand_in(obs["cand"]) + self.cand_ctx(h)[..., None, :]     # (...,K,C)
            out = self.cand_out(c)
            rc = torch.relu(c)
            op_logits = self.op_head(torch.cat([h, rc.mean(-2), rc.amax(-2)], -1))
        op_logits = op_logits.masked_fill(~obs["op_mask"], NEG)
        mb = self.mean_bound
        w_mean = mb * torch.tanh(out[..., 3] / mb)
        b_mean = mb * torch.tanh(self.bias_head(h).squeeze(-1) / mb)
        return h, Categorical(logits=op_logits), out[..., :3], w_mean, b_mean

    def values(self, obs, h):
        ctx = self.ctx(torch.cat([obs["pooled"], obs["glob"]], -1))
        return self.critic(torch.cat([h, ctx], -1))                        # (...,2)

    @staticmethod
    def _target_dist(op, tl, obs):
        """Target slot for set (own axon), prune (own axon) or cut (incoming axon from that candidate)."""
        is_p, is_c = (op == OP_PRUNE)[..., None], (op == OP_CUT)[..., None]
        logits = torch.where(is_p, tl[..., 1], torch.where(is_c, tl[..., 2], tl[..., 0]))
        mask = torch.where(is_p, obs["prune_mask"], torch.where(is_c, obs["cut_mask"], torch.where(
            (op == OP_SET_W)[..., None], obs["set_mask"], torch.ones_like(obs["set_mask"]))))
        return Categorical(logits=logits.masked_fill(~mask, NEG))

    def _value_dist(self, op, target, w_mean, b_mean):
        wm = w_mean.gather(-1, target[..., None]).squeeze(-1)
        is_w = op == OP_SET_W
        ls = self.log_std.clamp(*self.log_std_range)
        return Normal(torch.where(is_w, wm, b_mean), torch.where(is_w, ls[0].exp(), ls[1].exp()))

    @staticmethod
    def _uses(op):
        return (op == OP_SET_W) | (op == OP_PRUNE) | (op == OP_CUT), (op <= 1) | (op == OP_PRICE) | (op == OP_PLAST)   # target, value used

    @staticmethod
    def decode(u, w_max):
        return w_max * torch.tanh(u)

    def _edit_dist(self, w_mean):
        """OP_EDIT: one value per own axon slot, from the same per-candidate head as SET_W."""
        ls = self.log_std.clamp(*self.log_std_range)
        return Normal(w_mean, ls[0].exp().expand_as(w_mean))

    @torch.no_grad()
    def act(self, obs, deterministic=False):
        h, op_d, tl, w_mean, b_mean = self._actor(obs)
        op = op_d.probs.argmax(-1) if deterministic else op_d.sample()
        t_d = self._target_dist(op, tl, obs)
        target = t_d.probs.argmax(-1) if deterministic else t_d.sample()
        v_d = self._value_dist(op, target, w_mean, b_mean)
        u0 = v_d.mean if deterministic else v_d.sample()
        e_d = self._edit_dist(w_mean)
        uk = e_d.mean if deterministic else e_d.sample()
        ut, uv = self._uses(op)
        ue = ((op == OP_EDIT)[..., None] & obs["prune_mask"]).float()
        logp = op_d.log_prob(op) + ut * t_d.log_prob(target) + uv * v_d.log_prob(u0) + (ue * e_d.log_prob(uk)).sum(-1)
        u = torch.cat([u0[..., None], uk], -1)                             # (..., 1+K)
        return op, target, u, logp, self.values(obs, h)

    def evaluate(self, obs, op, target, u):
        h, op_d, tl, w_mean, b_mean = self._actor(obs)
        t_d = self._target_dist(op, tl, obs)
        v_d = self._value_dist(op, target, w_mean, b_mean)
        e_d = self._edit_dist(w_mean)
        ut, uv = (x.float() for x in self._uses(op))
        ue = ((op == OP_EDIT)[..., None] & obs["prune_mask"]).float()
        logp = op_d.log_prob(op) + ut * t_d.log_prob(target) + uv * v_d.log_prob(u[..., 0]) \
            + (ue * e_d.log_prob(u[..., 1:])).sum(-1)
        ent = op_d.entropy() + ut * t_d.entropy() + uv * v_d.entropy() + (ue * e_d.entropy()).sum(-1)
        return logp, ent, self.values(obs, h)
