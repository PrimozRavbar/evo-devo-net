"""Shared actor-critic network for all hyper-neurons.

One network, used by every agent:
  * trunk  : 2-layer MLP encoder of the agent's own (local) observation, optionally followed by
             a GRU (ModelConfig.use_gru, 512 units) that carries each agent's memory across the
             growth steps (obs["hx"] is the state before the step; act() leaves the new one in
             self.next_hx)
  * actor  : op head (set weight / set bias / prune / no-op),
             candidate scorer (one score per possible target, plus the weight it would set),
             bias head; continuous values are Gaussian, squashed by tanh to [-w_max, w_max]
  * critic : centralized. Trunk features + an embedding of the global state
             (a permutation-invariant encoder over all nodes and their connections).
             Two value heads: V_G (global objective) and V_D (difference reward).
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torch.distributions import Categorical, Normal

from .config import ModelConfig
from .env import N_OPS, OP_MOVE, OP_PRUNE, OP_SET_B, OP_SET_W

NEG = -1e9


def mlp(i: int, h: int, o: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(i, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, o))


class ActorCritic(nn.Module):
    def __init__(self, own_dim: int, cand_dim: int, node_dim: int, cfg: ModelConfig):
        super().__init__()
        E, C, Hg = cfg.enc_hidden, cfg.cand_hidden, cfg.global_hidden
        self.trunk = nn.Sequential(nn.Linear(own_dim, E), nn.ReLU(), nn.Linear(E, E), nn.ReLU())
        self.use_gru = cfg.use_gru
        self.gru_hidden = cfg.gru_hidden
        if cfg.use_gru:
            self.gru = nn.GRUCell(E, cfg.gru_hidden)
        H = cfg.gru_hidden if cfg.use_gru else E          # width of the per-agent features
        self.next_hx = None

        # candidate scorer: f(cand_ij) + g(h_i) -> [logit_set, logit_prune, weight_mean]
        self.cand_in = nn.Linear(cand_dim, C)
        self.cand_ctx = nn.Linear(H, C)
        self.cand_out = nn.Sequential(nn.ReLU(), nn.Linear(C, C), nn.ReLU(), nn.Linear(C, 4))

        # signalling: each agent emits a learned message; messages travel along axons (both
        # directions) and as a broadcast mean, and candidates expose their message to scorers
        self.signal_dim = cfg.signal_dim
        if cfg.signal_dim:
            Sd = cfg.signal_dim
            self.sig_out = nn.ModuleList([nn.Linear(H, Sd) for _ in range(cfg.signal_rounds)])
            self.sig_upd = nn.ModuleList([nn.Sequential(nn.Linear(H + 3 * Sd, H), nn.ReLU())
                                          for _ in range(cfg.signal_rounds)])
            self.sig_final = nn.Linear(H, Sd)
            self.cand_sig = nn.Linear(Sd, C)

        self.op_head = nn.Sequential(nn.Linear(H + 2 * C, H), nn.ReLU(), nn.Linear(H, N_OPS))
        self.bias_head = nn.Linear(H, 1)
        self.move_gain = nn.Linear(H, 1)          # >0 towards attractive agents, <0 away
        self.log_std_move = nn.Parameter(torch.full((1,), cfg.init_log_std))
        self.log_std = nn.Parameter(torch.full((2,), cfg.init_log_std))  # [weight, bias]
        self.mean_bound = cfg.mean_bound
        self.log_std_range = cfg.log_std_range

        # centralized critic
        self.node_enc = nn.Sequential(nn.Linear(node_dim, Hg), nn.ReLU())
        self.node_mix = nn.Sequential(nn.Linear(3 * Hg, Hg), nn.ReLU(), nn.Linear(Hg, Hg), nn.ReLU())
        self.critic = nn.Sequential(nn.Linear(H + 2 * Hg + 2, H), nn.ReLU(), nn.Linear(H, 2))

    # ------------------------------------------------------------------ parts
    def _features(self, obs: dict) -> torch.Tensor:
        e = self.trunk(obs["own"])                                         # (B,N,E)
        if not self.use_gru:
            return e
        B, N, _ = e.shape
        hx = obs.get("hx")
        if hx is None:
            hx = e.new_zeros(B, N, self.gru_hidden)
        h = self.gru(e.reshape(B * N, -1), hx.reshape(B * N, -1)).reshape(B, N, -1)
        self.next_hx = h.detach()
        return h

    def init_hidden(self, B: int, N: int, device) -> torch.Tensor | None:
        return torch.zeros(B, N, self.gru_hidden, device=device) if self.use_gru else None

    def _actor(self, obs: dict):
        h = self._features(obs)                                            # (B,N,H)
        if self.signal_dim:
            h = self._signal(h, obs["adj"])
        c = self.cand_in(obs["cand"]) + self.cand_ctx(h)[:, :, None, :]    # (B,N,N,C)
        if self.signal_dim:
            m = torch.tanh(self.sig_final(h))                              # (B,N,Sd) final signal
            c = c + self.cand_sig(m)[:, None, :, :]                        # candidate j shows its signal
        out = self.cand_out(c)                                     # (B,N,N,4): set, prune, w, attract
        pooled = torch.cat([torch.relu(c).mean(2), torch.relu(c).amax(2)], -1)
        op_logits = self.op_head(torch.cat([h, pooled], -1))
        mb = self.mean_bound
        w_mean = mb * torch.tanh(out[..., 2] / mb)
        b_mean = mb * torch.tanh(self.bias_head(h).squeeze(-1) / mb)
        # chemotaxis: direction = attraction-weighted mean of directions to the other agents
        attract = torch.softmax(out[..., 3], dim=-1)                      # (B,N,N)
        direction = (attract[..., None] * obs["cand"][..., :2]).sum(2)    # (B,N,2)
        direction = direction / (direction.norm(dim=-1, keepdim=True) + 1e-3)
        m_mean = mb * torch.tanh(self.move_gain(h) * direction / mb)
        return h, op_logits, out[..., 0], out[..., 1], w_mean, b_mean, m_mean

    def _signal(self, h: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        """Rounds of message passing. adj[b,i,j] = weight of axon i->j (normalized)."""
        a = adj.abs()
        for out, upd in zip(self.sig_out, self.sig_upd):
            m = torch.tanh(out(h))                                         # (B,N,Sd)
            from_pre = torch.bmm(a.transpose(1, 2), m)                     # signals arriving along my inputs
            from_post = torch.bmm(a, m)                                    # retrograde: from my targets
            bcast = m.mean(1, keepdim=True).expand_as(m)                   # diffuse broadcast
            h = h + upd(torch.cat([h, from_pre, from_post, bcast], -1))
        return h

    def values(self, obs: dict, h: torch.Tensor) -> torch.Tensor:
        """(B,N,2): [V_G, V_D] per agent."""
        e = self.node_enc(obs["node"])                                     # (B,N,Hg)
        adj = obs["adj"]                                                   # (B,i,j) weight i->j
        incoming = torch.bmm(adj.transpose(1, 2), e)                       # messages into j
        outgoing = torch.bmm(adj, e)                                       # messages out of i
        e = self.node_mix(torch.cat([e, incoming, outgoing], -1))
        g = torch.cat([e.mean(1), e.amax(1), obs["glob"]], -1)             # (B, 2Hg+2)
        B, N, _ = h.shape
        return self.critic(torch.cat([h, g[:, None].expand(B, N, -1)], -1))

    def _dists(self, obs: dict, op: torch.Tensor | None = None):
        h, op_logits, set_l, prune_l, w_mean, b_mean, m_mean = self._actor(obs)
        op_dist = Categorical(logits=op_logits.masked_fill(~obs["op_mask"], NEG))
        return h, op_dist, set_l, prune_l, w_mean, b_mean, m_mean

    @staticmethod
    def _target_logits(op, set_l, prune_l, set_mask, prune_mask):
        is_s = (op == OP_SET_W)[..., None]
        is_p = (op == OP_PRUNE)[..., None]
        logits = torch.where(is_p, prune_l, set_l)
        mask = torch.where(is_s, set_mask, torch.where(is_p, prune_mask, torch.ones_like(set_mask)))
        return logits.masked_fill(~mask, NEG)

    def _value_dist(self, op, target, w_mean, b_mean):
        wm = w_mean.gather(-1, target[..., None]).squeeze(-1)
        mean = torch.where(op == OP_SET_W, wm, b_mean)
        log_std = self.log_std.clamp(*self.log_std_range)
        std = torch.where(op == OP_SET_W, log_std[0].exp(), log_std[1].exp())
        return Normal(mean, std)

    def _move_dist(self, m_mean):
        log_std = self.log_std_move.clamp(*self.log_std_range)
        return Normal(m_mean, log_std.exp())

    # ------------------------------------------------------------- interface
    # The continuous action u has 3 numbers per agent: u[...,0] is the weight / bias
    # (value = w_max * tanh(u0)), u[...,1:3] is the move (step = move_step * tanh(u12)).
    @staticmethod
    def decode(u: torch.Tensor, w_max: float):
        """u (B,N,3) -> value (B,N), move (B,N,2)."""
        return w_max * torch.tanh(u[..., 0]), torch.tanh(u[..., 1:])

    @torch.no_grad()
    def act(self, obs: dict, deterministic: bool = False):
        h, op_dist, set_l, prune_l, w_mean, b_mean, m_mean = self._dists(obs)
        op = op_dist.probs.argmax(-1) if deterministic else op_dist.sample()
        tl = self._target_logits(op, set_l, prune_l, obs["set_mask"], obs["prune_mask"])
        t_dist = Categorical(logits=tl)
        target = tl.argmax(-1) if deterministic else t_dist.sample()
        v_dist = self._value_dist(op, target, w_mean, b_mean)
        mv_dist = self._move_dist(m_mean)
        u0 = v_dist.mean if deterministic else v_dist.sample()
        um = mv_dist.mean if deterministic else mv_dist.sample()
        u = torch.cat([u0[..., None], um], -1)
        logp = self._joint_logp(op, target, u, op_dist, t_dist, v_dist, mv_dist)
        values = self.values(obs, h)
        return op, target, u, logp, values

    @staticmethod
    def _uses(op):
        uses_t = (op == OP_SET_W) | (op == OP_PRUNE)
        uses_v = (op == OP_SET_W) | (op == OP_SET_B)
        uses_m = op == OP_MOVE
        return uses_t, uses_v, uses_m

    def _joint_logp(self, op, target, u, op_dist, t_dist, v_dist, mv_dist):
        uses_t, uses_v, uses_m = self._uses(op)
        return (op_dist.log_prob(op) + uses_t * t_dist.log_prob(target)
                + uses_v * v_dist.log_prob(u[..., 0]) + uses_m * mv_dist.log_prob(u[..., 1:]).sum(-1))

    def evaluate(self, obs: dict, op, target, u):
        """log-prob, entropy (B,N) and values (B,N,2) of stored actions."""
        h, op_dist, set_l, prune_l, w_mean, b_mean, m_mean = self._dists(obs)
        tl = self._target_logits(op, set_l, prune_l, obs["set_mask"], obs["prune_mask"])
        t_dist = Categorical(logits=tl)
        v_dist = self._value_dist(op, target, w_mean, b_mean)
        mv_dist = self._move_dist(m_mean)
        logp = self._joint_logp(op, target, u, op_dist, t_dist, v_dist, mv_dist)
        uses_t, uses_v, uses_m = (x.float() for x in self._uses(op))
        ent = (op_dist.entropy() + uses_t * t_dist.entropy() + uses_v * v_dist.entropy()
               + uses_m * mv_dist.entropy().sum(-1))
        return logp, ent, self.values(obs, h)
