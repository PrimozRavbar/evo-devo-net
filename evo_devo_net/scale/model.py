"""Shared actor-critic for phase 2. Every agent's decision depends only on its own observation:
its own features, its K candidates, and a pooled summary of its environment (critic context).
So any subset of agents can be evaluated on its own (the update stores a sample of agents)."""
from __future__ import annotations

import torch
import torch.nn as nn
from torch.distributions import Categorical, Normal, kl_divergence

from .config import ScaleModelConfig
from .env import (N_OPS, N_OPS_GAMES, OP_CONTEST, OP_CUT, OP_DIVIDE, OP_EDIT, OP_JUNCTION, OP_PLAST, OP_POLICE, OP_PRICE,
                  OP_PRUNE, OP_SET_ROLE, OP_SET_W, OP_TRIAL, OP_TRIAL_G, OP_TUNE, OP_TWIN)

NEG = -1e9


class LocalActorCritic(nn.Module):
    def __init__(self, own_dim: int, cand_dim: int, glob_dim: int, cfg: ScaleModelConfig, fac_idx=None, n_ops: int = N_OPS,
                 junc: bool = False, n_tune: int = 0, cons_choices: int = 0, clonal: bool = False, tune_cats=()):
        super().__init__()
        self.clonal = clonal                                               # game clonal: DIVIDE / CONTEST use the latent z
        self.n_ops = n_ops                                                 # 10 with the twins game (TWIN, APOPTOSE)
        E, C = cfg.enc_hidden, cfg.cand_hidden
        self.trunk = nn.Sequential(nn.Linear(own_dim, E), nn.ReLU(), nn.Linear(E, E), nn.ReLU())
        self.linear = cfg.edit_head == "linear"
        self.latent = cfg.edit_head == "latent"
        self.cand_dim = cand_dim
        self.op_count = {"edit": 0.0, "target": 0.0}                       # per-decision extras (analytic, multiply-add = 2)
        if self.latent:                                                    # policy design A: a low-rank latent edit
            r = self.r = cfg.latent_r
            self.register_buffer("fac_idx", torch.as_tensor(fac_idx if fac_idx is not None else [], dtype=torch.long))
            self.op_head = nn.Linear(E, n_ops)
            self.mu_head = nn.Linear(E, r)                                 # mean of z (tanh-bounded)
            self.z_log_std = nn.Parameter(torch.full((r,), cfg.latent_init_log_std))   # state-independent
            self.z_log_std_range = cfg.latent_log_std_range
            self.q_head = nn.Linear(E, 4 * r)                              # candidate scores f_k . q: set, prune, cut, w
            with torch.no_grad():
                self.mu_head.weight.zero_(); self.mu_head.bias.zero_()     # mean edits start at 0
                self.q_head.weight.mul_(0.1)
                self.q_head.weight.view(r, 4, E)[:, 3].zero_(); self.q_head.bias.view(r, 4)[:, 3].zero_()
        elif self.linear:                                                    # hypernetwork: the trunk writes P (cand_dim x 4);
            self.P_head = nn.Linear(E, cand_dim * 4)                       # per-candidate outputs = cand @ P + b
            self.P_bias = nn.Parameter(torch.zeros(4))
            self.op_head = nn.Sequential(nn.Linear(E, E), nn.ReLU(), nn.Linear(E, n_ops))   # own features only
            with torch.no_grad():
                self.P_head.weight.mul_(0.1)
                self.P_head.weight.view(cand_dim, 4, E)[:, 3].zero_()      # w mean starts at 0
                self.P_head.bias.view(cand_dim, 4)[:, 3].zero_()
        else:
            self.cand_in = nn.Linear(cand_dim, C)
            self.cand_ctx = nn.Linear(E, C)
            self.cand_out = nn.Sequential(nn.ReLU(), nn.Linear(C, C), nn.ReLU(), nn.Linear(C, 4))  # set, prune, cut, w
            self.op_head = nn.Sequential(nn.Linear(E + 2 * C, E), nn.ReLU(), nn.Linear(E, n_ops))
        self.bias_head = nn.Linear(E, 1)
        self.log_std = nn.Parameter(torch.full((2,), cfg.init_log_std))   # [weight, bias]
        self.ctx = nn.Sequential(nn.Linear(2 * own_dim + glob_dim, E), nn.ReLU())
        self.critic = nn.Sequential(nn.Linear(2 * E, E), nn.ReLU(), nn.Linear(E, 2))  # [V_G, V_own]
        self.mean_bound, self.log_std_range = cfg.mean_bound, cfg.log_std_range
        # start with zero means for weights and biases (quiet networks)
        with torch.no_grad():
            if not (self.linear or self.latent):
                self.cand_out[-1].weight[3].zero_()
                self.cand_out[-1].bias[3].zero_()
            self.bias_head.weight.zero_()
            self.bias_head.bias.zero_()
        if n_ops >= N_OPS_GAMES:                                           # games castes / colonies: SET_ROLE's own value mean
            self.role_head = nn.Linear(E, 1)                               # (created last: older designs are unchanged)
            with torch.no_grad():
                self.role_head.weight.zero_()
                self.role_head.bias.zero_()
        # extra heads (created last, only when used: older designs are unchanged). Latent head only.
        if (junc or n_tune or cons_choices or tune_cats) and not self.latent:
            raise ValueError("junctions / osc TUNE / consolidate-choose: need --edit-head latent")
        self.junc, self.n_tune, self.cons_choices = junc, n_tune, cons_choices
        self.tune_cats = tuple(tune_cats)                                  # spiking HNs: TUNE's categorical parts (burst, refractory)
        self.n_extra = n_tune + len(self.tune_cats) + (1 if cons_choices else 0)   # u = [u0, a_1..a_K, z, tune, tune cats, tag]
        if junc:                                                           # JUNCTION target scores [f_k, 1, open_k] . q_j
            self.junc_head = nn.Linear(E, self.r + 1)
            with torch.no_grad():
                self.junc_head.weight.mul_(0.1)
        if n_tune:                                                         # TUNE: Gaussian steps (dnu, dR, dkappa), mean tanh-bounded
            self.tune_head = nn.Linear(E, n_tune)
            self.tune_log_std = nn.Parameter(torch.full((n_tune,), cfg.latent_init_log_std))
            with torch.no_grad():
                self.tune_head.weight.zero_(); self.tune_head.bias.zero_()
        if cons_choices:                                                   # tag length: a categorical with each tagging edit
            self.cons_head = nn.Linear(E, cons_choices)
            with torch.no_grad():
                self.cons_head.weight.zero_(); self.cons_head.bias.zero_()
        if self.tune_cats:                                                 # created last: other designs are unchanged
            self.tune_cat_heads = nn.ModuleList([nn.Linear(E, n) for n in self.tune_cats])
            with torch.no_grad():
                for hd in self.tune_cat_heads:
                    hd.weight.zero_(); hd.bias.zero_()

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
    def _target_dist(op, tl, obs, jl=None):
        """Target slot for set (own axon), prune (own axon) or cut (incoming axon from that candidate); JUNCTION (jl: its
        own scores, junc_mask)."""
        is_p, is_c = ((op == OP_PRUNE) | (op == OP_TRIAL))[..., None], (op == OP_CUT)[..., None]   # TRIAL (ledger): own axon
        cut_m = obs["cut_mask"]
        if "police_mask" in obs:                                           # game colonies: POLICE scores like CUT, own mask
            is_po = (op == OP_POLICE)[..., None]
            is_c = is_c | is_po
            cut_m = torch.where(is_po, obs["police_mask"], cut_m)
        logits = torch.where(is_p, tl[..., 1], torch.where(is_c, tl[..., 2], tl[..., 0]))
        mask = torch.where(is_p, obs["prune_mask"], torch.where(is_c, cut_m, torch.where(
            (op == OP_SET_W)[..., None], obs["set_mask"], torch.ones_like(obs["set_mask"]))))
        if "contest_mask" in obs:                                          # game clonal: CONTEST scores like SET_W, own mask
            mask = torch.where((op == OP_CONTEST)[..., None], obs["contest_mask"], mask)
        if jl is not None:
            is_j = (op == OP_JUNCTION)[..., None]
            logits = torch.where(is_j, jl, logits)
            mask = torch.where(is_j, obs["junc_mask"], mask)
        return Categorical(logits=logits.masked_fill(~mask, NEG))

    def _value_dist(self, op, target, w_mean, b_mean):
        wm = w_mean.gather(-1, target[..., None]).squeeze(-1)
        is_w = op == OP_SET_W
        ls = self.log_std.clamp(*self.log_std_range)
        return Normal(torch.where(is_w, wm, b_mean), torch.where(is_w, ls[0].exp(), ls[1].exp()))

    @staticmethod
    def _uses(op):
        return (op == OP_SET_W) | (op == OP_PRUNE) | (op == OP_CUT) | (op == OP_POLICE) | (op == OP_JUNCTION) | (op == OP_CONTEST) \
            | (op == OP_TRIAL), \
            (op <= 1) | (op == OP_PRICE) | (op == OP_PLAST) | (op == OP_SET_ROLE) | (op == OP_TRIAL) | (op == OP_TRIAL_G)   # target, value used
            # (ledger: TRIAL's slot from the target head, TRIAL / TRIAL_G amplitude from the scalar value)

    def _vmean(self, h, op, b_mean):
        """The scalar value's mean: SET_ROLE (games castes / colonies) has its own head; the rest use the bias head."""
        if not hasattr(self, "role_head"):
            return b_mean
        mb = self.mean_bound
        return torch.where(op == OP_SET_ROLE, mb * torch.tanh(self.role_head(h).squeeze(-1) / mb), b_mean)

    def decode(self, u, w_max):
        if self.latent:                                                    # u = [u0, a_1..a_K, z]: a_k = clip(f_k . z) in [-1, 1]
            ne = getattr(self, "n_extra", 0)
            if ne:                                                         # extras pass raw: TUNE steps, tag choice index
                L = u.shape[-1]
                return torch.cat([w_max * torch.tanh(u[..., :1]), w_max * u[..., 1:L - ne - self.r], u[..., L - ne:]], -1)
            return torch.cat([w_max * torch.tanh(u[..., :1]), w_max * u[..., 1:u.shape[-1] - self.r]], -1)
        return w_max * torch.tanh(u)

    def _edit_dist(self, w_mean):
        """OP_EDIT: one value per own axon slot, from the same per-candidate head as SET_W."""
        ls = self.log_std.clamp(*self.log_std_range)
        return Normal(w_mean, ls[0].exp().expand_as(w_mean))

    @torch.no_grad()
    def act(self, obs, deterministic=False):
        if self.latent:
            if getattr(self, "fast_act", False) and not deterministic and not self.junc and not getattr(self, "n_extra", 0) \
                    and "contest_mask" not in obs and "police_mask" not in obs:
                return self._act_latent_fast(obs)
            return self._act_latent(obs, deterministic)
        h, op_d, tl, w_mean, b_mean = self._actor(obs)
        op = op_d.probs.argmax(-1) if deterministic else op_d.sample()
        t_d = self._target_dist(op, tl, obs)
        target = t_d.probs.argmax(-1) if deterministic else t_d.sample()
        v_d = self._value_dist(op, target, w_mean, self._vmean(h, op, b_mean))
        u0 = v_d.mean if deterministic else v_d.sample()
        e_d = self._edit_dist(w_mean)
        uk = e_d.mean if deterministic else e_d.sample()
        ut, uv = self._uses(op)
        ue = ((op == OP_EDIT)[..., None] & obs["prune_mask"]).float()
        logp = op_d.log_prob(op) + ut * t_d.log_prob(target) + uv * v_d.log_prob(u0) + (ue * e_d.log_prob(uk)).sum(-1)
        u = torch.cat([u0[..., None], uk], -1)                             # (..., 1+K)
        return op, target, u, logp, self.values(obs, h)

    def evaluate(self, obs, op, target, u):
        if self.latent:
            return self._evaluate_latent(obs, op, target, u)
        h, op_d, tl, w_mean, b_mean = self._actor(obs)
        t_d = self._target_dist(op, tl, obs)
        v_d = self._value_dist(op, target, w_mean, self._vmean(h, op, b_mean))
        e_d = self._edit_dist(w_mean)
        ut, uv = (x.float() for x in self._uses(op))
        ue = ((op == OP_EDIT)[..., None] & obs["prune_mask"]).float()
        logp = op_d.log_prob(op) + ut * t_d.log_prob(target) + uv * v_d.log_prob(u[..., 0]) \
            + (ue * e_d.log_prob(u[..., 1:])).sum(-1)
        ent = op_d.entropy() + ut * t_d.entropy() + uv * v_d.entropy() + (ue * e_d.entropy()).sum(-1)
        return logp, ent, self.values(obs, h)

    # ------------------------------------------------------------------ policy design A (edit_head = "latent")
    def factors(self, obs):
        """f_k = [z_obs_k, w_k/w_max, target activity mean, corr(own, target), 1] per candidate slot (..., K, r)."""
        c = obs["cand"]
        if c.shape[-1] == self.r:                                          # (the env already appended the constant 1)
            return c
        if c.shape[-1] != self.r - 1:                                      # a full candidate vector: pick the factors
            assert self.fac_idx.numel() == self.r - 1, "latent head: this env gives no factor indices"
            c = c[..., self.fac_idx]
        return torch.cat([c, torch.ones_like(c[..., :1])], -1)

    def _latent_heads(self, obs):
        h = self.trunk(obs["own"])
        op_d = Categorical(logits=self.op_head(h).masked_fill(~obs["op_mask"], NEG))
        ls = self.z_log_std.clamp(*self.z_log_std_range)
        z_d = Normal(torch.tanh(self.mu_head(h)), ls.exp().expand(*h.shape[:-1], self.r))
        mb = self.mean_bound
        b_mean = mb * torch.tanh(self.bias_head(h).squeeze(-1) / mb)
        return h, op_d, z_d, b_mean

    def _scores(self, h, f, rows):
        """Candidate scores f_k . q(h), (..., K, 4), computed only for the given rows (SET_W / PRUNE / CUT chosen)."""
        tl = f.new_zeros(*f.shape[:-1], 4)
        idx = rows.nonzero(as_tuple=True)
        if idx[0].numel():
            q = self.q_head(h[idx]).view(-1, self.r, 4)
            tl[idx] = torch.matmul(f[idx], q)
            n, K = idx[0].numel(), f.shape[-2]
            self.op_count["target"] += n * (2 * self.q_head.in_features * self.q_head.out_features + 2 * K * self.r * 4)
        return tl

    def _junc_scores(self, h, f, obs, rows):
        """JUNCTION candidate scores [f_k, open_k] . q_j(h) (f includes the constant 1), for the given rows only."""
        jl = f.new_zeros(f.shape[:-1])
        idx = rows.nonzero(as_tuple=True)
        if idx[0].numel():
            jf = torch.cat([f[idx], obs["junc_open"][idx].float()[..., None]], -1)
            jl[idx] = torch.matmul(jf, self.junc_head(h[idx])[..., None]).squeeze(-1)
            n, K = idx[0].numel(), f.shape[-2]
            self.op_count["target"] += n * (2 * self.junc_head.in_features * self.junc_head.out_features + 2 * K * (self.r + 1))
        return jl

    def _extra_dists(self, h, op):
        """[(dist, weight, width)] of the extra action parts: TUNE steps (op TUNE), tag length (tagging edits)."""
        out = []
        if self.n_tune:
            ls = self.tune_log_std.clamp(*self.z_log_std_range)
            out.append((Normal(torch.tanh(self.tune_head(h)), ls.exp().expand(*h.shape[:-1], self.n_tune)),
                        (op == OP_TUNE).float(), self.n_tune))
        for hd in getattr(self, "tune_cat_heads", ()):                     # spiking HNs: burst, refractory (with TUNE)
            out.append((Categorical(logits=hd(h)), (op == OP_TUNE).float(), 1))
        if self.cons_choices:
            out.append((Categorical(logits=self.cons_head(h)),
                        ((op == OP_SET_W) | (op == OP_EDIT) | (op == OP_TWIN)).float(), 1))
        return out

    @staticmethod
    def _extra_logp(d, x, width):
        return d.log_prob(x).sum(-1) if width > 1 or isinstance(d, Normal) else d.log_prob(x.squeeze(-1).long())

    def _z_ops(self, op):
        """Decisions that sample the latent z: EDIT, TWIN; game clonal also DIVIDE (mutation) and CONTEST (probation weight)."""
        ue = (op == OP_EDIT) | (op == OP_TWIN)
        if getattr(self, "clonal", False):
            ue = ue | (op == OP_DIVIDE) | (op == OP_CONTEST)
        return ue

    def _act_latent(self, obs, deterministic=False):
        h, op_d, z_d, b_mean = self._latent_heads(obs)
        op = op_d.probs.argmax(-1) if deterministic else op_d.sample()
        f = self.factors(obs)
        ut, uv = self._uses(op)
        tl = self._scores(h, f, ut | (op == OP_SET_W))
        jl = self._junc_scores(h, f, obs, op == OP_JUNCTION) if self.junc else None
        t_d = self._target_dist(op, tl[..., :3], obs, jl)
        target = t_d.probs.argmax(-1) if deterministic else t_d.sample()
        mb = self.mean_bound
        v_d = self._value_dist(op, target, mb * torch.tanh(tl[..., 3] / mb), self._vmean(h, op, b_mean))
        u0 = v_d.mean if deterministic else v_d.sample()
        z = z_d.mean if deterministic else z_d.sample()
        ue = self._z_ops(op)                                               # TWIN: the same latent edit (+delta / -delta)
        a = f.new_zeros(f.shape[:-1])                                      # per own axon: clip(f_k . z), edit deciders only
        am = ue[..., None] & obs["prune_mask"]
        if "contest_mask" in obs:                                          # CONTEST: the probation slot's value too
            am = am | ((op == OP_CONTEST)[..., None] & obs["contest_mask"])
        e = am.nonzero(as_tuple=True)
        if e[0].numel():
            a[e] = (f[e] * z[e[:-1]]).sum(-1).clamp(-1, 1)
            self.op_count["edit"] += e[0].numel() * (2 * self.r + 1)
        logp = op_d.log_prob(op) + ut * t_d.log_prob(target) + uv * v_d.log_prob(u0) + ue * z_d.log_prob(z).sum(-1)
        parts = [u0[..., None], a, z]
        for d, w, width in self._extra_dists(h, op):
            if isinstance(d, Normal):
                x = d.mean if deterministic else d.sample()
            else:
                x = (d.probs.argmax(-1) if deterministic else d.sample()).float()[..., None]
            logp = logp + w * self._extra_logp(d, x, width)
            parts.append(x)
        return op, target, torch.cat(parts, -1), logp, self.values(obs, h)

    def _act_latent_fast(self, obs):
        """_act_latent with the same distributions, sampling the target slot only for the deciders whose op uses one
        (SET_W / PRUNE / CUT); the others get target 0, which nothing reads (their logp term is weighted 0, as in
        _act_latent). Fewer random draws: a different random stream, the same policy."""
        h, op_d, z_d, b_mean = self._latent_heads(obs)
        op = op_d.sample()
        f = self.factors(obs)
        ut, uv = self._uses(op)
        rows = ut | (op == OP_SET_W)
        tl = self._scores(h, f, rows)
        n = op.shape[0]
        target = torch.zeros(n, dtype=torch.long, device=op.device)
        lpt = f.new_zeros(n)
        idx = rows.nonzero().squeeze(1)
        if idx.numel():
            o = op[idx]
            sub = {k: obs[k][idx] for k in ("set_mask", "prune_mask", "cut_mask")}
            t_d = self._target_dist(o, tl[idx][..., :3], sub)
            t = t_d.sample()
            target[idx], lpt[idx] = t, t_d.log_prob(t)
        mb = self.mean_bound
        v_d = self._value_dist(op, target, mb * torch.tanh(tl[..., 3] / mb), self._vmean(h, op, b_mean))
        u0 = v_d.sample()
        z = z_d.sample()
        ue = self._z_ops(op)
        a = f.new_zeros(f.shape[:-1])
        e = (ue[..., None] & obs["prune_mask"]).nonzero(as_tuple=True)
        if e[0].numel():
            a[e] = (f[e] * z[e[:-1]]).sum(-1).clamp(-1, 1)
            self.op_count["edit"] += e[0].numel() * (2 * self.r + 1)
        logp = op_d.log_prob(op) + ut * lpt + uv * v_d.log_prob(u0) + ue * z_d.log_prob(z).sum(-1)
        return op, target, torch.cat([u0[..., None], a, z], -1), logp, self.values(obs, h)

    def _evaluate_latent(self, obs, op, target, u):
        h, op_d, z_d, b_mean = self._latent_heads(obs)
        ut, uv = self._uses(op)
        if (ut | (op == OP_SET_W)).any():
            f = self.factors(obs)
            tl = self._scores(h, f, ut | (op == OP_SET_W))
            jl = self._junc_scores(h, f, obs, op == OP_JUNCTION) if self.junc else None
        else:
            tl = h.new_zeros(*obs["set_mask"].shape, 4)
            jl = h.new_zeros(*obs["set_mask"].shape) if self.junc else None
        t_d = self._target_dist(op, tl[..., :3], obs, jl)
        mb = self.mean_bound
        v_d = self._value_dist(op, target, mb * torch.tanh(tl[..., 3] / mb), self._vmean(h, op, b_mean))
        ne = getattr(self, "n_extra", 0)
        L = u.shape[-1]
        z = u[..., L - ne - self.r:L - ne]
        ue = self._z_ops(op).float()
        ut, uv = ut.float(), uv.float()
        logp = op_d.log_prob(op) + ut * t_d.log_prob(target) + uv * v_d.log_prob(u[..., 0]) + ue * z_d.log_prob(z).sum(-1)
        ent = op_d.entropy() + ut * t_d.entropy() + uv * v_d.entropy() + ue * z_d.entropy().sum(-1)
        c = L - ne
        for d, w, width in (self._extra_dists(h, op) if ne else []):
            x = u[..., c:c + width]
            c += width
            logp = logp + w * self._extra_logp(d, x, width)
            e = d.entropy()
            ent = ent + w * (e.sum(-1) if e.dim() > w.dim() else e)
        return logp, ent, self.values(obs, h)

    # ------------------------------------------------------------------ policy consolidation (--policy-anchor)
    def _dists(self, obs, op, target):
        """The policy's distributions at the taken discrete actions: [(dist, weight)], weight (...,) or (...,K)."""
        if self.latent:
            h, op_d, z_d, b_mean = self._latent_heads(obs)
            ut, uv = self._uses(op)
            rows = ut | (op == OP_SET_W)
            f = self.factors(obs) if rows.any() else None
            tl = self._scores(h, f, rows) if rows.any() else h.new_zeros(*obs["set_mask"].shape, 4)
            jl = None
            if self.junc:
                jl = self._junc_scores(h, f, obs, op == OP_JUNCTION) if f is not None else h.new_zeros(*obs["set_mask"].shape)
            t_d = self._target_dist(op, tl[..., :3], obs, jl)
            mb = self.mean_bound
            v_d = self._value_dist(op, target, mb * torch.tanh(tl[..., 3] / mb), self._vmean(h, op, b_mean))
            ue = self._z_ops(op).float()
            out = [(op_d, None), (t_d, ut.float()), (v_d, uv.float()), (z_d, ue[..., None])]
            for d, w, width in (self._extra_dists(h, op) if getattr(self, "n_extra", 0) else []):
                out.append((d, w[..., None] if isinstance(d, Normal) else w))
            return out
        h, op_d, tl, w_mean, b_mean = self._actor(obs)
        t_d = self._target_dist(op, tl, obs)
        v_d = self._value_dist(op, target, w_mean, self._vmean(h, op, b_mean))
        e_d = self._edit_dist(w_mean)
        ut, uv = (x.float() for x in self._uses(op))
        ue = ((op == OP_EDIT)[..., None] & obs["prune_mask"]).float()
        return [(op_d, None), (t_d, ut), (v_d, uv), (e_d, ue)]

    def kl_from(self, slow, obs, op, target):
        """KL(pi_slow || pi) per sample, summed over the decision's parts (op; target, value and edit given the
        taken op and target). slow: a LocalActorCritic of the same design (no gradient through it)."""
        with torch.no_grad():
            ds = slow._dists(obs, op, target)
        dp = self._dists(obs, op, target)
        kl = 0.0
        for (a, w), (b, _) in zip(ds, dp):
            k = kl_divergence(a, b)
            if w is not None:
                k = k * w
            if k.dim() > op.dim():
                k = k.sum(-1)
            kl = kl + k
        return kl
