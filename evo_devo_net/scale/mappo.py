"""MAPPO for phase 2: shared local actor-critic, two reward components, stored agent sample.

Rewards per growth step (potential-based):  G (food score minus fees that leave the system), the same
for every agent, and own_i (market credit minus fees paid plus fees received). Each component has its
own value head and GAE; the advantages are mixed in food units, then normalized once (joint_norm):
    A_i = norm(alpha * A_G + (1 - alpha) * A_own,i)
so alpha (learned per env on food) sets how much the agents' own profit and fees weigh.
Every agent acts at every step; per env the body agents and random hidden agents fill store_agents
for the update (each agent's update uses its own advantage).
"""
from __future__ import annotations

import math
import time

import torch
import torch.nn as nn

from .config import ScaleConfig
from .env import N_OPS, OP_NOOP, ScaleEnv
from .model import LocalActorCritic

def make_env(cfg, n_envs, device, seed=0):
    if cfg.world == "cheetah":
        from .cheetah import CheetahEnv
        return CheetahEnv(cfg, n_envs, device, seed=seed)
    return ScaleEnv(cfg, n_envs, device, seed=seed)


AGENT_KEYS = ("own", "cand", "op_mask", "set_mask", "prune_mask", "cut_mask")
ENV_KEYS = ("pooled", "glob")


def gae(rewards, values, gamma, lam, boot=None):
    """boot: the value after the last step (a life that goes on), else 0."""
    T = rewards.shape[0]
    adv, last = torch.zeros_like(rewards), torch.zeros_like(rewards[0])
    for t in reversed(range(T)):
        next_v = values[t + 1] if t + 1 < T else (boot if boot is not None else torch.zeros_like(values[0]))
        last = rewards[t] + gamma * next_v - values[t] + gamma * lam * last
        adv[t] = last
    return adv, adv + values


def _norm(x):
    if x.numel() < 2:                                                      # one sample: no spread (std would be nan)
        return x - x.mean()
    return (x - x.mean()) / (x.std() + 1e-8)


class AlphaLearner(nn.Module):
    """Learned selfishness: each env draws alpha = sigmoid(z), z ~ N(mu, sigma). The policy sees alpha;
    mu and log sigma follow REINFORCE on the envs' G (food), never on the agents' own rewards. A net that
    lives on across rollouts is scored by its change in G over the rollout, not its inherited level."""

    def __init__(self, alpha0: float, sigma0: float):
        super().__init__()
        a = min(max(alpha0, 1e-3), 1 - 1e-3)
        self.mu = nn.Parameter(torch.tensor(math.log(a / (1 - a))))
        self.log_sigma = nn.Parameter(torch.tensor(math.log(sigma0)))

    def sample(self, n: int, device):
        with torch.no_grad():
            z = self.mu + self.log_sigma.exp() * torch.randn(n, device=device)
        return z, torch.sigmoid(z)

    def loss(self, z, G):
        adv = (G - G.mean()) / (G.std() + 1e-8)
        logp = torch.distributions.Normal(self.mu, self.log_sigma.exp()).log_prob(z)
        return -(adv * logp).mean()


class ScaleMAPPO:
    def __init__(self, cfg: ScaleConfig, device: torch.device):
        self.cfg, self.device = cfg, device
        self.env = make_env(cfg.env, cfg.ppo.n_envs, device, seed=cfg.seed)
        clonal = getattr(self.env, "clonal", False) or getattr(self.env, "tgame", False)   # trophic: DIVIDE uses z too
        if clonal:                                                        # factors + target full, own e: latent_r = 7
            if cfg.model.edit_head != "latent":
                raise ValueError("game clonal: needs --edit-head latent (DIVIDE / CONTEST values come from the latent z)")
            cfg.model.latent_r = len(self.env.fac_idx) + 1
        self.model = LocalActorCritic(self.env.own_dim, self.env.cand_dim, self.env.glob_dim, cfg.model,
                                      fac_idx=getattr(self.env, "fac_idx", None),
                                      n_ops=getattr(self.env, "n_ops", N_OPS), junc=getattr(self.env, "junc", False),
                                      n_tune=3 if getattr(self.env, "osc", False) or getattr(self.env, "spike", False) else 0,
                                      cons_choices=len(getattr(self.env, "cons_lens", ())), clonal=clonal,
                                      tune_cats=getattr(self.env, "tune_cats", ())).to(device)
        if getattr(self.env, "twins", False) and not self.model.latent:
            raise ValueError("game twins: needs --edit-head latent (TWIN's +-delta is the latent edit)")
        self.opt = torch.optim.Adam(self.model.parameters(), lr=cfg.ppo.lr, eps=1e-5)
        self.alpha = AlphaLearner(cfg.env.alpha, cfg.ppo.alpha_sigma).to(device)
        self.alpha_opt = torch.optim.Adam(self.alpha.parameters(), lr=cfg.ppo.alpha_lr)
        self.iteration = 0
        self.agent_keys = AGENT_KEYS + tuple(getattr(self.env, "extra_agent_keys", ()))   # (colonies: + police_mask)
        if getattr(self.env, "lgame", False):                             # ledger: event-rate cap needs the policy's MACs
            self.env.led_pmacs = self.policy_flops() / 2

    def ramp(self, it: int) -> float:
        p = self.cfg.ppo
        if it <= p.fee_start:
            return 0.0
        return min(1.0, (it - p.fee_start) / max(1, p.fee_full - p.fee_start))

    def fee_now(self, it: int) -> float:
        return self.cfg.ppo.axon_fee * self.ramp(it)

    def _agent_obs(self, obs, N):
        """Per-agent view: environment-level keys broadcast over agents."""
        o = {k: obs[k] for k in self.agent_keys}
        for k in ENV_KEYS:
            o[k] = obs[k][:, None].expand(-1, N, -1)
        return o

    def _act(self, ao, awake, keep):
        """The policy runs only for the awake agents and the stored ones (event-driven decisions); the
        rest no-op. Returns full (B,N) tensors (logp and values 0 where the policy did not run)."""
        if awake is None:
            return self.model.act(ao)
        B, N = awake.shape
        sel = awake.clone()
        sel[torch.arange(B, device=awake.device)[:, None], keep] = True
        bi, ai = sel.nonzero(as_tuple=True)
        sub = {k: v[bi, ai] for k, v in ao.items()}
        op_s, tg_s, u_s, lp_s, v_s = self.model.act(sub)
        op = torch.full((B, N), OP_NOOP, dtype=op_s.dtype, device=awake.device)
        target = torch.zeros((B, N), dtype=tg_s.dtype, device=awake.device)
        u = torch.zeros((B, N, *u_s.shape[1:]), dtype=u_s.dtype, device=awake.device)
        logp = torch.zeros((B, N), dtype=lp_s.dtype, device=awake.device)
        values = torch.zeros((B, N, v_s.shape[-1]), dtype=v_s.dtype, device=awake.device)
        op[bi, ai], target[bi, ai], u[bi, ai], logp[bi, ai], values[bi, ai] = op_s, tg_s, u_s, lp_s, v_s
        self._n_awake = self._n_awake + awake.float().mean().item()
        return op, target, u, logp, values

    @torch.no_grad()
    def play(self, deterministic: bool = False, layout_seed: int | None = None):
        env = self.env
        obs = env.reset(layout_seed=layout_seed)
        for _ in range(env.T):
            op, target, u, _, _ = self.model.act(self._agent_obs(obs, env.N), deterministic)
            obs, *_ = env.step(op, target, self.model.decode(u, env.cfg.w_max))
        return env

    def rollout(self):
        env, dev = self.env, self.device
        B, N, T = env.B, env.N, env.T
        Sa = min(self.cfg.ppo.store_agents, N)
        prio = torch.rand(B, N, device=dev)
        if self.cfg.ppo.store_body:                                       # body agents first: they are few
            prio[:, : env.S + env.M] += 1.0                                   # but the circuit runs through them
        keep = prio.argsort(-1, descending=True)[:, :Sa]                  # stored agents (B,Sa)
        bi = torch.arange(B, device=dev)[:, None]
        sequential = env.cfg.actors_per_step > 0                          # store this step's actors
        if self.cfg.ppo.learn_alpha:
            z, env.alpha = self.alpha.sample(B, dev)
        else:
            z, env.alpha = None, torch.full((B,), self.cfg.env.alpha, device=dev)
        obs = env.reset()
        cont = (getattr(env, "age", None) or 0) > 0 and getattr(self, "_prev_G", None) is not None
        buf = {k: [] for k in self.agent_keys + ENV_KEYS + ("op", "target", "u", "logp", "values", "rG", "rown", "alpha")}
        ops = torch.zeros(getattr(env, "n_ops", N_OPS), device=dev)
        self._n_awake = 0.0
        with torch.no_grad():
            for _ in range(T):
                ao = self._agent_obs(obs, N)
                if sequential:
                    keep = env.actor_idx
                op, target, u, logp, values = self._act(ao, obs.get("awake"), keep)
                for k in self.agent_keys + ENV_KEYS:
                    buf[k].append(ao[k][bi, keep])
                for k, v in (("op", op), ("target", target), ("u", u), ("logp", logp), ("values", values)):
                    buf[k].append(v[bi, keep])
                ops += torch.bincount(op.flatten(), minlength=ops.shape[0]).float()
                obs, rG, rown, done, info = env.step(op, target, self.model.decode(u, env.cfg.w_max))
                buf["rG"].append(rG[:, None].expand(B, keep.shape[1]))
                buf["rown"].append(rown[bi, keep])
                buf["alpha"].append(env.alpha[:, None].expand(B, keep.shape[1]))
        batch = {k: torch.stack(v) for k, v in buf.items()}               # (T,B,Sa,...)
        if getattr(env, "life_goes_on", lambda: False)():                 # continuous life: bootstrap the chunk's end
            ao = self._agent_obs(obs, N)
            sub = {k: v[bi, keep].reshape(-1, *v.shape[2:]) for k, v in ao.items()}
            with torch.no_grad():
                h = self.model.trunk(sub["own"])
                batch["boot"] = self.model.values(sub, h).reshape(B, keep.shape[1], 2)
        if z is not None:                                                 # selfishness follows food:
            # a net that lives on is judged by its improvement while this alpha was in force,
            # not by the level it inherited from earlier rollouts
            score = info["G"] - self._prev_G if cont else info["G"]
            self.alpha_opt.zero_grad()
            self.alpha.loss(z, score).backward()
            self.alpha_opt.step()
        self._prev_G = info["G"].detach().clone()
        return batch, self._stats(info, ops, T)

    def _stats(self, info, ops, T):
        env = self.env
        N = env.N
        outdeg, _ = env.degrees()
        S = env.S
        stats = {
            "G": info["G"].mean().item(), "score": info["score"].mean().item(),
            "ret": info["ret"].mean().item() if "ret" in info else 0.0,
            "u_rms": info["u_rms"].mean().item() if "u_rms" in info else 0.0,
            "found": info["found"].mean().item(), "cost": info["cost"].mean().item(),
            "axons": outdeg.float().mean().item(),
            "active": (outdeg > 0).float().mean().item(),
            "credit_motor": env.credit[:, env.out_slice].sum(-1).mean().item(),
            "credit_sensor": env.credit[:, :S].sum(-1).mean().item(),
            "credit_hidden": env.credit[:, S + env.M :].sum(-1).mean().item(),
            "fee": (env.price[:, env.S:].mean() * env.price_cap).item() if env.cfg.fee_mode == "price" else env.cfg.axon_fee,
            "alpha": torch.sigmoid(self.alpha.mu).item() if self.cfg.ppo.learn_alpha else self.cfg.env.alpha,
            "alpha_sigma": self.alpha.log_sigma.exp().item() if self.cfg.ppo.learn_alpha else 0.0,
            "cuts": env.blocked.float().sum((1, 2)).mean().item(),
            "awake": self._n_awake / T if env.cfg.wake_bg > 0 else 1.0,
            "alive": env.alive.float().mean().item() if hasattr(env, "alive") else 1.0,
            "eta": env.eta[:, env.S:].mean().item() if hasattr(env, "eta") else 0.0,
            "births": getattr(env, "births", 0), "deaths": getattr(env, "deaths", 0),
            "ops": (ops / ops.sum()).tolist(),
        }
        for k in ("ret_fwd", "ret_bwd", "ret_f15", "ret_b15", "csc_switches"):   # task csc
            if k in info:
                stats[k] = float(info[k])
        if getattr(env, "twins", False):                                  # twins game: pairs now, twin births, apoptoses
            stats["pairs"] = (env.tw_sib >= 0).sum().item() / 2 / env.B
            stats["tw_births"], stats["apoptoses"] = env.twin_births, env.apoptoses
        if getattr(env, "cons", False) and getattr(env, "tag_start", None) is not None:   # tagging and capture
            stats["tagged"] = env.tag_list.numel() / max(env.E.sum().item(), 1)
            stats["tags"], stats["captures"], stats["reverts"] = env.n_tags, env.n_captures, env.n_reverts
        if hasattr(env, "game_stats"):                                    # castes / colonies
            stats.update(env.game_stats())
        M = env.M
        to_m = (env.nbr >= S) & (env.nbr < S + M)                         # axons whose target is a motor
        aw = (env.W * env.E).abs()
        stats["b_motor"] = env.bias[:, S:S + M].abs().mean().item()
        stats["b_hidden"] = env.bias[:, S + M:].abs().mean().item()
        stats["w_to_motor"] = (aw * to_m).sum((1, 2)).mean().item() / M     # summed |w| into each motor
        stats["zcorr"] = getattr(env, "zcorr", 0.0)
        if getattr(env, "vp", False):                                     # value port: explained variance (diagnostic)
            stats.update({k: env.vp_ev.get(k, float("nan")) for k in ("ev_v", "ev_lin", "ev_port", "vp_std")})
        stats["w_mean"] = (aw.sum() / env.E.sum().clamp(min=1)).item()
        return stats

    # ------------------------------------------------------------- sampled awake decisions (ppo_sample > 0)
    def rollout_sampled(self):
        """Event-driven rollout: the policy runs only for awake agents; a uniform reservoir of at most
        ppo_sample of their decisions (algorithm R, exact) is kept for the update. Advantages are per
        agent over its own decisions (semi-MDP GAE: rewards between an agent's decisions are summed,
        discounted, until its next decision), so asleep agents (forced NOOP) cost no training compute."""
        env, dev, p = self.env, self.device, self.cfg.ppo
        B, N, T, M = env.B, env.N, env.T, p.ppo_sample
        env.rows_obs = True                                                # observe() builds masks for the deciders only
        try:
            return self._rollout_sampled(env, dev, p, B, N, T, M)
        finally:
            env.rows_obs = False

    def _rollout_sampled(self, env, dev, p, B, N, T, M):
        if self.cfg.ppo.learn_alpha:
            z, env.alpha = self.alpha.sample(B, dev)
        else:
            z, env.alpha = None, torch.full((B,), self.cfg.env.alpha, device=dev)
        obs = env.reset()
        cont = (getattr(env, "age", None) or 0) > 0 and getattr(self, "_prev_G", None) is not None
        res, seen = None, 0
        dec_mask = torch.zeros(T, B, N, dtype=torch.bool, device=dev)
        Vd = torch.zeros(T, B, N, 2, device=dev)
        rGs, rowns, envs_pg = [], [], []
        ops = torch.zeros(getattr(env, "n_ops", N_OPS), device=dev)
        self._n_awake, n_dec, t_pol = 0.0, 0, 0.0
        self.model.fast_act = getattr(env, "_fast_ok", lambda: False)()   # (policy: target drawn only where used)
        fast_dec = self.model.latent and not getattr(self.model, "n_extra", 0) and getattr(env, "_fast_apply_ok", lambda: False)()
        with torch.no_grad():
            for t in range(T):
                awake = obs.get("awake")
                if awake is None:
                    awake = torch.ones(B, N, dtype=torch.bool, device=dev)
                t0 = time.perf_counter()
                bi, ai = awake.nonzero(as_tuple=True)
                n = bi.shape[0]
                rk = obs.get("row_keys", ())                               # (masks built for the deciders' rows only)
                if rk:
                    assert obs["dec_rows"][0].shape == bi.shape
                sub = {k: (obs[k] if k in rk else obs[k][bi, ai]) for k in self.agent_keys if k != "cand" and k in obs}
                if hasattr(env, "decider_extra"):                          # lazy per-candidate masks of the deciders (junctions)
                    sub.update(env.decider_extra(bi, ai))
                if self.model.latent and env.cfg.lazy_cand:                # the latent head reads 4 factors per slot only
                    sub["cand"] = env.fac_obs(bi, ai)
                else:
                    sub["cand"] = env.cand_obs(bi, ai) if env.cfg.lazy_cand else obs["cand"][bi, ai]
                sub["pooled"], sub["glob"] = obs["pooled"][bi], obs["glob"][bi]
                if n > 0:
                    op_s, tg_s, u_s, lp_s, v_s = self.model.act(sub)
                else:                                                      # nobody awake (small nets): all NOOP
                    m_ = self.model
                    uw = 1 + env.K + (m_.r + getattr(m_, "n_extra", 0) if m_.latent else 0)
                    op_s, tg_s = (torch.zeros(0, dtype=torch.long, device=dev) for _ in range(2))
                    u_s, lp_s, v_s = torch.zeros(0, uw, device=dev), torch.zeros(0, device=dev), torch.zeros(0, 2, device=dev)
                t_pol += time.perf_counter() - t0
                op = torch.full((B, N), OP_NOOP, dtype=op_s.dtype, device=dev)
                target = torch.zeros((B, N), dtype=tg_s.dtype, device=dev)
                op[bi, ai], target[bi, ai] = op_s, tg_s
                if not fast_dec:
                    u = torch.zeros((B, N, *u_s.shape[1:]), dtype=u_s.dtype, device=dev)
                    u[bi, ai] = u_s
                dec_mask[t, bi, ai] = True
                Vd[t, bi, ai] = v_s
                self._n_awake += awake.float().mean().item()
                n_dec += n
                # reservoir (algorithm R): decision number c is kept with prob M/(c+1), replacing a random slot
                c = seen + torch.arange(n, device=dev)
                j = torch.where(c < M, c, (torch.rand(n, device=dev) * (c + 1).float()).long())
                acc = (j < M).nonzero().squeeze(1)
                seen += n
                if acc.numel():
                    slot = j[acc]
                    last = torch.full((M,), -1, dtype=torch.long, device=dev).scatter_reduce(0, slot, acc, "amax")
                    win = acc[last[slot] == acc]                           # duplicates in one batch: the later wins
                    slot = j[win]
                    rec = {**{k: v[win] for k, v in sub.items() if k not in ("pooled", "glob")},
                           "op": op_s[win], "target": tg_s[win], "u": u_s[win], "logp": lp_s[win],
                           "t": torch.full_like(win, t), "b": bi[win], "i": ai[win]}
                    if res is None:
                        res = {k: torch.zeros((M, *v.shape[1:]), dtype=v.dtype, device=dev) for k, v in rec.items()}
                    for k, v in rec.items():
                        res[k][slot] = v
                envs_pg.append((obs["pooled"], obs["glob"]))
                ops += torch.bincount(op.flatten(), minlength=ops.shape[0]).float()
                if fast_dec:                                               # (the same values, written for the deciders only)
                    value = self._fast_decode(bi, ai, u_s, B, N, env.cfg.w_max)
                    obs, rG, rown, done, info = env.step(op, target, value)
                    value[bi, ai] = 0.0                                    # (kept buffer: back to zero)
                else:
                    obs, rG, rown, done, info = env.step(op, target, self.model.decode(u, env.cfg.w_max))
                rGs.append(rG), rowns.append(rown)
            boot = torch.zeros(B, N, 2, device=dev)
            if getattr(env, "life_goes_on", lambda: False)():              # continuous life: the critic at the chunk's end
                ao = {"own": obs["own"], "pooled": obs["pooled"][:, None].expand(-1, N, -1),
                      "glob": obs["glob"][:, None].expand(-1, N, -1)}
                boot = self.model.values(ao, self.model.trunk(ao["own"]))
        # semi-MDP GAE per agent, backwards over time (dense O(T B N), no network passes)
        gam, lam = p.gamma, p.gae_lambda
        nextV, nextA = boot, torch.zeros(B, N, 2, device=dev)
        accR = torch.zeros(B, N, 2, device=dev)
        accD, accL = torch.ones(B, N, device=dev), torch.ones(B, N, device=dev)
        Ad = torch.zeros(T, B, N, 2, device=dev)
        for t in reversed(range(T)):
            r_t = torch.stack([rGs[t][:, None].expand(B, N), rowns[t]], -1)
            accR, accD, accL = r_t + gam * accR, gam * accD, gam * lam * accL
            m = dec_mask[t][..., None]
            A = accR + accD[..., None] * nextV - Vd[t] + accL[..., None] * nextA
            Ad[t] = torch.where(m, A, 0.0)
            nextV, nextA = torch.where(m, Vd[t], nextV), torch.where(m, A, nextA)
            accR = torch.where(m, 0.0, accR)
            accD, accL = torch.where(m[..., 0], 1.0, accD), torch.where(m[..., 0], 1.0, accL)
        ns = min(seen, M)
        if res is None:                                                    # no decision this iteration (small nets): no update
            self._prev_G = info["G"].detach().clone()
            self._t_policy, self._n_dec, self._n_train = t_pol, n_dec, 0
            return None, self._stats(info, ops, T)
        batch = {k: v[:ns] for k, v in res.items()}
        tt, bb, ii = batch.pop("t"), batch.pop("b"), batch.pop("i")
        adv2 = Ad[tt, bb, ii]
        batch["ret"] = adv2 + Vd[tt, bb, ii]
        batch["pooled"] = torch.stack([pg[0] for pg in envs_pg])[tt, bb]
        batch["glob"] = torch.stack([pg[1] for pg in envs_pg])[tt, bb]
        alpha = env.alpha[bb]
        if p.joint_norm:
            batch["adv"] = _norm(alpha * adv2[:, 0] + (1 - alpha) * adv2[:, 1])
        else:
            batch["adv"] = alpha * _norm(adv2[:, 0]) + (1 - alpha) * _norm(adv2[:, 1])
        if z is not None:
            score = info["G"] - self._prev_G if cont else info["G"]
            self.alpha_opt.zero_grad()
            self.alpha.loss(z, score).backward()
            self.alpha_opt.step()
        self._prev_G = info["G"].detach().clone()
        self._t_policy, self._n_dec, self._n_train = t_pol, n_dec, ns
        return batch, self._stats(info, ops, T)

    def _fast_decode(self, bi, ai, u_s, B, N, w_max):
        """model.decode of the scattered actions (latent head, no extras), built in kept buffers: column 0 is decoded
        over the same strided (B, N, 1) view as decode() reads (tanh), the per-axon values only for the deciders' rows
        (the rest stay 0, as decode of the zero rows gives). The caller zeroes the deciders' rows after the step."""
        uw = u_s.shape[1]
        kk = uw - self.model.r
        ub, vb = getattr(self, "_ubuf", None), getattr(self, "_vbuf", None)
        if ub is None or ub.shape != (B, N, uw):
            ub = self._ubuf = torch.zeros(B, N, uw)
        if vb is None or vb.shape != (B, N, kk):
            vb = self._vbuf = torch.zeros(B, N, kk)
        c0 = ub[..., :1]
        c0.zero_()
        c0[bi, ai] = u_s[:, :1]
        vb[..., :1] = w_max * torch.tanh(c0)
        vb[bi, ai, 1:] = w_max * u_s[:, 1:kk]
        return vb

    def update_flat(self, flat):
        """PPO on a flat batch of decisions (from rollout_sampled)."""
        if flat is None:                                                   # nothing to train on: same log keys, zeros
            self._ppo_samples, self._ppo_epochs_run = 0, 0
            return {k: 0.0 for k in getattr(self, "_log_keys", ())} | {"epochs_run": 0}
        out = self._ppo_epochs(flat)
        self._log_keys = tuple(out)
        return out

    def policy_flops(self) -> float:
        """Analytic flops of one decision (multiply-adds count 2): trunk, heads, per-candidate part, critic."""
        m, K = self.model, self.env.K
        lin = lambda mod: sum(2 * l.in_features * l.out_features for l in mod.modules() if isinstance(l, nn.Linear))
        f = lin(m.trunk) + lin(m.op_head) + lin(m.bias_head) + lin(m.ctx) + lin(m.critic)
        if hasattr(m, "role_head"):                                        # games castes / colonies
            f += lin(m.role_head)
        for k in ("tune_head", "cons_head"):                               # osc TUNE; consolidate-choose (junc_head: per use)
            if hasattr(m, k):
                f += lin(getattr(m, k))
        if m.latent:                                                       # z head; per-axon expansion and candidate scores
            return float(f + lin(m.mu_head))                               # are counted per use (model.op_count)
        if m.linear:
            f += lin(m.P_head) + 2 * K * m.cand_dim * 4
        else:
            f += lin(m.cand_ctx) + K * (lin(m.cand_in) + lin(m.cand_out))
        return float(f)

    def update(self, batch):
        p = self.cfg.ppo
        alpha = batch["alpha"]                                            # per-env alpha (T,B,Sa)
        vals = batch["values"]
        # sequential actors: every stored sample is a different agent's single edit, paid at once
        gamma = 0.0 if self.cfg.env.actors_per_step > 0 else p.gamma
        boot = batch.pop("boot", None)
        advG, retG = gae(batch["rG"], vals[..., 0], gamma, p.gae_lambda, None if boot is None else boot[..., 0])
        advO, retO = gae(batch["rown"], vals[..., 1], gamma, p.gae_lambda, None if boot is None else boot[..., 1])
        if p.joint_norm:                                                  # one scale (food): alpha sets the balance,
            adv = _norm(alpha * advG + (1 - alpha) * advO)                # and a small fee stays small
        else:
            adv = alpha * _norm(advG) + (1 - alpha) * _norm(advO)
        ret = torch.stack([retG, retO], -1)
        flat = {k: v.reshape(-1, *v.shape[3:]) for k, v in batch.items()}
        flat["adv"], flat["ret"] = adv.reshape(-1), ret.reshape(-1, 2)
        flat.pop("alpha")
        return self._ppo_epochs(flat)

    def _ppo_epochs(self, flat):
        """PPO epochs on a flat batch. Optional: beta * KL(pi_slow || pi) (policy consolidation, pi_slow an EMA
        of the policy, --policy-anchor), and an early stop of the epochs once a minibatch's approx KL(old, new)
        exceeds --target-kl. Logs both KLs and the epochs run."""
        p = self.cfg.ppo
        n = flat["adv"].shape[0]
        mb = max(1, n // p.minibatches)
        logs = {"pi_loss": 0.0, "v_loss": 0.0, "entropy": 0.0, "clipfrac": 0.0, "approx_kl": 0.0}
        anchor = p.policy_anchor > 0
        if anchor:
            if getattr(self, "slow", None) is None:                        # pi_slow starts as the current policy
                import copy
                self.slow = copy.deepcopy(self.model)
                for q in self.slow.parameters():
                    q.requires_grad_(False)
            logs["anchor_kl"] = 0.0
        count, ep_run, stop, n_proc = 0, 0, False, 0
        for _ in range(p.epochs):
            perm = torch.randperm(n, device=self.device)
            ep_run += 1
            for s in range(0, n, mb):
                idx = perm[s : s + mb]
                obs = {k: flat[k][idx] for k in self.agent_keys + ENV_KEYS}
                logp, ent, v = self.model.evaluate(obs, flat["op"][idx], flat["target"][idx], flat["u"][idx])
                lr_ = logp - flat["logp"][idx]
                ratio = lr_.exp()
                a = flat["adv"][idx]
                pi_loss = -torch.min(ratio * a, ratio.clamp(1 - p.clip, 1 + p.clip) * a).mean()
                v_loss = (v - flat["ret"][idx]).pow(2).mean()
                ent = ent.mean()
                loss = pi_loss + p.value_coef * v_loss - p.entropy_coef * ent
                if anchor:                                                 # stay near the slow policy (on this batch)
                    akl = self.model.kl_from(self.slow, obs, flat["op"][idx], flat["target"][idx]).mean()
                    loss = loss + p.policy_anchor * akl
                    logs["anchor_kl"] += akl.item()
                self.opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), p.max_grad_norm)
                self.opt.step()
                with torch.no_grad():
                    kl_old = ((ratio - 1) - lr_).mean().item()             # approx KL(old, new) (k3 estimator)
                logs["pi_loss"] += pi_loss.item()
                logs["v_loss"] += v_loss.item()
                logs["entropy"] += ent.item()
                logs["clipfrac"] += ((ratio - 1).abs() > p.clip).float().mean().item()
                logs["approx_kl"] += kl_old
                count += 1
                n_proc += idx.numel()
                if p.target_kl > 0 and kl_old > p.target_kl:
                    stop = True
                    break
            if stop:
                break
        if anchor:                                                         # pi_slow <- (1 - tau) pi_slow + tau pi
            with torch.no_grad():
                for qs, qm in zip(self.slow.parameters(), self.model.parameters()):
                    qs.mul_(1 - p.anchor_tau).add_(qm, alpha=p.anchor_tau)
        self._ppo_samples, self._ppo_epochs_run = n_proc, ep_run
        out = {k: v / max(count, 1) for k, v in logs.items()}
        out["epochs_run"] = ep_run
        return out

    def _cost_breakdown(self, t_ppo, sampled):
        """Per iteration: wall time and analytic op counts of each part, as ratios to the hypernet forward pass."""
        env, p = self.env, self.cfg.ppo
        tm, oc = env.tm, env.op_count
        pf = self.policy_flops()
        n_dec = self._n_dec if sampled else 0
        n_tr = self._n_train if sampled else 0
        wall = {"fwd": tm["fwd"] + 0.5 * tm["fwd_noise"], "hebb": tm["hebb"] + 0.5 * tm["fwd_noise"] + tm["credit"] + tm["corr"] + tm["twins"] + tm["cons"] + tm["games"] + tm["ext"] + tm["clonal"] + tm["ledger"],
                "policy": getattr(self, "_t_policy", 0.0) + tm["obs"], "ppo": t_ppo, "body": tm["body_dop"]}
        ex_act, ex_ppo = getattr(self, "_ex_act", {"edit": 0.0, "target": 0.0}), getattr(self, "_ex_ppo", 0.0)
        n_proc = getattr(self, "_ppo_samples", p.epochs * n_tr) if sampled else 0   # samples trained on (target-kl may stop early)
        ppo_fl = n_proc * 3 * pf + 3 * ex_ppo
        anc = 0.0
        if p.policy_anchor > 0:                                            # pi_slow forward (no backward) + KL terms; EMA of params
            n_par = sum(q.numel() for q in self.model.parameters())
            anc = n_proc * (pf + 10 * (self.model.n_ops + 2 * env.K)) + (4 * n_par if sampled else 0)
        flops = {"fwd": oc["fwd"], "hebb": oc["hebb"] + oc["credit"] + oc["corr"] + oc["twins"] + oc["cons"] + oc["games"] + oc["ext"] + oc["clonal"] + oc["ledger"],
                 "policy": n_dec * pf + oc["cand_obs"] + ex_act["edit"] + ex_act["target"],
                 "ppo": ppo_fl + anc, "body": 0.0}
        if getattr(env, "lgame", False):                                  # ledger: every non-forward op, as one ratio (C6)
            fw = max(flops["fwd"], 1.0)
            out_l = {"or_ledger": oc["ledger"] / fw, "or_dop": oc["dop"] / fw, "tr_ledger": tm["ledger"] / max(tm["fwd"] + 0.5 * tm["fwd_noise"], 1e-9),
                     "or_kill_clone": oc["clonal"] / fw,
                     "or_learn_all": (flops["hebb"] + flops["policy"] + flops["ppo"] + oc["dop"]) / fw}
        else:
            out_l = {}
        out = {"t_fwd": wall["fwd"]}
        for k in ("hebb", "policy", "ppo", "body"):
            out[f"tr_{k}"] = wall[k] / max(wall["fwd"], 1e-9)
            out[f"or_{k}"] = flops[k] / max(flops["fwd"], 1.0)
        out["fl_fwd"] = flops["fwd"]
        if oc.get("fwd_rate", 0) > 0:                                     # spiking HNs: the rate forward at the same wiring
            out["fl_fwd_rate"] = oc["fwd_rate"]
            out["or_learn_rate"] = (flops["hebb"] + flops["policy"] + flops["ppo"]) / oc["fwd_rate"]
            out["or_learn_spk"] = (flops["hebb"] + flops["policy"] + flops["ppo"]) / max(flops["fwd"], 1.0)
            out["or_fwd_rate"] = flops["fwd"] / oc["fwd_rate"]
        out["or_hebb_only"] = oc["hebb"] / max(oc["fwd"], 1.0)
        out["or_credit"] = oc["credit"] / max(oc["fwd"], 1.0)
        out["or_corr"] = oc["corr"] / max(oc["fwd"], 1.0)
        out["or_twins"] = oc["twins"] / max(oc["fwd"], 1.0)                # twins game: gating, pair dopamine sums (O(N)/step)
        out["tr_twins"] = tm["twins"] / max(wall["fwd"], 1e-9)
        out["or_cons"] = oc["cons"] / max(oc["fwd"], 1.0)                  # consolidate: tags, capture, expiry (O(tagged + edits))
        out["tr_cons"] = tm["cons"] / max(wall["fwd"], 1e-9)
        out["or_games"] = oc["games"] / max(oc["fwd"], 1.0)                # castes / colonies: noise, traces, pooling, ops
        out["tr_games"] = tm["games"] / max(wall["fwd"], 1e-9)
        out["or_ext"] = oc["ext"] / max(oc["fwd"], 1.0)                    # junctions / osc / slow obs / tag choice (new rules)
        out["tr_ext"] = tm["ext"] / max(wall["fwd"], 1e-9)
        if getattr(env, "clonal", False) or getattr(env, "tgame", False):  # clonal: contest masks, incumbent pick, resolution, L
            out["or_clonal"] = oc["clonal"] / max(oc["fwd"], 1.0)
            out["tr_clonal"] = tm["clonal"] / max(wall["fwd"], 1e-9)
        out["or_anchor"] = anc / max(flops["fwd"], 1.0)                    # policy anchor: pi_slow forward, KL, EMA (in ppo)
        out["tr_apply"] = tm["apply"] / max(wall["fwd"], 1e-9)
        out["n_dec"], out["n_train"] = n_dec, n_tr
        out["or_edit"] = ex_act["edit"] / max(flops["fwd"], 1.0)           # latent: per-axon clip(f_k . z) of the deciders
        out["or_target"] = ex_act["target"] / max(flops["fwd"], 1.0)
        out["pf_dec"] = pf
        out.update(out_l)
        out["fl_policy_dec"] = flops["policy"] / max(n_dec, 1)             # policy ops per decision (incl. factors, expansion)
        return out

    def train(self, iterations: int | None = None, callback=None):
        iterations = iterations or self.cfg.ppo.iterations
        history = []
        for _ in range(iterations):
            self.iteration += 1
            self.env.cfg.axon_fee = self.fee_now(self.iteration)
            self.env.reset_timing()
            sampled = self.cfg.ppo.ppo_sample > 0
            mo = self.model.op_count
            mo["edit"] = mo["target"] = 0.0
            t0 = time.time()
            batch, stats = self.rollout_sampled() if sampled else self.rollout()
            t1 = time.time()
            self._ex_act = dict(mo)
            mo["edit"] = mo["target"] = 0.0
            logs = self.update_flat(batch) if sampled else self.update(batch)
            t2 = time.time()
            self._ex_ppo = mo["edit"] + mo["target"]
            rec = {"iter": self.iteration, **stats, **logs, "t_rollout": t1 - t0, "t_update": t2 - t1}
            if self.env.cfg.timing:
                rec.update(self._cost_breakdown(t2 - t1, sampled))
                f = max(rec["t_fwd"], 1e-9)                                # untimed rest of the iteration (rollout loop,
                parts = sum(rec[f"tr_{k}"] for k in ("hebb", "policy", "ppo", "body", "apply"))   # GAE, stats): counted too
                rec["tr_other"] = max((t2 - t0) / f - 1.0 - parts, 0.0)
                rec["tr_learn"] = rec["tr_hebb"] + rec["tr_policy"] + rec["tr_ppo"] + rec["tr_apply"] + rec["tr_other"]
            history.append(rec)
            if callback is not None:
                callback(rec)
        return history
