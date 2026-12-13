"""Batched graph-growth environment.

B independent environments, each with N agents (hyper-neurons). Everything is a
torch tensor so the same code runs on CPU or GPU.

Agent index layout (fixed; the policy never sees indices):
    0 .. n_inputs-1                      input agents
    n_inputs .. n_inputs+n_outputs-1     output agent(s)
    rest                                 hidden agents
Positions are re-drawn every episode.

Connections: W[b, i, j] is the weight of the axon i -> j, E[b, i, j] says whether it exists.
Any topology is allowed, cycles and self-loops included.

The grown network computes, for S synchronous steps,
    x_j <- tanh(sum_i W_ij x_i + bias_j)
with input agents clamped to the input bits (+-1). The output is read at step S.
"""
from __future__ import annotations

import itertools

import torch

from .config import EnvConfig

# operations
OP_SET_W, OP_SET_B, OP_PRUNE, OP_NOOP, OP_MOVE = 0, 1, 2, 3, 4
N_OPS = 5

# roles
ROLE_IN, ROLE_HID, ROLE_OUT = 0, 1, 2

OWN_DIM_BASE = 3 + 2 + 4 + 5     # role, pos, (out_deg, in_deg, bias, t), (G, score, D_i, corr, rescorr)
CAND_DIM_BASE = 3 + 3 + 4 + 3 + 3  # dxy+dist, role, conn i<->j, j degrees, is_self, corr_j, rescorr_j
NODE_DIM_BASE = 3 + 2 + 5        # role, pos, (out_deg, in_deg, bias, corr, rescorr)


def make_task(task: str, n_inputs: int, device) -> tuple[torch.Tensor, torch.Tensor]:
    """All input patterns X (P, n_inputs) in {-1,+1} and targets Y (P,) in {-1,+1}."""
    bits = torch.tensor(list(itertools.product([0, 1], repeat=n_inputs)), dtype=torch.float32)
    if task == "copy":
        y = bits[:, 0]
    elif task == "xor":
        y = (bits[:, 0] + bits[:, 1]) % 2
    elif task == "majority3":
        y = (bits[:, :3].sum(1) >= 2).float()
    elif task == "parity3":
        y = bits[:, :3].sum(1) % 2
    else:
        raise ValueError(f"unknown task {task}")
    return (2 * bits - 1).to(device), (2 * y - 1).to(device)


class HyperNeuronEnv:
    def __init__(self, cfg: EnvConfig, n_envs: int, device: torch.device, seed: int = 0):
        assert cfg.n_outputs == 1, "v1 supports a single output agent"
        self.cfg = cfg
        self.B = n_envs
        self.N = cfg.n_agents
        self.device = device
        self.gen = torch.Generator(device=device)
        self.gen.manual_seed(seed)

        self.X, self.Y = make_task(cfg.task, cfg.n_inputs, device)
        self.P = self.X.shape[0]
        M = cfg.n_markers
        gf = int(cfg.grad_features)
        self.own_dim = OWN_DIM_BASE + 2 * self.P + M + gf
        self.cand_dim = CAND_DIM_BASE + self.P + M + gf
        self.node_dim = NODE_DIM_BASE + self.P + M

        role = torch.full((self.N,), ROLE_HID, dtype=torch.long, device=device)
        role[: cfg.n_inputs] = ROLE_IN
        role[cfg.n_inputs : cfg.n_inputs + cfg.n_outputs] = ROLE_OUT
        self.role = role                                   # (N,)
        self.role_oh = torch.nn.functional.one_hot(role, 3).float()
        self.is_input = role == ROLE_IN
        self.out_idx = cfg.n_inputs                        # index of the output agent
        self.eye = torch.eye(self.N, dtype=torch.bool, device=device)
        # keep[k, i] = agent i is kept in ablation k (k = N means nothing removed)
        keep = torch.ones(self.N + 1, self.N, device=device)
        keep[torch.arange(self.N), torch.arange(self.N)] = 0
        self.keep = keep

    # ------------------------------------------------------------------ layout
    def _sample_positions(self, layout_seed: int | None = None) -> torch.Tensor:
        cfg, B, N = self.cfg, self.B, self.N
        g = self.gen
        if layout_seed is not None:
            g = torch.Generator(device=self.device)
            g.manual_seed(layout_seed)
        pos = torch.rand(B, N, 2, generator=g, device=self.device)
        if cfg.role_placement == "strips":
            w = cfg.strip_width
            pos[:, self.is_input, 0] *= w                                  # left strip
            out = self.role == ROLE_OUT
            pos[:, out, 0] = 1 - w + pos[:, out, 0] * w                    # right strip
        elif cfg.role_placement != "random":
            raise ValueError(cfg.role_placement)
        return pos

    def reset(self, layout_seed: int | None = None) -> dict:
        B, N = self.B, self.N
        self.pos = self._sample_positions(layout_seed)
        g = self.gen
        if layout_seed is not None:
            g = torch.Generator(device=self.device)
            g.manual_seed(layout_seed + 1)
        self.markers = torch.randn(B, N, self.cfg.n_markers, generator=g, device=self.device)
        self._update_geometry()
        self.W = torch.zeros(B, N, N, device=self.device)
        self.E = torch.zeros(B, N, N, dtype=torch.bool, device=self.device)
        self.bias = torch.zeros(B, N, device=self.device)
        self.t = 0
        self.phiD = torch.zeros(B, N, device=self.device)                  # potential for sparse-D rewards
        self._evaluate()
        return self.observe()

    def _update_geometry(self):
        diff = self.pos[:, None, :, :] - self.pos[:, :, None, :]           # (B,i,j,2) = pos_j - pos_i
        self.dxy = diff
        self.dist = diff.norm(dim=-1)                                      # (B,N,N)

    # -------------------------------------------------------------- evaluation
    def run_network(self, W: torch.Tensor, bias: torch.Tensor, alive: torch.Tensor | None = None):
        """Run networks. W (M,N,N), bias (M,N), alive (M,N) or None.

        Returns activations after S steps, (M, P, N)."""
        M = W.shape[0]
        S = self.cfg.prop_steps
        n_in = self.cfg.n_inputs
        if alive is None:
            alive = torch.ones(M, self.N, device=W.device)
        x = torch.zeros(M, self.P, self.N, device=W.device)
        clamp = torch.zeros(M, self.P, self.N, device=W.device)
        clamp[:, :, :n_in] = self.X[None] * alive[:, None, :n_in]
        inp = self.is_input[None, None, :]
        alive3 = alive[:, None, :]
        for _ in range(S):
            x = torch.where(inp, clamp, x)
            x = torch.tanh(torch.bmm(x, W) + bias[:, None, :]) * alive3
        x = torch.where(inp, clamp, x)
        return x

    def learn(self, W: torch.Tensor, bias: torch.Tensor, alive: torch.Tensor | None = None):
        """Lifetime learning: gradient descent on existing connections and biases only.

        W (M,N,N) with zeros for absent connections; topology never changes here."""
        cfg = self.cfg
        if cfg.learn_steps <= 0:
            return W, bias
        conn = (W != 0).float()
        bmask = (~self.is_input).float()[None]
        if alive is not None:
            bmask = bmask * alive
        W, bias = W.detach(), bias.detach()
        with torch.enable_grad():
            for _ in range(cfg.learn_steps):
                Wg = W.clone().requires_grad_(True)
                bg = bias.clone().requires_grad_(True)
                out = self.run_network(Wg, bg, alive)[..., self.out_idx]
                loss = (out - self.Y).pow(2).mean(-1).sum()
                gW, gb = torch.autograd.grad(loss, (Wg, bg))
                W = (W - cfg.learn_lr * gW * conn).clamp(-cfg.w_max, cfg.w_max)
                W = W + (W == 0).float() * conn * 1e-6   # a learned weight never vanishes the axon
                bias = (bias - cfg.learn_lr * gb * bmask).clamp(-cfg.w_max, cfg.w_max)
        return W, bias

    def score(self, out: torch.Tensor) -> torch.Tensor:
        """Smooth task score in [-1, 1]: mean_p y_p * out_p (0 for a constant output)."""
        return (out * self.Y).mean(-1)

    def own_cost(self) -> torch.Tensor:
        """(B,N) wiring cost of each agent's incoming and outgoing axons (grown weights)."""
        c = self.cfg.wire_cost * (self.W * self.E).abs() * self.dist
        return c.sum(2) + c.sum(1) - torch.diagonal(c, dim1=1, dim2=2)

    def wiring_cost(self, W: torch.Tensor, dist: torch.Tensor) -> torch.Tensor:
        return self.cfg.wire_cost * (W.abs() * dist).sum((-1, -2))

    def _evaluate(self, exact_D: bool = True):
        """Global objective G and difference rewards D_i for all envs (batched ablations).

        exact_D=False (only matters with lifetime learning): the full network learns, but the
        N ablated networks are evaluated without learning. Their D_i is an estimate for observations."""
        B, N = self.B, self.N
        keep = self.keep                                                   # (N+1, N)
        Wm = self.W * self.E
        if not exact_D and self.cfg.learn_steps > 0:
            return self._evaluate_cheap(Wm)
        Wa = Wm[:, None] * keep[None, :, :, None] * keep[None, :, None, :]  # (B,N+1,N,N)
        ba = self.bias[:, None] * keep[None]
        alive = keep[None].expand(B, -1, -1)
        Wa, ba = self.learn(Wa.reshape(-1, N, N), ba.reshape(-1, N), alive.reshape(-1, N))
        Wa, ba = Wa.reshape(B, N + 1, N, N), ba.reshape(B, N + 1, N)
        self.W_learned, self.bias_learned = Wa[:, N], ba[:, N]
        x = self.run_network(Wa.reshape(-1, N, N), ba.reshape(-1, N), alive.reshape(-1, N))
        x = x.reshape(B, N + 1, self.P, N)
        score = self.score(x[..., self.out_idx])                           # (B,N+1)
        cost = self.wiring_cost(Wa, self.dist[:, None])                    # (B,N+1)
        G_all = score - cost
        self.G = G_all[:, N]                                               # (B,)
        self.task_score = score[:, N]
        self.cost = cost[:, N]
        self.D = self.G[:, None] - G_all[:, :N]                            # (B,N)
        self.acts = x[:, N].transpose(1, 2)                                # (B,N,P)
        out = x[:, N, :, self.out_idx]
        self.accuracy = ((out > 0) == (self.Y > 0)).float().mean(-1)
        if self.cfg.grad_features:
            self._grad_features()

    def _grad_features(self):
        # local error signal: how the task score would change with each weight (existing or
        # potential axon) and each bias, by backprop through the S propagation steps
        with torch.enable_grad():
            Wg = self.W_learned.detach().clone().requires_grad_(True)
            bg = self.bias_learned.detach().clone().requires_grad_(True)
            xg = self.run_network(Wg, bg)
            sc = self.score(xg[..., self.out_idx]).sum()
            gW, gb = torch.autograd.grad(sc, (Wg, bg))
        k = self.cfg.grad_scale
        self.gW, self.gb = torch.tanh(k * gW), torch.tanh(k * gb)

    def _evaluate_cheap(self, Wm: torch.Tensor):
        B, N = self.B, self.N
        # full network with lifetime learning -> G, activations, accuracy
        Wl, bl = self.learn(Wm, self.bias)
        self.W_learned, self.bias_learned = Wl, bl
        x = self.run_network(Wl, bl)                                       # (B,P,N)
        out = x[..., self.out_idx]
        self.task_score = self.score(out)
        self.cost = self.wiring_cost(Wl, self.dist)
        self.G = self.task_score - self.cost
        self.acts = x.transpose(1, 2)
        self.accuracy = ((out > 0) == (self.Y > 0)).float().mean(-1)
        # D_i estimate: ablations of the grown (not learned) network
        keep = self.keep
        Wa = Wm[:, None] * keep[None, :, :, None] * keep[None, :, None, :]
        ba = self.bias[:, None] * keep[None]
        alive = keep[None].expand(B, -1, -1)
        xa = self.run_network(Wa.reshape(-1, N, N), ba.reshape(-1, N), alive.reshape(-1, N))
        xa = xa.reshape(B, N + 1, self.P, N)
        G_all = self.score(xa[..., self.out_idx]) - self.wiring_cost(Wa, self.dist[:, None])
        self.D = G_all[:, N:N + 1] - G_all[:, :N]
        if self.cfg.grad_features:
            self._grad_features()

    # ---------------------------------------------------------- observations
    def masks(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """op_mask (B,N,5), set_mask (B,N,N), prune_mask (B,N,N)."""
        cfg = self.cfg
        out_deg = self.E.sum(2)
        in_deg = self.E.sum(1)
        can_new = (out_deg < cfg.max_out)[:, :, None] & (in_deg < cfg.max_in)[:, None, :]
        set_mask = (self.E | can_new) & ~self.is_input[None, None, :]
        prune_mask = self.E.clone()
        op_mask = torch.stack(
            [
                set_mask.any(-1),
                (~self.is_input)[None].expand(self.B, -1),
                prune_mask.any(-1),
                torch.ones(self.B, self.N, dtype=torch.bool, device=self.device),
                (self.role == ROLE_HID)[None].expand(self.B, -1) & cfg.allow_move,
            ],
            dim=-1,
        )
        return op_mask, set_mask, prune_mask

    def observe(self) -> dict:
        cfg, B, N, P = self.cfg, self.B, self.N, self.P
        out_deg = self.E.sum(2).float() / cfg.max_out
        in_deg = self.E.sum(1).float() / cfg.max_in
        bias = self.bias / cfg.w_max
        tfrac = torch.full((B, N), self.t / cfg.growth_steps, device=self.device)
        role = self.role_oh[None].expand(B, -1, -1)
        y = self.Y[None, None].expand(B, N, P)
        corr = (self.acts * self.Y).mean(-1)                               # (B,N) agent's match to target
        # cascade-correlation style: does my (centered) activity match the network's remaining error?
        resid = self.Y - self.acts[:, self.out_idx]                        # (B,P)
        centered = self.acts - self.acts.mean(-1, keepdim=True)
        rescorr = (centered * resid[:, None, :]).mean(-1)                  # (B,N)
        own = torch.cat(
            [
                role, self.pos,
                torch.stack([out_deg, in_deg, bias, tfrac], -1),
                torch.stack([self.G[:, None].expand(B, N), self.task_score[:, None].expand(B, N), self.D, corr, rescorr], -1),
                self.acts, y, self.markers,
            ] + ([self.gb[..., None]] if cfg.grad_features else []),
            dim=-1,
        )
        Wn = self.W * self.E / cfg.w_max
        full_in = (self.E.sum(1) >= cfg.max_in).float()
        cand = torch.cat(
            [
                self.dxy, self.dist[..., None],
                role[:, None].expand(B, N, N, 3),
                self.E.float()[..., None], Wn[..., None],
                self.E.transpose(1, 2).float()[..., None], Wn.transpose(1, 2)[..., None],
                in_deg[:, None, :, None].expand(B, N, N, 1),
                out_deg[:, None, :, None].expand(B, N, N, 1),
                full_in[:, None, :, None].expand(B, N, N, 1),
                self.eye[None, ..., None].expand(B, N, N, 1).float(),
                corr[:, None, :, None].expand(B, N, N, 1),
                rescorr[:, None, :, None].expand(B, N, N, 1),
                self.acts[:, None].expand(B, N, N, P),
                self.markers[:, None].expand(B, N, N, cfg.n_markers),
            ] + ([self.gW[..., None]] if cfg.grad_features else []),
            dim=-1,
        )
        node = torch.cat([role, self.pos, torch.stack([out_deg, in_deg, bias, corr, rescorr], -1), self.acts, self.markers], -1)
        op_mask, set_mask, prune_mask = self.masks()
        return {
            "own": own, "cand": cand, "node": node, "adj": Wn,
            "glob": torch.stack([self.G, torch.full((B,), self.t / cfg.growth_steps, device=self.device)], -1),
            "op_mask": op_mask, "set_mask": set_mask, "prune_mask": prune_mask,
        }

    # ------------------------------------------------------------------ step
    def step(self, op: torch.Tensor, target: torch.Tensor, value: torch.Tensor,
             move: torch.Tensor | None = None):
        """All agents act at once. op, target (B,N) long; value (B,N) in [-w_max, w_max];
        move (B,N,2) in [-1, 1] (scaled by move_step), used by agents whose op is "move".

        Returns obs, reward_G (B,), reward_D (B,N), done (bool), info."""
        cfg, B, N = self.cfg, self.B, self.N
        G_prev, D_prev = self.G, self.D
        bidx = torch.arange(B, device=self.device)[:, None].expand(B, N)
        aidx = torch.arange(N, device=self.device)[None].expand(B, N)

        # bias
        is_b = op == OP_SET_B
        self.bias = torch.where(is_b, value, self.bias)

        # prune
        is_p = op == OP_PRUNE
        pr = torch.zeros(B, N, N, dtype=torch.bool, device=self.device)
        pr[bidx[is_p], aidx[is_p], target[is_p]] = True
        self.E = self.E & ~pr
        self.W = torch.where(pr, torch.zeros_like(self.W), self.W)

        # set weight: existing connections are updated; new ones compete for free in-slots
        is_s = op == OP_SET_W
        req = torch.zeros(B, N, N, dtype=torch.bool, device=self.device)
        req[bidx[is_s], aidx[is_s], target[is_s]] = True
        val = torch.zeros(B, N, N, device=self.device)
        val[bidx[is_s], aidx[is_s], target[is_s]] = value[is_s]
        new = req & ~self.E
        free_in = (cfg.max_in - self.E.sum(1)).clamp(min=0)               # (B,N) per target
        prio = torch.rand(B, N, generator=self.gen, device=self.device)   # random priority per source
        higher = (prio[:, :, None] < prio[:, None, :])                    # [b,i,i'] i' beats i
        # rank[b,i,j] = number of competing requests to j with higher priority than i
        rank = torch.einsum("bik,bkj->bij", higher.float(), new.float())
        accepted = new & (rank < free_in[:, None, :])
        self.n_rejected = (new & ~accepted).sum().item()
        upd = (req & self.E) | accepted
        self.W = torch.where(upd, val, self.W)
        self.E = self.E | accepted

        # migration
        if move is not None and cfg.allow_move:
            is_m = (op == OP_MOVE)[..., None]
            self.pos = (self.pos + is_m * cfg.move_step * move).clamp(0, 1)
            self._update_geometry()

        self.t += 1
        done = self.t >= cfg.growth_steps
        exact = cfg.dense_D or cfg.learn_steps == 0 or done
        self._evaluate(exact_D=exact)
        if cfg.dense_reward and not (cfg.dense_D or cfg.learn_steps == 0):
            # sparse D: potential = -(own wiring cost) during growth, exact D_i at the end;
            # rewards telescope to the final D_i, and each agent feels its axons' cost at once
            phi = self.D if done else -self.own_cost()
            rG = self.G - G_prev
            rD = phi - self.phiD
            self.phiD = phi
        elif cfg.dense_reward:
            rG = self.G - G_prev
            rD = self.D - D_prev
        else:
            rG = self.G * done
            rD = self.D * done
        info = {"G": self.G, "score": self.task_score, "cost": self.cost, "acc": self.accuracy}
        return self.observe(), rG, rD, done, info
