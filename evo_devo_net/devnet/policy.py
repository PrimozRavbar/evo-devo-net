"""Shared policy for G1: local obs -> tanh hidden -> heads {op, slot, amount, count}.
Sampling uses counter-based uniforms (genome.policy.hash_uniform) keyed by (episode seed, step,
HN id), so all candidates on the same seed share randomness (common random numbers)."""
import numpy as np

from evo_devo_net.genome.policy import hash_uniform

OPS = ("NOOP", "DIVIDE", "WIRE", "CUT", "EDIT_W", "SET_BIAS", "SET_LEAK", "DIE")
N_OPS = len(OPS)
NOOP, DIVIDE, WIRE, CUT, EDIT_W, SET_BIAS, SET_LEAK, DIE = range(N_OPS)
AMT_NOISE = 0.3                       # fixed exploration noise of the amount head


def hash_uniform16(seed, t, ids, n):
    """Cheap CRN uniforms: one hash_uniform mix (53 bits) per 3 draws, each draw a disjoint
    16-bit chunk -> (k + 0.5) / 65536 in (0, 1). Pure function of (seed, t, id, draw) like
    hash_uniform. Cost: 12 flops per hash + 3 per draw (shift, mask, scale)."""
    nh = (n + 2) // 3
    u = hash_uniform(seed, t, ids, nh)
    k = ((u * (1 << 53)) - 0.5).astype(np.uint64)            # the 53 hash bits
    parts = [((k >> np.uint64(16 * j)) & np.uint64(0xFFFF)).astype(np.float64) for j in range(3)]
    out = np.stack(parts, 2).reshape(len(ids), 3 * nh)[:, :n]
    return (out + 0.5) / 65536.0


def hash_cost(n, cheap):
    return 12 * ((n + 2) // 3) + 3 * n if cheap else 12 * n


SYN_FEAT = 7                          # w, corr, lag-1 corr, src mean, src sd, src fo/FI, is_u
SYN_KEY = 1 << 40                     # hash key offset for per-synapse uniforms
DLY_KEY = 1 << 41                     # hash key offset for per-synapse delay-head uniforms
# HN-head ops with the synapse head (EDIT_W / CUT are decided per synapse instead)
SYN_HN_OPS = np.array([NOOP, DIVIDE, WIRE, SET_BIAS, SET_LEAK, DIE])
EDIT_SYN = N_OPS                      # --gate: HN op that runs the synapse head (id 8)
GATE_HN_OPS = np.array([NOOP, DIVIDE, WIRE, SET_BIAS, SET_LEAK, DIE, EDIT_SYN])
GATE_FEAT = 6                         # mean, sd, lag-1, input corr, budget room, age
GATE_KEY = 1 << 42                    # hash key offset for gate uniforms
TYPE_KEY = 1 << 44                    # hash key offset for WIRE type-bit uniforms (--gate-syn)
TYPE_IN_KEY = 1 << 45                 # hash key offset for input-synapse type flips (--in-gate)


class Spec:
    def __init__(self, obs_dim, n_slots, hidden=16, syn=False, syn_hidden=4, syn_feat=SYN_FEAT,
                 delay=False, cheap_hash=False, gate=False, stf=False, gsyn=False, ingate=False):
        self.obs_dim, self.hidden, self.syn = obs_dim, hidden, bool(syn)
        self.delay = bool(delay)
        self.cheap = bool(cheap_hash)
        self.gate = bool(gate)
        self.stf = bool(stf)
        self.gsyn = bool(gsyn)                               # + WIRE type logit (drive / gate)
        self.ingate = bool(ingate)                           # + syn-head type-flip logit (input)
        assert not ingate or (syn and gsyn and not delay and not stf), "--in-gate: syn, gsyn"
        assert syn or not stf, "--stf needs --syn-head"
        assert not (stf and delay), "--stf and --delay are exclusive"
        assert syn or not gate, "--gate needs --syn-head"
        self.hu = hash_uniform16 if self.cheap else hash_uniform
        assert syn or not delay, "--delay needs --syn-head"
        self.n_slots = 0 if syn else n_slots                 # syn head: no slot logits
        self.hn_ops = GATE_HN_OPS if self.gate else SYN_HN_OPS
        self.n_ops = len(self.hn_ops) if syn else N_OPS
        self.n_out = self.n_ops + self.n_slots + 2 + int(self.gsyn)  # op, slot, amount, count[, type]
        self.shapes = [(obs_dim, hidden), (hidden,), (hidden, self.n_out), (self.n_out,)]
        self.n_u = self.n_ops + self.n_slots + 2             # uniforms per decision
        self.flops = (2 * (obs_dim * hidden + hidden * self.n_out) + 2 * hidden + self.n_out
                      + 3 * (self.n_ops + self.n_slots) + 30 + hash_cost(self.n_u, self.cheap)
                      + (hash_cost(1, self.cheap) + 6 if self.gsyn else 0))
        self.syn_hn_flops = self.syn_flops = 0
        if self.syn:                     # synapse module: tanh(h@Vh + feat@Vf + c1) -> 3 outputs
            sh = syn_hidden              # (dw z, edit logit, cut logit); keep logit fixed at 0
            self.syn_feat = syn_feat
            no = 5 if (self.delay or self.stf) else 3  # + (d-1, d+1 logits) or (U, tau_f logits)
            no += int(self.ingate)                     # + type-flip logit (input synapses)
            self.shapes += [(hidden, sh), (syn_feat, sh), (sh,), (sh, no), (no,)]
            self.syn_hn_flops = 2 * hidden * sh + sh          # h@Vh + c1, once per calling HN
            # per synapse: feat@Vf, add, tanh, out layer, 4 uniforms, gumbel/logistic, argmax, dw
            self.syn_flops = 2 * syn_feat * sh + sh + 2 * sh + 2 * sh * 3 + 3 + hash_cost(4, self.cheap) + 12 + 10
            if self.delay:               # 2 more outputs, 3 uniforms, gumbel, argmax, d update
                self.syn_flops += 2 * sh * 2 + 2 + hash_cost(3, self.cheap) + 12 + 4
            if self.stf:                 # 2 more outputs, 2 sigmoids, tau scale
                self.syn_flops += 2 * sh * 2 + 2 + 8 + 2
            if self.ingate:              # 1 more output, 1 uniform, sigmoid, compare (all rows)
                self.syn_flops += 2 * sh + 1 + hash_cost(1, self.cheap) + 4 + 1
        self.gate_flops = 0
        if self.gate:                    # gate: sigmoid(f @ g + g0) vs one CRN uniform
            self.shapes += [(GATE_FEAT,), (1,)]
            self.gate_flops = 2 * GATE_FEAT + 1 + 4 + hash_cost(1, self.cheap) + 1
        self.P = sum(int(np.prod(s)) for s in self.shapes)

    def init(self, seed):
        rng = np.random.default_rng([seed, 999])
        return np.concatenate([rng.standard_normal(s).ravel() / np.sqrt(s[0]) if len(s) == 2
                               else np.zeros(s) for s in self.shapes])

    def unpack(self, theta):
        out, k = [], 0
        for s in self.shapes:
            n = int(np.prod(s))
            out.append(theta[k:k + n].reshape(s))
            k += n
        return out

    def act(self, theta, obs, ep_seed, t, ids, op_mask=None, return_h=False):
        """obs (n, obs_dim) -> op (n,), slot (n,), amount (n,) in (-1,1), count (n,) in (-1,1).
        op_mask: bool (N_OPS,) over the global op ids. With syn: slot is always 0 (unused)."""
        W1, b1, W2, b2 = self.unpack(theta)[:4]
        h = np.tanh(obs @ W1 + b1)
        z = h @ W2 + b2
        no = self.n_ops
        u = self.hu(ep_seed, t, ids, self.n_u)
        g = -np.log(-np.log(u[:, :no + self.n_slots]))
        v = z[:, :no] + g[:, :no]
        if op_mask is not None:
            if self.syn:             # EDIT_SYN allowed iff EDIT_W is allowed by the mask
                m = np.append(op_mask, op_mask[EDIT_W])[self.hn_ops]
            else:
                m = op_mask
            v = np.where(m, v, -np.inf)
        op = np.argmax(v, 1)
        if self.syn:
            op = self.hn_ops[op]
            slot = np.zeros(len(ids), np.int64)
        else:
            slot = np.argmax(z[:, no:no + self.n_slots] + g[:, no:], 1)
        nrm = np.sqrt(-2 * np.log(u[:, -2])) * np.cos(2 * np.pi * u[:, -1])
        ia = no + self.n_slots
        amt = np.tanh(z[:, ia] + AMT_NOISE * nrm)
        cnt = np.tanh(z[:, ia + 1])
        if self.gsyn:                # WIRE type bit: gating with prob sigmoid(type logit)
            ut = self.hu(ep_seed, t, TYPE_KEY + np.asarray(ids), 1)[:, 0]
            self.last_type = (ut < 1 / (1 + np.exp(-z[:, ia + 2]))).astype(np.int64)
        if return_h:
            return op, slot, amt, cnt, h
        return op, slot, amt, cnt

    def gate_fire(self, theta, f, ep_seed, t, ids):
        """f (n, GATE_FEAT) lazy local features -> bool (n,): Bernoulli(sigmoid(f @ g + g0))."""
        g, g0 = self.unpack(theta)[-2:]
        p = 1.0 / (1.0 + np.exp(-(f @ g + g0[0])))
        u = self.hu(ep_seed, t, GATE_KEY + np.asarray(ids), 1)[:, 0]
        return u < p

    def syn_hproj(self, theta, h):
        """Shared per-HN part of the synapse module's first layer: h @ Vh + c1."""
        Vh, _, c1 = self.unpack(theta)[4:7]
        return h @ Vh + c1

    def syn_act(self, theta, hp, feat, ep_seed, t, keys, cut_ok):
        """hp (m, syn_hidden): owning HN's syn_hproj row per synapse; feat (m, SYN_FEAT) local
        synapse features; keys (m,) unique per (HN id, slot). Returns dz (m,) in (-1,1) and
        action (m,): 0 keep (no change), 1 edit (w += DW*dz), 2 cut (only where cut_ok)."""
        _, Vf, _, V2, c2 = self.unpack(theta)[4:9]
        z = np.tanh(hp + feat @ Vf) @ V2 + c2
        u = self.hu(ep_seed, t, SYN_KEY + np.asarray(keys), 4)
        g = -np.log(-np.log(u[:, :3]))
        v = np.stack([g[:, 0], z[:, 1] + g[:, 1], np.where(cut_ok, z[:, 2] + g[:, 2], -np.inf)], 1)
        act = np.argmax(v, 1)
        nz = 0.5513 * np.log(u[:, 3] / (1 - u[:, 3]))       # logistic noise, unit sd
        dz = np.tanh(z[:, 0] + AMT_NOISE * nz)
        if self.delay:               # delay head: d -1 / keep / +1, own CRN stream
            ud = self.hu(ep_seed, t, DLY_KEY + np.asarray(keys), 3)
            gd = -np.log(-np.log(ud))
            vd = np.stack([z[:, 3] + gd[:, 0], gd[:, 1], z[:, 4] + gd[:, 2]], 1)
            return dz, act, np.argmax(vd, 1) - 1
        if self.stf:                 # facilitation params in (0, 1): U, and tau_f fraction
            return dz, act, 1 / (1 + np.exp(-z[:, 3])), 1 / (1 + np.exp(-z[:, 4]))
        if self.ingate:              # type flip with prob sigmoid(flip logit), own CRN stream
            uf = self.hu(ep_seed, t, TYPE_IN_KEY + np.asarray(keys), 1)[:, 0]
            return dz, act, uf < 1 / (1 + np.exp(-z[:, 3]))
        return dz, act
