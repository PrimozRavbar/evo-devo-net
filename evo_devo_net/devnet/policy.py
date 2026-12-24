"""Shared policy for G1: local obs -> tanh hidden -> heads {op, slot, amount, count}.
Sampling uses counter-based uniforms (genome.policy.hash_uniform) keyed by (episode seed, step,
HN id), so all candidates on the same seed share randomness (common random numbers)."""
import numpy as np

from evo_devo_net.genome.policy import hash_uniform

OPS = ("NOOP", "DIVIDE", "WIRE", "CUT", "EDIT_W", "SET_BIAS", "SET_LEAK", "DIE")
N_OPS = len(OPS)
NOOP, DIVIDE, WIRE, CUT, EDIT_W, SET_BIAS, SET_LEAK, DIE = range(N_OPS)
AMT_NOISE = 0.3                       # fixed exploration noise of the amount head


SYN_FEAT = 7                          # w, corr, lag-1 corr, src mean, src sd, src fo/FI, is_u
SYN_KEY = 1 << 40                     # hash key offset for per-synapse uniforms
DLY_KEY = 1 << 41                     # hash key offset for per-synapse delay-head uniforms
# HN-head ops with the synapse head (EDIT_W / CUT are decided per synapse instead)
SYN_HN_OPS = np.array([NOOP, DIVIDE, WIRE, SET_BIAS, SET_LEAK, DIE])


class Spec:
    def __init__(self, obs_dim, n_slots, hidden=16, syn=False, syn_hidden=4, syn_feat=SYN_FEAT,
                 delay=False):
        self.obs_dim, self.hidden, self.syn = obs_dim, hidden, bool(syn)
        self.delay = bool(delay)
        assert syn or not delay, "--delay needs --syn-head"
        self.n_slots = 0 if syn else n_slots                 # syn head: no slot logits
        self.n_ops = len(SYN_HN_OPS) if syn else N_OPS
        self.n_out = self.n_ops + self.n_slots + 2           # op logits, slot logits, amount, count
        self.shapes = [(obs_dim, hidden), (hidden,), (hidden, self.n_out), (self.n_out,)]
        self.n_u = self.n_ops + self.n_slots + 2             # uniforms per decision
        self.flops = (2 * (obs_dim * hidden + hidden * self.n_out) + 2 * hidden + self.n_out
                      + 3 * (self.n_ops + self.n_slots) + 30 + 12 * self.n_u)
        self.syn_hn_flops = self.syn_flops = 0
        if self.syn:                     # synapse module: tanh(h@Vh + feat@Vf + c1) -> 3 outputs
            sh = syn_hidden              # (dw z, edit logit, cut logit); keep logit fixed at 0
            self.syn_feat = syn_feat
            no = 5 if self.delay else 3  # + (d-1 logit, d+1 logit); d keep logit fixed at 0
            self.shapes += [(hidden, sh), (syn_feat, sh), (sh,), (sh, no), (no,)]
            self.syn_hn_flops = 2 * hidden * sh + sh          # h@Vh + c1, once per calling HN
            # per synapse: feat@Vf, add, tanh, out layer, 4 uniforms, gumbel/logistic, argmax, dw
            self.syn_flops = 2 * syn_feat * sh + sh + 2 * sh + 2 * sh * 3 + 3 + 12 * 4 + 12 + 10
            if self.delay:               # 2 more outputs, 3 uniforms, gumbel, argmax, d update
                self.syn_flops += 2 * sh * 2 + 2 + 12 * 3 + 12 + 4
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
        u = hash_uniform(ep_seed, t, ids, self.n_u)
        g = -np.log(-np.log(u[:, :no + self.n_slots]))
        v = z[:, :no] + g[:, :no]
        if op_mask is not None:
            v = np.where(op_mask[SYN_HN_OPS] if self.syn else op_mask, v, -np.inf)
        op = np.argmax(v, 1)
        if self.syn:
            op = SYN_HN_OPS[op]
            slot = np.zeros(len(ids), np.int64)
        else:
            slot = np.argmax(z[:, no:no + self.n_slots] + g[:, no:], 1)
        nrm = np.sqrt(-2 * np.log(u[:, -2])) * np.cos(2 * np.pi * u[:, -1])
        amt = np.tanh(z[:, -2] + AMT_NOISE * nrm)
        cnt = np.tanh(z[:, -1])
        if return_h:
            return op, slot, amt, cnt, h
        return op, slot, amt, cnt

    def syn_hproj(self, theta, h):
        """Shared per-HN part of the synapse module's first layer: h @ Vh + c1."""
        Vh, _, c1 = self.unpack(theta)[4:7]
        return h @ Vh + c1

    def syn_act(self, theta, hp, feat, ep_seed, t, keys, cut_ok):
        """hp (m, syn_hidden): owning HN's syn_hproj row per synapse; feat (m, SYN_FEAT) local
        synapse features; keys (m,) unique per (HN id, slot). Returns dz (m,) in (-1,1) and
        action (m,): 0 keep (no change), 1 edit (w += DW*dz), 2 cut (only where cut_ok)."""
        _, Vf, _, V2, c2 = self.unpack(theta)[4:]
        z = np.tanh(hp + feat @ Vf) @ V2 + c2
        u = hash_uniform(ep_seed, t, SYN_KEY + np.asarray(keys), 4)
        g = -np.log(-np.log(u[:, :3]))
        v = np.stack([g[:, 0], z[:, 1] + g[:, 1], np.where(cut_ok, z[:, 2] + g[:, 2], -np.inf)], 1)
        act = np.argmax(v, 1)
        nz = 0.5513 * np.log(u[:, 3] / (1 - u[:, 3]))       # logistic noise, unit sd
        dz = np.tanh(z[:, 0] + AMT_NOISE * nz)
        if self.delay:               # delay head: d -1 / keep / +1, own CRN stream
            ud = hash_uniform(ep_seed, t, DLY_KEY + np.asarray(keys), 3)
            gd = -np.log(-np.log(ud))
            vd = np.stack([z[:, 3] + gd[:, 0], gd[:, 1], z[:, 4] + gd[:, 2]], 1)
            return dz, act, np.argmax(vd, 1) - 1
        return dz, act
