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
TAG_KEY = 1 << 46                     # --mi: per-synapse uniforms of the WIRE branch-tag draw
TFLIP_KEY = 1 << 47                   # --mi: per-synapse uniforms of the syn-head tag flip
MI_TAG_B0 = -4.0                      # --mi init: tag logits (WIRE tag B, flip) bias -> strongly A
MI_G_MAX = 2.0                        # --mi: g = MI_G_MAX * tanh(z_g) in [-2, 2] (fixed range)
OFFER_KEY = 1 << 48                   # --offer: per-candidate accept uniforms
OFFER_FEAT = 5                        # --offer candidate features: cov, fan-out, dist bucket, is_u, dopamine
OFFER_ACC_B0 = -2.0                   # --offer init: accept-logit bias (p ~ 0.12 at start)
OFFER_INIT_SEED = 4848                # --offer init: fixed seed of the appended head weights
INTERVALS = (1, 2, 4, 8, 16)          # --look: calls until the next look / draw
LOOK_INIT_SEED = 4849                 # --look init: fixed seed of the m output's weights
TC_TAG_KEY = 1 << 49                  # --twocomp: per-synapse uniforms of the WIRE c-tag draw
TC_FLIP_KEY = 1 << 50                 # --twocomp: per-synapse uniforms of the syn-head tag flip
TC_TAG_B0 = -0.5                      # --twocomp init: tag logits (WIRE c-tag, flip) bias; p = max(0, tanh(z)) = 0
TC_R0 = 0.05                          # --twocomp: r at z_r = 0 (newborn r)
TC_R_DEC = 1.0                        # --twocomp: r = TC_R0 * 10**(TC_R_DEC tanh(z_r)) in [0.005, 0.5] (fixed)


def tc_prob(z):
    """--twocomp tag probability (WIRE c-tag, flip): max(0, tanh(z)); exactly 0 for z <= 0."""
    return np.maximum(0.0, np.tanh(z))


def tc_rate(z):
    """--twocomp slow-trace rate r = TC_R0 * 10**(TC_R_DEC tanh(z)) in [0.005, 0.5]; z = 0 -> 0.05."""
    return TC_R0 * 10.0 ** (TC_R_DEC * np.tanh(z))


def interval_idx(z):
    """--look: index into INTERVALS, 5 equal bins of tanh(z); z = 0 -> 2 (4 calls)."""
    return np.minimum((2.5 * (np.tanh(z) + 1)).astype(np.int64), len(INTERVALS) - 1)


class Spec:
    def __init__(self, obs_dim, n_slots, hidden=16, syn=False, syn_hidden=4, syn_feat=SYN_FEAT,
                 delay=False, cheap_hash=False, gate=False, stf=False, gsyn=False, ingate=False,
                 mi=False, offer=False, twocomp=False, offer_feat=OFFER_FEAT, look=False, offer_range=False):
        self.obs_dim, self.hidden, self.syn = obs_dim, hidden, bool(syn)
        self.delay = bool(delay)
        self.cheap = bool(cheap_hash)
        self.gate = bool(gate)
        self.stf = bool(stf)
        self.gsyn = bool(gsyn)                               # + WIRE type logit (drive / gate)
        self.ingate = bool(ingate)                           # + syn-head type-flip logit (input)
        self.mi = bool(mi)                                   # --mi: branch tags A/B + per-HN g
        self.offer = bool(offer)                             # --offer: synapse-offer head
        self.offer_feat = offer_feat                         # features per candidate (--offer-tk: 6)
        self.tc = bool(twocomp)                              # --twocomp: slow trace c, per-synapse tags
        assert not twocomp or (syn and not mi and not offer and not delay and not stf), \
            "--twocomp: syn, no mi/offer/delay/stf"
        assert not offer or (syn and not mi and not delay and not stf), "--offer: syn, no mi/delay/stf"
        assert not mi or (syn and not delay and not stf), "--mi needs --syn-head, no delay/stf"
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
        self.gate_idx = len(self.shapes) - 2
        self.P_base = sum(int(np.prod(s)) for s in self.shapes)
        self.mi_idx = len(self.shapes)
        if self.mi:
            # APPENDED blocks (every non-mi param keeps its index): HN head (hidden, 2) + (2,) ->
            # [WIRE tag-B logit, z_g]; syn head: tag feature row (sh,), flip output (sh, 1) + (1,).
            sh = syn_hidden
            self.shapes += [(hidden, 2), (2,), (sh,), (sh, 1), (1,)]
            # HN head: 2 outputs (2*hidden + 1 each), tag sigmoid 4, g = 2 tanh 6 (every call)
            self.flops += 2 * (2 * hidden + 1) + 4 + 6
            # per synapse: tag feature into hidden (2 sh), flip output (2 sh + 1), 1 uniform,
            # sigmoid 4, compare 1 (all rows, like --in-gate)
            self.syn_flops += 2 * sh + 2 * sh + 1 + hash_cost(1, self.cheap) + 4 + 1
        if self.tc:
            # APPENDED blocks (every old param keeps its index), same layout as --mi: HN head
            # (hidden, 2) + (2,) -> [WIRE c-tag logit, z_r]; syn head: tag feature row (sh,), flip
            # output (sh, 1) + (1,).
            sh = syn_hidden
            self.shapes += [(hidden, 2), (2,), (sh,), (sh, 1), (1,)]
            # HN head: 2 outputs (2*hidden + 1 each), tag p = max(0, tanh) 6, r = 0.05*10^tanh 16
            self.flops += 2 * (2 * hidden + 1) + 6 + 16
            # per synapse: tag feature into hidden (2 sh), flip output (2 sh + 1), 1 uniform,
            # max(0, tanh) 6, compare 1 (all rows)
            self.syn_flops += 2 * sh + 2 * sh + 1 + hash_cost(1, self.cheap) + 6 + 1
        self.offer_flops = 0
        if self.offer:
            # APPENDED blocks (every old param keeps its index): Vo (offer_feat, sh), Vout (sh, 2),
            # bout (2,) -> [accept logit, initial weight]; first layer shares hp = h @ Vh + c1.
            sh = syn_hidden
            self.shapes += [(offer_feat, sh), (sh, 2), (2,)]
            # per candidate: feat@Vo 2F sh, + hp sh, tanh 2 sh, out 2 sh 2 + 2, sigmoid 4,
            # 1 uniform, compare 1, clip 2
            self.offer_flops = (2 * offer_feat * sh + sh + 2 * sh + 2 * sh * 2 + 2 + 4
                                + hash_cost(1, self.cheap) + 1 + 2)
        self.look, self.n_look = bool(look), 0
        if self.look:
            # APPENDED after the --offer blocks: synapse head: m feature row (sh,), outputs [z_m, z_interval] (sh, 2) +
            # (2,); HN head: draw-interval output (hidden, 1) + (1,).
            assert offer and syn, "--look: syn, offer"
            sh, k = syn_hidden, len(self.shapes)
            self.shapes += [(sh,), (sh, 2), (2,), (hidden, 1), (1,)]
            self.n_look = sum(int(np.prod(s)) for s in self.shapes[k:])
            # per look: m into hidden 2 sh, 2 outputs 2 (2 sh + 1), tanh of m 1, interval bin 5
            self.syn_flops += 2 * sh + 2 * (2 * sh + 1) + 1 + 5
            self.flops += 2 * hidden + 1 + 5                # per HN call: 1 output, interval bin
        self.rg = int(offer_range)                           # --offer-range: APPENDED last: HN-head output z (hidden, 1) + (1,); 2: + 5 kind logits
        self.n_rg = {0: 0, 1: 1, 2: 6}[self.rg]
        if self.rg:
            assert offer and syn, "--offer-range: syn, offer"
            self.shapes += [(hidden, self.n_rg), (self.n_rg,)]  # charged per draw (devnet/reach.py)
        self.P = sum(int(np.prod(s)) for s in self.shapes)
        n_rg = (hidden + 1) * self.n_rg
        self.older = {self.P - n_rg, self.P - n_rg - self.n_look} - {self.P}      # P of the game without --offer-range / --look
        self.n_mi = self.P - self.P_base                     # appended params (--mi / --offer / --twocomp)

    def mi_init(self):
        """Declared init of the appended --mi params (fresh init and warm-start mapping): all
        weights 0 (so g = 0 exactly and tags do not depend on h at start); tag-B logit bias and
        flip logit bias MI_TAG_B0 (strongly toward A); z_g bias 0."""
        if not self.mi:
            return np.zeros(0)
        h, sh = self.hidden, self.shapes[self.mi_idx + 2][0]
        return np.concatenate([np.zeros(2 * h), [MI_TAG_B0, 0.0], np.zeros(sh), np.zeros(sh),
                               [MI_TAG_B0]])

    def offer_init(self):
        """Declared init of the appended --offer params (fresh init and warm-start mapping): Vo, Vout
        ~ N(0,1)/sqrt(fan_in) from the fixed seed OFFER_INIT_SEED; accept bias OFFER_ACC_B0, weight
        bias 0."""
        if not self.offer:
            return np.zeros(0)
        sh = self.shapes[self.mi_idx][1]
        rng = np.random.default_rng([OFFER_INIT_SEED])
        F = self.offer_feat
        return np.concatenate([rng.standard_normal((F, sh)).ravel() / np.sqrt(F),
                               rng.standard_normal((sh, 2)).ravel() / np.sqrt(sh), [OFFER_ACC_B0, 0.0]])

    def tc_init(self):
        """Declared init of the appended --twocomp params (fresh init and warm-start mapping): all
        weights 0; WIRE c-tag bias and flip bias TC_TAG_B0 < 0, so p = max(0, tanh(z)) = 0 exactly
        (no c-tag at start, whatever the uniform); z_r bias 0 -> r = TC_R0."""
        if not self.tc:
            return np.zeros(0)
        h, sh = self.hidden, self.shapes[self.mi_idx + 2][0]
        return np.concatenate([np.zeros(2 * h), [TC_TAG_B0, 0.0], np.zeros(sh), np.zeros(sh),
                               [TC_TAG_B0]])

    def ext_init(self):
        if self.tc:
            return self.tc_init()
        return self.mi_init() if self.mi else np.concatenate([self.offer_init(), self.tail_init()])

    def look_init(self):
        """Declared init of the appended --look params (fresh init and warm start from a theta without --look): m output
        weights N(0,1)/sqrt(sh) from the fixed seed LOOK_INIT_SEED, everything else 0: m is written but not used yet, and
        every interval is 4 until the ES moves it."""
        if not self.look:
            return np.zeros(0)
        sh = self.shapes[self.mi_idx][1]
        out = np.zeros((sh, 2))
        out[:, 0] = np.random.default_rng([LOOK_INIT_SEED]).standard_normal(sh) / np.sqrt(sh)
        return np.concatenate([np.zeros(sh), out.ravel(), np.zeros(2 + self.hidden + 1)])

    def tail_init(self):
        """Declared init of what --look and then --offer-range append (--offer-range: all 0, so the fixed draw)."""
        return np.concatenate([self.look_init(), np.zeros((self.hidden + 1) * self.n_rg)])

    def range_z(self, theta, h):
        """--offer-range: z (n,) of the HNs with hidden rows h."""
        W, b = self.unpack(theta)[-2:]
        return h @ W[:, 0] + b[0]

    def kind_p(self, theta, h):
        """--offer-range 2: shares (n, 5) of the candidate kinds near, far, global, friend, input (softmax)."""
        W, b = self.unpack(theta)[-2:]
        z = h @ W[:, 1:] + b[1:]
        e = np.exp(z - z.max(1, keepdims=True))
        return e / e.sum(1, keepdims=True)

    def look_draw(self, theta, h):
        """--look: interval index (n,) until the HN draws candidates again."""
        W, b = self.unpack(theta)[self.mi_idx + 6:self.mi_idx + 8]
        return interval_idx(h @ W[:, 0] + b[0])

    def map_theta(self, th):
        """Warm-start mapping (declared): a theta of the same game without --mi (size P_base) ->
        this spec: every old param keeps its index, the --mi params are appended with mi_init().
        Any other size is refused."""
        th = np.asarray(th, np.float64).ravel()
        if th.size == self.P:
            return th
        if self.rg == 2 and th.size == self.P - 5 * (self.hidden + 1):      # --offer-range 1: z kept, kind logits 0 (equal shares)
            k, w, b = th.size - self.hidden - 1, np.zeros((self.hidden, 6)), np.zeros(6)
            w[:, 0], b[0] = th[k:-1], th[-1]
            return np.concatenate([th[:k], w.ravel(), b])
        if th.size in self.older:
            return np.concatenate([th, self.tail_init()[th.size - self.P:]])
        if (self.mi or self.offer or self.tc) and th.size == self.P_base:
            return np.concatenate([th, self.ext_init()])
        raise ValueError(f"theta P {th.size} != spec P {self.P}"
                         + (f" (or P_base {self.P_base})" if (self.mi or self.offer or self.tc) else ""))

    def init(self, seed):
        rng = np.random.default_rng([seed, 999])
        base = np.concatenate([rng.standard_normal(s).ravel() / np.sqrt(s[0]) if len(s) == 2
                               else np.zeros(s) for s in self.shapes[:self.mi_idx]])
        return np.concatenate([base, self.ext_init()])

    def unpack(self, theta):
        sp = self.__dict__.get("_spans")
        if sp is None or len(sp) != len(self.shapes):       # computed once: the shapes are fixed after __init__
            k = np.cumsum([0] + [int(np.prod(s)) for s in self.shapes]).tolist()
            sp = self._spans = list(zip(k[:-1], k[1:], self.shapes))
        return [theta[a:b].reshape(s) for a, b, s in sp]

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
        if self.mi:                  # WIRE tag-B prob (drawn per new synapse) and g (SET_BIAS)
            Wm, bm = self.unpack(theta)[self.mi_idx:self.mi_idx + 2]
            zm = h @ Wm + bm
            self.last_tagp = 1 / (1 + np.exp(-zm[:, 0]))
            self.last_g = np.clip(MI_G_MAX * np.tanh(zm[:, 1]), -MI_G_MAX, MI_G_MAX)
        if self.tc:                  # WIRE c-tag prob (drawn per new synapse) and r (SET_BIAS)
            Wm, bm = self.unpack(theta)[self.mi_idx:self.mi_idx + 2]
            zm = h @ Wm + bm
            self.last_tagp = tc_prob(zm[:, 0])
            self.last_r = tc_rate(zm[:, 1])
        if return_h:
            return op, slot, amt, cnt, h
        return op, slot, amt, cnt

    def gate_fire(self, theta, f, ep_seed, t, ids):
        """f (n, GATE_FEAT) lazy local features -> bool (n,): Bernoulli(sigmoid(f @ g + g0))."""
        g, g0 = self.unpack(theta)[self.gate_idx:self.gate_idx + 2]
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
        if self.mi or self.tc:       # last feature column = own tag (appended Vf row)
            vt, Vt2, ct2 = self.unpack(theta)[self.mi_idx + 2:self.mi_idx + 5]
            hid = np.tanh(hp + feat[:, :-1] @ Vf + feat[:, -1:] * vt)
            zt = hid @ Vt2[:, 0] + ct2[0]
            if self.tc:              # flip prob max(0, tanh(zt)), own CRN stream
                ut = self.hu(ep_seed, t, TC_FLIP_KEY + np.asarray(keys), 1)[:, 0]
                self.last_tflip = ut < tc_prob(zt)
            else:
                ut = self.hu(ep_seed, t, TFLIP_KEY + np.asarray(keys), 1)[:, 0]
                self.last_tflip = ut < 1 / (1 + np.exp(-zt))
            z = hid @ V2 + c2
        elif self.look:              # last feature column = own m; outputs [z_m, z_interval]
            vm, Vl, bl = self.unpack(theta)[self.mi_idx + 3:self.mi_idx + 6]
            hid = np.tanh(hp + feat[:, :-1] @ Vf + feat[:, -1:] * vm)
            z, zl = hid @ V2 + c2, hid @ Vl + bl
            self.last_m, self.last_iv = np.tanh(zl[:, 0]), interval_idx(zl[:, 1])
        else:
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

    def offer_act(self, theta, hp, feat, ep_seed, t, keys, wmax):
        """--offer: hp (m, syn_hidden) owner's syn_hproj per candidate, feat (m, OFFER_FEAT) local
        candidate features, keys (m,) unique per (HN id, candidate). Returns accept (m,) bool =
        uniform < sigmoid(z_acc) (CRN stream OFFER_KEY) and initial weight clip(z_w, +-wmax)."""
        Vo, Vout, bo = self.unpack(theta)[self.mi_idx:self.mi_idx + 3]
        z = np.tanh(hp + feat @ Vo) @ Vout + bo
        u = self.hu(ep_seed, t, OFFER_KEY + np.asarray(keys), 1)[:, 0]
        return u < 1 / (1 + np.exp(-z[:, 0])), np.clip(z[:, 1], -wmax, wmax)
