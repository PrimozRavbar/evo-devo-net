"""Game G2 / B-REV (regime B, lifelong). Leaky tanh HNs on an H x W grid, one shared policy (theta),
ES the only learner. Vectorized over L lives (each life: fresh seed net, fresh arms).

Game rules (fixed):
- Layout: k+1 input HNs (last action one-hot, last reward; clamped, never call) in column W//2-2;
  k output HNs (arm logits = OUT_GAIN * x) in column W//2+1; n_seed hidden HNs in the two columns
  between. The seed net has no synapses. Neuron: x <- (1-leak) x + leak tanh(sum_s w_s x_src + bias).
- Each pull = `ticks` net ticks, then an action sampled from softmax(logits) (CRN hash noise),
  reward r, global dopamine d = r - EMA(r).
- Reward event (after each pull): every live non-input HN updates its own O(1) stats (EMA mean/var
  of x, c = EMA(x d)) and writes x into its own ring buffer (last `hist` pulls). All counted.
- Calls: an HN calls the shared policy at birth and then only when its own sleep runs out. Every
  call picks the op AND the sleep d in {d_min..32} (d_min 8: <= 25 calls/HN/life) pulls (log scale); nothing external wakes an HN.
- HN head ops: NOOP, EDIT_SYN, SET_BIAS, SET_LEAK, DIVIDE, WIRE, DIE. DIVIDE/WIRE/DIE (and synapse
  cuts) only in the first `struct_pulls` pulls of a life (episode structure). DIE not for I/O HNs.
- Synapse module (same theta) runs only on EDIT_SYN, once per filled in-slot. Inputs: the HN's
  hidden layer (through per-HN coefficients = rows of the head output, so it sees d, c, own state),
  and call-time local features: w, src activity now, src window mean, pre-post corr over the window.
  No slot index, source id or coordinates are inputs. Outputs: edit/keep and cut (logistic CRN
  noise), dw (CRN noise). Cut only in the structural window.
- --w-budget C > 0: per-HN cap on sum |w_in|: increases clipped to the room left, decreases free,
  existing weights never rescaled.
Nothing changes the net except the outputs of a policy call.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np

from evo_devo_net.genome.policy import hash_uniform
from evo_devo_net.lifenet.env import Bandit

OPS = ("NOOP", "EDIT_SYN", "SET_BIAS", "SET_LEAK", "DIVIDE", "WIRE", "DIE")
NOOP, EDIT_SYN, SET_BIAS, SET_LEAK, DIVIDE, WIRE, DIE = range(7)
N_OPS = 7
STRUCT = np.array([False, False, False, False, True, True, True])
OBS_DIM = 13
SYN_F = 4                      # w, src now, src window mean, pre-post window corr (+ constant)
SYN_OUT = 3                    # dw, edit, cut
N_HEAD = N_OPS + 3             # op logits, amount, count, sleep
OUT_GAIN = 4.0
AMT_NOISE = 0.3
W0 = 1.0                       # WIRE initial |w| scale (times amount)
D_MAX = 32
HASH = 12                      # flops per hash uniform
K_OP, K_WIRE, K_DIV, K_SYN, K_ACT = 0, 1 << 40, 2 << 40, 3 << 40, 4 << 40


@dataclass
class Cfg:
    task: str = "rev"
    k: int = 2
    H: int = 8
    W: int = 8
    S: int = 12                # max in-slots per HN
    R: int = 3                 # WIRE radius (Chebyshev)
    n_seed: int = 11           # seed net = k+1 inputs + k outputs + n_seed hidden (16 for k=2)
    ticks: int = 8
    hist: int = 8              # ring buffer length (pulls)
    hidden: int = 8
    d_min: int = 8
    w_budget: float = 0.0      # 0 = off
    lives: int = 32
    struct_pulls: int = 10
    dw: float = 0.5
    wmax: float = 4.0
    ema: float = 0.1
    leak0: float = 0.5
    wire_max: int = 4
    cues: int = 2              # ctxrev only: cue input HNs (one-hot of the current pull's cue)
    mask_syn: int = 0          # CONTROL only: mask EDIT_SYN and structural ops (motor-bias-only ceiling)

    def dict(self):
        return asdict(self)


class Spec:
    """Shared policy: obs -> tanh hidden -> [op logits, amount, count, sleep, synapse coefficients]."""

    def __init__(self, cfg: Cfg):
        hd = cfg.hidden
        self.n_out = N_HEAD + SYN_OUT * (SYN_F + 1)
        self.shapes = [(OBS_DIM, hd), (hd,), (hd, self.n_out), (self.n_out,)]
        self.P = sum(int(np.prod(s)) for s in self.shapes)
        # head (always): obs->hidden matmul, tanh (4/unit), head rows, op gumbel, amount/sleep noise
        self.head_flops = (2 * OBS_DIM * hd + 5 * hd + 2 * hd * N_HEAD + N_HEAD
                           + N_OPS * (HASH + 10) + N_OPS + 3 * HASH + 40)
        # synapse coefficient rows: only on EDIT_SYN
        self.coef_flops = 2 * hd * SYN_OUT * (SYN_F + 1) + SYN_OUT * (SYN_F + 1)
        self.obs_flops = 2 * OBS_DIM + 10                       # building the obs vector
        # per synapse: 3 dot products, 2-3 hash uniforms + logistic, tanh, apply/clip
        self.syn_mod_flops = 2 * SYN_OUT * (SYN_F + 1) + 2 * (HASH + 10) + 4 + 15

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


def logistic(u):
    return 0.5513 * np.log(u / (1 - u))                         # unit sd


def sleep_of(s01, d_min):
    """s in (0,1) -> d in {d_min..D_MAX}, log scale."""
    lo, hi = np.log2(d_min), np.log2(D_MAX)
    return np.clip(np.round(2 ** (lo + (hi - lo) * s01)), d_min, D_MAX).astype(np.int64)


def n_cues(cfg):
    return cfg.cues if cfg.task == "ctxrev" else 0


class Layout:
    def __init__(self, cfg: Cfg):
        H, W, k = cfg.H, cfg.W, cfg.k
        self.C = H * W
        ci, co = W // 2 - 2, W // 2 + 1
        n_in = k + 1 + n_cues(cfg)
        rows = H // 2 - n_in // 2 + np.arange(n_in) if n_cues(cfg) else H // 2 - (k + 1) // 2 + np.arange(k + 1)
        self.inp = rows * W + ci
        orow = H // 2 - k // 2 + np.arange(k)
        self.out = orow * W + co
        cols = [W // 2 - 1, W // 2]
        r0 = H // 2 - (cfg.n_seed // 2) // 2
        self.seed_hidden = np.array([(r0 + j // 2) * W + cols[j % 2] for j in range(cfg.n_seed)])
        self.is_in = np.zeros(self.C, bool)
        self.is_in[self.inp] = True
        self.is_out = np.zeros(self.C, bool)
        self.is_out[self.out] = True
        rr, cc = np.divmod(np.arange(self.C), W)
        cheb = np.maximum(np.abs(rr[:, None] - rr[None]), np.abs(cc[:, None] - cc[None]))
        self.nbrR = [np.flatnonzero((cheb[i] <= cfg.R) & (cheb[i] > 0)) for i in range(self.C)]
        self.nbr1 = [np.flatnonzero(cheb[i] == 1) for i in range(self.C)]


class Life:
    """State of L lives (padded to the grid capacity C)."""

    def __init__(self, cfg: Cfg, L: int):
        self.cfg, self.L = cfg, L
        self.lay = lay = Layout(cfg)
        C, S = lay.C, cfg.S
        self.alive = np.zeros((L, C), bool)
        self.alive[:, lay.inp] = self.alive[:, lay.out] = self.alive[:, lay.seed_hidden] = True
        self.x = np.zeros((L, C))
        self.bias = np.zeros((L, C))
        self.leak = np.full((L, C), cfg.leak0)
        self.src = np.zeros((L, C, S), np.int64)
        self.w = np.zeros((L, C, S))
        self.fill = np.zeros((L, C, S), bool)
        self.m = np.zeros((L, C))
        self.v = np.zeros((L, C))
        self.c = np.zeros((L, C))
        self.next_call = np.where(self.alive & ~lay.is_in[None], 0, 1 << 30)
        self.birth = np.zeros((L, C))
        self.hbuf = np.zeros((L, C, cfg.hist))
        self.er = np.full(L, 0.5)
        self.li = np.arange(L)[:, None, None]

    def tick(self):
        xs = self.x[self.li, self.src]                                       # (L, C, S)
        inp = (np.where(self.fill, self.w, 0.0) * xs).sum(2) + self.bias
        new = (1 - self.leak) * self.x + self.leak * np.tanh(inp)
        upd = self.alive & ~self.lay.is_in[None]
        self.x = np.where(upd, new, self.x)

    def fwd_flops_tick(self):
        upd = self.alive & ~self.lay.is_in[None]
        return float(2 * self.fill.sum() + 10 * upd.sum())

    def fanout(self):
        fo = np.zeros((self.L, self.lay.C))
        for l in range(self.L):
            fo[l] = np.bincount(self.src[l][self.fill[l]], minlength=self.lay.C)
        return fo

    def wsum(self):
        return np.abs(np.where(self.fill, self.w, 0)).sum(-1)


def budget_clip(w_old, w_new, filled, C):
    """Per-HN cap C on sum |w| over filled slots (rows). Decreases free, increases clipped
    (scaled to the room left), existing weights never rescaled."""
    same = np.sign(w_old) == np.sign(w_new)
    base = np.where(same, np.minimum(np.abs(w_old), np.abs(w_new)), 0.0) * filled
    inc = (np.abs(w_new) - base) * filled
    room = np.maximum(C - base.sum(1), 0.0)
    tot = inc.sum(1)
    sc = np.where(tot > room, room / np.maximum(tot, 1e-12), 1.0)[:, None]
    return np.where(filled, np.sign(w_new) * (base + sc * inc), w_old)


def theta_head(spec):
    """Policy function for theta: obs -> (z_head (n, N_HEAD), coef_fn(mask) -> (m, 3, F+1))."""
    def make(theta):
        W1, b1, W2, b2 = spec.unpack(theta)

        def pol(obs):
            h = np.tanh(obs @ W1 + b1)
            zh = h @ W2[:, :N_HEAD] + b2[:N_HEAD]
            return zh, lambda idx: (h[idx] @ W2[:, N_HEAD:] + b2[N_HEAD:]).reshape(-1, SYN_OUT, SYN_F + 1)
        return pol
    return make


def run_lives(theta, cfg: Cfg, seed: int, L: int | None = None, spec: Spec | None = None,
              split: str = "train", hand=None, trace: bool = False, hook=None):
    """Run L lives. theta: shared policy params; hand: CONTROL policy fn(obs, t) replacing theta's
    head (same interface). hook (analysis only, no effect on the run): called once per pull with
    a dict of the pull's action, reward, logits, callers, ops and the state. Returns dict(score, regret per life, N, E, costs, op counts, ...)."""
    L = L or cfg.lives
    spec = spec or Spec(cfg)
    pol = hand if hand is not None else theta_head(spec)(theta)
    env = Bandit(L, cfg.task, cfg.k, seed, split, cfg.cues)
    st = Life(cfg, L)
    ncue = n_cues(cfg)
    lay, C, S, k = st.lay, st.lay.C, cfg.S, cfg.k
    cost = dict(fwd=0.0, obs=0.0, head=0.0, syn_feat=0.0, syn_mod=0.0, hist=0.0, struct=0.0)
    ops = np.zeros(N_OPS, np.int64)
    n_calls = n_syn = n_edit = n_cut = 0
    sleeps = []
    reg = np.zeros(L)
    hx = cfg.hist
    log = [] if trace else None
    li1 = np.arange(L)
    for t in range(env.T):
        if ncue:            # cue of this pull, shown from its first tick until after its reward event
            st.x[:, lay.inp[k + 1:]] = (env.cue[:, t][:, None] == np.arange(ncue)[None]).astype(float)
        for _ in range(cfg.ticks):
            st.tick()
            cost["fwd"] += st.fwd_flops_tick()
        logits = OUT_GAIN * st.x[:, lay.out]
        u = hash_uniform(seed, t, K_ACT + li1, k)
        a = np.argmax(logits - np.log(-np.log(u)), 1)
        cost["fwd"] += L * k * (2 + HASH + 10)
        r, g = env.step(a)
        reg += g
        d = r - st.er
        st.er += cfg.ema * d
        cost["obs"] += 4 * L
        st.x[:, lay.inp[:k]] = (a[:, None] == np.arange(k)[None]).astype(float)
        st.x[:, lay.inp[k]] = r
        live = st.alive & ~lay.is_in[None]
        nl = float(live.sum())
        dm = st.x - st.m
        st.m = np.where(live, st.m + cfg.ema * dm, st.m)
        st.v = np.where(live, st.v + cfg.ema * (dm * dm - st.v), st.v)
        st.c = np.where(live, st.c + cfg.ema * (st.x * d[:, None] - st.c), st.c)
        cost["obs"] += 12 * nl
        st.hbuf[:, :, t % hx] = np.where(st.alive, st.x, 0.0)
        cost["hist"] += float(st.alive.sum())
        call = live & (st.next_call <= t)
        if trace:
            snap = (st.w.copy(), st.fill.copy(), st.bias.copy(), st.leak.copy(), st.alive.copy())
        if hook is not None:
            hk = dict(t=t, a=a, r=r, d=d, logits=logits, st=st, bias=st.bias.copy(),
                       leak=st.leak.copy(), w=st.w.copy(), fill=st.fill.copy())
        if not call.any():
            if hook is not None:
                hook(dict(hk, cl=np.zeros(0, int), cc=np.zeros(0, int), op=np.zeros(0, int),
                          sleep=np.zeros(0, int)))
            if trace:
                log.append(dict(t=t, n_calls=0, changed_noncaller=0, wsum_max=float(st.wsum().max())))
            continue
        cl, cc = np.nonzero(call)
        n = cl.size
        n_calls += n
        window = t < cfg.struct_pulls
        fanin = st.fill[cl, cc].sum(1)
        fo = st.fanout()[cl, cc]
        rem = (np.maximum(cfg.w_budget - st.wsum()[cl, cc], 0) / cfg.w_budget
               if cfg.w_budget > 0 else np.zeros(n))
        obs = np.stack([st.x[cl, cc], st.m[cl, cc], np.sqrt(np.maximum(st.v[cl, cc], 0)),
                        st.c[cl, cc], d[cl], fanin / S, fo / S, st.bias[cl, cc] / 2, st.leak[cl, cc],
                        np.minimum((t - st.birth[cl, cc]) / env.T, 1.0), rem,
                        lay.is_out[cc].astype(float), np.full(n, float(window))], 1)
        cost["obs"] += n * spec.obs_flops
        zh, coef_fn = pol(obs)
        cost["head"] += n * spec.head_flops
        ids = cl * C + cc
        uo = hash_uniform(seed, t, K_OP + ids, N_OPS + 3)
        mask = np.ones((n, N_OPS), bool)
        if not window:
            mask[:, STRUCT] = False
        mask[lay.is_out[cc], DIE] = False
        if cfg.mask_syn:                                                       # CONTROL only
            mask[:, STRUCT] = False
            mask[:, EDIT_SYN] = False
        op = np.argmax(np.where(mask, zh[:, :N_OPS] - np.log(-np.log(uo[:, :N_OPS])), -np.inf), 1)
        nz = np.sqrt(-2 * np.log(uo[:, -3])) * np.cos(2 * np.pi * uo[:, -2])
        amt = np.tanh(zh[:, N_OPS] + AMT_NOISE * nz)
        cnt = np.tanh(zh[:, N_OPS + 1])
        s01 = 1 / (1 + np.exp(-np.clip(zh[:, N_OPS + 2] + AMT_NOISE * logistic(uo[:, -1]), -50, 50)))
        dsl = sleep_of(s01, cfg.d_min)
        st.next_call[cl, cc] = t + dsl
        sleeps.append(dsl)
        np.add.at(ops, op, 1)
        # ---- synapse module: only on EDIT_SYN, every filled slot -------------------------
        je = np.flatnonzero(op == EDIT_SYN)
        if je.size:
            el, ec = cl[je], cc[je]
            coef = coef_fn(je)                                                # (ne, 3, F+1)
            cost["head"] += je.size * spec.coef_flops
            fl = st.fill[el, ec]                                              # (ne, S)
            m_syn = int(fl.sum())
            n_syn += m_syn
            srcs = st.src[el, ec]
            pre = st.hbuf[el[:, None], srcs]                                  # (ne, S, hist)
            post = st.hbuf[el, ec]
            pre_m = pre.mean(2)
            pc = pre - pre_m[:, :, None]
            qc = post - post.mean(1, keepdims=True)
            corr = (pc * qc[:, None]).sum(2) / np.sqrt((pc * pc).sum(2) * (qc * qc).sum(1)[:, None]
                                                      + 1e-6)
            wv = st.w[el, ec]
            feat = np.stack([wv / cfg.wmax, st.x[el[:, None], srcs], pre_m, corr,
                             np.ones_like(wv)], 2)                            # (ne, S, F+1)
            cost["syn_feat"] += m_syn * (6 * hx + 8) + je.size * 4 * hx
            zs = np.einsum("nsf,nof->nso", feat, coef)
            cost["syn_mod"] += m_syn * spec.syn_mod_flops
            keys = (el * C + ec)[:, None] * S + np.arange(S)[None]
            us = hash_uniform(seed, t, K_SYN + keys.ravel(), 3).reshape(je.size, S, 3)
            edit = fl & (zs[:, :, 1] + logistic(us[:, :, 0]) > 0)
            dwv = cfg.dw * np.tanh(zs[:, :, 0] + AMT_NOISE * logistic(us[:, :, 1]))
            w_new = np.where(edit, np.clip(wv + dwv, -cfg.wmax, cfg.wmax), wv)
            if cfg.w_budget > 0:
                w_new = budget_clip(wv, w_new, fl, cfg.w_budget)
            st.w[el, ec] = w_new
            n_edit += int(edit.sum())
            if window:
                cut = fl & ~edit & (zs[:, :, 2] + logistic(us[:, :, 2]) > 0)
                cost["syn_mod"] += m_syn * (HASH + 12)
                st.fill[el, ec] = fl & ~cut
                n_cut += int(cut.sum())
        # ---- HN ops ----------------------------------------------------------------------
        j = op == SET_BIAS
        st.bias[cl[j], cc[j]] = 2 * amt[j]
        j = op == SET_LEAK
        st.leak[cl[j], cc[j]] = 0.05 + 0.95 * (amt[j] + 1) / 2
        if window:
            for j in np.flatnonzero(op == WIRE):
                l, c = cl[j], cc[j]
                free = np.flatnonzero(~st.fill[l, c])
                have = set(st.src[l, c][st.fill[l, c]].tolist())
                cand = np.array([q for q in lay.nbrR[c] if st.alive[l, q] and q not in have], np.int64)
                nw = min(1 + int((cnt[j] + 1) / 2 * (cfg.wire_max - 1e-3)), free.size, cand.size)
                if nw <= 0:
                    continue
                uw = hash_uniform(seed, t, K_WIRE + (l * C + c) * 1000 + cand, 1)[:, 0]
                pick = cand[np.argsort(uw)[:nw]]
                wnew = np.full(nw, W0 * amt[j])
                if cfg.w_budget > 0:
                    room = max(cfg.w_budget - st.wsum()[l, c], 0.0)
                    tot = np.abs(wnew).sum()
                    if tot > room:
                        wnew *= room / max(tot, 1e-12)
                sl = free[:nw]
                st.src[l, c, sl], st.w[l, c, sl], st.fill[l, c, sl] = pick, wnew, True
                cost["struct"] += 20 * cand.size
            for j in np.flatnonzero(op == DIVIDE):
                l, c = cl[j], cc[j]
                cand = np.array([q for q in lay.nbr1[c] if not st.alive[l, q]], np.int64)
                if cand.size == 0:
                    continue
                q = cand[np.argmin(hash_uniform(seed, t, K_DIV + (l * C + c) * 16 + cand, 1)[:, 0])]
                st.alive[l, q] = True
                st.x[l, q] = st.bias[l, q] = st.m[l, q] = st.v[l, q] = st.c[l, q] = 0.0
                st.leak[l, q] = cfg.leak0
                st.fill[l, q] = False
                st.hbuf[l, q] = 0.0
                st.next_call[l, q] = t + 1                                     # birth call
                st.birth[l, q] = t
                cost["struct"] += 40
            for j in np.flatnonzero(op == DIE):
                l, c = cl[j], cc[j]
                st.alive[l, c] = False
                st.x[l, c] = 0.0
                st.fill[l, c] = False
                st.fill[l] &= ~(st.src[l] == c)
                st.next_call[l, c] = 1 << 30
                cost["struct"] += 20
        if trace:
            ch = ((st.w != snap[0]).any(2) | (st.fill != snap[1]).any(2) | (st.bias != snap[2])
                  | (st.leak != snap[3]) | (st.alive != snap[4]))
            log.append(dict(t=t, n_calls=n, ops=np.bincount(op, minlength=N_OPS),
                            changed_noncaller=int((ch & ~call).sum()), wsum_max=float(st.wsum().max())))
        if hook is not None:
            hook(dict(hk, cl=cl, cc=cc, op=op, sleep=dsl, amt=amt))
    learn = sum(v for kk, v in cost.items() if kk != "fwd")
    sl = np.concatenate(sleeps) if sleeps else np.zeros(1)
    regm = float(reg.mean())
    return dict(score=-regm, regret_mean=regm, regret=reg,
                N=float(st.alive.sum(1).mean()), E=float(st.fill.sum((1, 2)).mean()),
                fwd=cost["fwd"] / L, learn=learn / L, cost={kk: v / L for kk, v in cost.items()},
                ops=ops, calls=n_calls / L, syn=n_syn / L, edits=n_edit / L, cuts=n_cut / L,
                sleep_mean=float(sl.mean()), wsum_max=float(st.wsum().max()), log=log, state=st)


def three_factor_control(eta=4.0):
    """CONTROL (information only, hand-written, through the same interface): during the structural
    window every HN WIREs (max count, sleep 1); afterwards outputs EDIT_SYN every pull with
    dw-logit = eta * pre_mean * c_post (always edit, never cut); hidden HNs NOOP, sleep 32."""
    def pol(obs):
        n = obs.shape[0]
        win, is_out, c_post = obs[:, 12] > 0, obs[:, 11] > 0, obs[:, 3]
        zh = np.full((n, N_HEAD), -1e9)
        zh[:, N_OPS] = 2.0                         # amount -> w0 ~ +0.96 for WIRE
        zh[:, N_OPS + 1] = 10.0                    # count -> wire_max
        op = np.where(win, WIRE, np.where(is_out, EDIT_SYN, NOOP))
        zh[np.arange(n), op] = 1e9
        zh[:, N_OPS + 2] = np.where(win | is_out, -1e9, 1e9)   # sleep d_min or D_MAX

        def coef_fn(idx):
            cf = np.zeros((len(idx), SYN_OUT, SYN_F + 1))
            cf[:, 0, 2] = eta * c_post[idx]        # dw logit on pre window mean
            cf[:, 1, 4] = 1e9                       # always edit
            cf[:, 2, 4] = -1e9                      # never cut
            return cf
        return zh, coef_fn
    return pol
