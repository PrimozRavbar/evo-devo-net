"""Game FW-CAP (regime B, lifelong): the shared policy is the only learner; every weight change
during life is a decision of the policy, executed locally by the HN that owns the synapse.

Net (game rules, fixed per episode seed): n_s sensor HNs (x = one-hot obs channel s % d, no
weights), n_h hidden HNs (k in-slots, sources drawn by a fixed hash among sensors + hidden), 4
output HNs (k in-slots from hidden). All initial weights 0 (every nonzero weight is a policy
write), bias 0, leak a = sigmoid(theta_a) for every HN (policy). Neuron: x <- (1-a) x + a tanh(sum_s w_s x_src(s) + b).
Action = argmax of the 4 output HNs' x (the readout is inside the net; no ridge, no PPO).
Dopamine (global, observed by all): at an answer step r = +1/-1 (correct/wrong), D = r - ema,
ema += BETA (r - ema); D = 0 at other steps. Order per step: forward on obs t -> action ->
reward -> D -> plasticity decisions -> next step.
Plasticity (policy; each non-sensor HN evaluates its gate every K_g steps, phase = HN id % K_g,
fixed game rule): gate p = sigmoid(f_g @ g + g0) on 6 local
features [x_i, z_i, D, |D|, budget room 1 - S_i/C, fan-in_i/k]; fires Bernoulli(p) with CRN
uniforms. A fired HN picks m = 4 of its k in-slots by a fixed CRN hash (with replacement, never
steered by |w|) and for each runs the LINEAR syn head dw = clip(v @ f_s + v0, -DW, DW) on
f_s = [x_j, z_j, x_i, w_ij, D, age (t/T), S_i/C, fan-in_i/k]; w <- clip(w + dw, -WMAX, WMAX).
Budget: S_i = sum_j |w_ij| <= C (fixed, declared); a write that would exceed C fails (counted),
nothing is rescaled. Traces z <- lam z + (1 - lam) x for every HN, lam = sigmoid(theta_lam)
(policy). Fan-in = # nonzero in-weights; S_i and fan-in are kept incrementally.
No division / death in this game (N fixed per run, game rule). Episode = a lifelong stream of
n_eps POPGym Autoencode episodes (state and weights never reset by a rule); score = mean
episode reward (sum over answer steps of +-1/L).
"""
from dataclasses import asdict, dataclass

import numpy as np

from evo_devo_net.genome.policy import hash_uniform
from evo_devo_net.tasks2 import popgym_tasks as P

N_GF, N_SF, M_SYN = 6, 8, 4
GAME = 0xF0CA9
GATE_KEY, SLOT_KEY = 1 << 42, 1 << 43
TEST_SEED = 31337


@dataclass
class Cfg:
    L: int = 4                 # cards per Autoencode episode (52 = real AutoencodeEasy env)
    n_eps: int = 30            # POPGym episodes per lifelong ES episode
    n_h: int = 256             # hidden HNs
    reps: int = 4              # sensor HNs per obs channel
    k: int = 16                # in-slots per non-sensor HN
    K_g: int = 10              # gate evaluated every K_g steps per HN (fixed, staggered by id)
    C: float = 4.0             # per-HN in-weight budget (fixed, declared)
    DW: float = 0.5
    WMAX: float = 2.0
    BETA: float = 0.1          # dopamine EMA rate (fixed)

    def dict(self):
        return asdict(self)


class Spec:
    """theta = [g (6), g0 (1), v (8), v0 (1), theta_lam (1), theta_a (1)]."""
    shapes = [(N_GF,), (1,), (N_SF,), (1,), (1,), (1,)]

    def __init__(self):
        self.P = sum(int(np.prod(s)) for s in self.shapes)
        self.gate_flops = 2 * N_GF + 1 + 4 + 12 + 1          # dot, sigmoid, CRN hash, compare
        self.syn_flops = 2 * N_SF + 1 + 2 + 2 + 12 // M_SYN  # dot, clip, w clip, slot hash share

    def init(self, seed):
        rng = np.random.default_rng([seed, 999])
        th = rng.standard_normal(self.P) * 0.5
        th[N_GF] -= 2.0                                       # gate bias: start mostly closed
        return th

    def unpack(self, th):
        return th[:N_GF], th[N_GF], th[N_GF + 1:N_GF + 1 + N_SF], th[N_GF + 1 + N_SF], th[-2]

    def leak(self, th):
        return 1.0 / (1.0 + np.exp(-th[-1]))


class Net:
    def __init__(self, cfg, seed, d=6):
        c = self.cfg = cfg
        self.seed = int(seed)
        self.d = d
        self.ns = d * c.reps
        self.N = self.ns + c.n_h + 4
        rng = np.random.default_rng([self.seed & ((1 << 62) - 1), GAME])
        nn = c.n_h + 4                                        # non-sensor HNs (hidden, outputs)
        self.src = np.empty((nn, c.k), np.int64)
        self.src[:c.n_h] = rng.integers(0, self.ns + c.n_h, size=(c.n_h, c.k))
        self.src[c.n_h:] = rng.integers(self.ns, self.ns + c.n_h, size=(4, c.k))
        self.w = np.zeros((nn, c.k))                          # every nonzero w = a policy write
        self.a = np.ones(nn)                                  # set from theta in run()
        self.b = np.zeros(nn)
        self.S = np.abs(self.w).sum(1)
        self.fan = (self.w != 0).sum(1).astype(np.float64)
        self.x = np.zeros(self.N)
        self.z = np.zeros(self.N)
        self.ema = 0.0
        self.t = 0
        self.ch = np.arange(self.ns) % d
        self.cnt = dict(fwd=0.0, learn=0.0, gate=0.0, syn=0.0, trace=0.0, fires=0, writes=0,
                        fail=0, hn_steps=0)

    def forward(self, u):
        c, ns = self.cfg, self.ns
        self.x[:ns] = u[self.ch]
        pre = (self.w * self.x[self.src]).sum(1) + self.b
        self.x[ns:] = (1 - self.a) * self.x[ns:] + self.a * np.tanh(pre)
        nn = c.n_h + 4
        self.cnt["fwd"] += 2 * nn * c.k + 8 * nn + ns
        return int(np.argmax(self.x[ns + c.n_h:]))

    def plasticity(self, th, spec, D, T):
        """Policy decisions of every non-sensor HN for this step (the only writer of w)."""
        c, ns = self.cfg, self.ns
        g, g0, v, v0, tl = spec.unpack(th)
        lam = 1.0 / (1.0 + np.exp(-tl))
        self.z = lam * self.z + (1 - lam) * self.x
        self.cnt["trace"] += 3 * self.N
        nn = c.n_h + 4
        xi, zi = self.x[ns:], self.z[ns:]
        ids = np.arange(self.t % c.K_g, nn, c.K_g)            # HNs whose gate is due this step
        f = np.stack([xi[ids], zi[ids], np.full(len(ids), D), np.full(len(ids), abs(D)),
                      1 - self.S[ids] / c.C, self.fan[ids] / c.k], 1)
        p = 1.0 / (1.0 + np.exp(-(f @ g + g0)))
        u = hash_uniform(self.seed, self.t, GATE_KEY + ids, 1)[:, 0]
        fire = ids[u < p]
        self.cnt["gate"] += len(ids) * (spec.gate_flops + 4)  # + 4 feature ops (room, fan/k)
        self.cnt["hn_steps"] += len(ids)
        self.cnt["fires"] += len(fire)
        if len(fire):
            us = hash_uniform(self.seed, self.t, SLOT_KEY + fire, M_SYN)
            slots = (us * c.k).astype(np.int64)
            age = self.t / T
            for q in range(M_SYN):
                sl = slots[:, q]
                j = self.src[fire, sl]
                wold = self.w[fire, sl]
                fs = np.stack([self.x[j], self.z[j], xi[fire], wold, np.full(len(fire), D),
                               np.full(len(fire), age), self.S[fire] / c.C, self.fan[fire] / c.k], 1)
                dw = np.clip(fs @ v + v0, -c.DW, c.DW)
                wnew = np.clip(wold + dw, -c.WMAX, c.WMAX)
                Snew = self.S[fire] - np.abs(wold) + np.abs(wnew)
                ok = Snew <= c.C + 1e-12
                self.cnt["fail"] += int((~ok).sum())
                fo, so = fire[ok], sl[ok]
                self.w[fo, so] = wnew[ok]
                self.S[fo] = Snew[ok]
                self.fan[fo] += (wnew[ok] != 0).astype(float) - (wold[ok] != 0).astype(float)
                self.cnt["writes"] += int(ok.sum())
            self.cnt["syn"] += len(fire) * M_SYN * (spec.syn_flops + 10)  # + feats, budget, fan
        self.cnt["learn"] = self.cnt["gate"] + self.cnt["syn"] + self.cnt["trace"]

    def run(self, th, spec, U, Y, M, E, scale, plastic=True):
        """Lifelong stream. Returns per-episode rewards and accuracy."""
        T = len(U)
        self.a[:] = spec.leak(th)
        rew = np.zeros(E.max() + 1)
        ok = []
        for t in range(T):
            act = self.forward(U[t])
            D = 0.0
            if M[t]:
                r = 1.0 if act == Y[t] else -1.0
                rew[E[t]] += r * scale
                ok.append(r > 0)
                D = r - self.ema
                self.ema += self.cfg.BETA * (r - self.ema)
                self.cnt["learn"] += 4
            if plastic:
                self.plasticity(th, spec, D, T)
            self.t += 1
        return rew, float(np.mean(ok))


def data_seed(ep_seed):
    return int(np.random.default_rng([int(ep_seed) & ((1 << 62) - 1), 78]).integers(1 << 31))


def episode(th, spec, cfg, ep_seed, test=False, plastic=True):
    """test: fixed net seed and fixed episode stream TEST_SEED. Score = mean episode reward."""
    s = TEST_SEED if test else data_seed(ep_seed)
    U, Y, M, E, scale = P.auto_stream(cfg.L, cfg.n_eps, s)
    net = Net(cfg, s)
    rew, acc = net.run(th, spec, U, Y, M, E, scale, plastic=plastic)
    n2 = len(rew) // 2
    c = net.cnt
    return dict(score=float(rew.mean()), acc=acc, rew_first=float(rew[:n2].mean()),
                rew_last=float(rew[n2:].mean()), N=net.N, E=int(net.fan.sum()), fwd=c["fwd"],
                learn=c["learn"], gate=c["gate"], syn=c["syn"], trace=c["trace"],
                fire=c["fires"] / max(c["hn_steps"], 1), writes=c["writes"], fail=c["fail"])
