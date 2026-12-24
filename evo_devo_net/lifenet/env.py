"""Bandit tasks for G2 (vectorized over lives). Regret is pseudo-regret against the best arm
at each moment: sum_t (max_a p_t(a) - p_t(a_t)).
- 'stat':  stationary k-armed, p ~ U[0,1] per arm per life (as tasks2/bandit.py), T=100.
- 'rev':   reversal k=2, p = (0.8, 0.2) in random order, arms swap at a pull drawn in [70, 130], T=200.
- 'ctxrev': contextual reversal, k=2, T=200. Each pull shows a cue c_t ~ U{0..C-1}; per life a random
           map m: cue -> best arm (p 0.8, other arm 0.2); at a pull drawn in [70, 130] the map reverses
           for all cues. Regret is against the best arm for the current cue.
Rewards use common random numbers U (n, T, k): r = U < p.
split 'train' / 'test' draw from disjoint RNG streams (held-out lives never seen by ES)."""
import numpy as np

TASKS = {"stat": 100, "rev": 200, "ctxrev": 200}
P_HI, P_LO, SWAP_LO, SWAP_HI = 0.8, 0.2, 70, 130


class Bandit:
    def __init__(self, n, task="rev", k=2, seed=0, split="train", C=2):
        T = TASKS[task]
        rng = np.random.default_rng([seed, {"train": 31, "test": 32}[split]])
        self.C = C if task == "ctxrev" else 0
        self.cue = np.zeros((n, T), np.int64)
        if task == "ctxrev":
            assert k == 2
            self.map = rng.integers(0, 2, (n, C))
            self.swap = rng.integers(SWAP_LO, SWAP_HI + 1, n)
            self.cue = rng.integers(0, C, (n, T))
            bt = self.map[np.arange(n)[:, None], self.cue]                     # (n, T) best arm
            bt = np.where(np.arange(T)[None] < self.swap[:, None], bt, 1 - bt)
            self.p = np.where(bt[:, :, None] == np.arange(2)[None, None], P_HI, P_LO)
        elif task == "stat":
            p0 = rng.uniform(0, 1, (n, k))
            self.p = np.repeat(p0[:, None, :], T, 1)
            self.swap = np.full(n, T)
        else:
            assert k == 2
            hi = rng.integers(0, 2, n)
            p0 = np.where(hi[:, None] == np.arange(2)[None], P_HI, P_LO)
            self.swap = rng.integers(SWAP_LO, SWAP_HI + 1, n)
            t = np.arange(T)[None, :, None]
            self.p = np.where(t < self.swap[:, None, None], p0[:, None, :], p0[:, None, ::-1])
        self.U = rng.uniform(0, 1, (n, T, k))
        self.n, self.k, self.T, self.t = n, k, T, 0
        self.best = self.p.max(2)

    def step(self, a):
        i = np.arange(self.n)
        r = (self.U[i, self.t, a] < self.p[i, self.t, a]).astype(float)
        reg = self.best[:, self.t] - self.p[i, self.t, a]
        self.t += 1
        return r, reg


def run_agent(agent, n, task, k=2, seed=0, agent_seed=0, split="test", C=2):
    """Agents with the tasks2/bandit.py interface (reset/act/update). Returns per-life regret.
    On ctxrev, agents get the current cue: PerCue wraps one agent per cue."""
    env = Bandit(n, task, k, seed, split, C)
    agent.reset(n, k, np.random.default_rng(agent_seed))
    reg = np.zeros(n)
    for t in range(env.T):
        if isinstance(agent, PerCue):
            agent.cue = env.cue[:, t]
        a = agent.act(t)
        r, g = env.step(a)
        reg += g
        agent.update(a, r)
    return reg


class SWThompson:
    """Sliding-window Thompson sampling (Beta(1,1) on the last `win` pulls). Reference only."""

    def __init__(self, win=30):
        self.win = win

    def reset(self, n, k, rng):
        self.n, self.k, self.rng, self.hist = n, k, rng, []

    def act(self, t):
        s, c = np.zeros((self.n, self.k)), np.zeros((self.n, self.k))
        i = np.arange(self.n)
        for a, r in self.hist[-self.win:]:
            s[i, a] += r
            c[i, a] += 1
        return np.argmax(self.rng.beta(1 + s, 1 + c - s), 1)

    def update(self, a, r):
        self.hist.append((a, r))


class PerCue:
    """One independent copy of a bandit agent per cue (CONTROL for ctxrev). Each copy sees only the
    pulls of its own cue; its act() is used for lives currently showing that cue."""

    def __init__(self, make, C):
        self.make, self.C = make, C

    def reset(self, n, k, rng):
        self.n, self.ags, self.tc = n, [self.make() for _ in range(self.C)], np.zeros((self.C, n), int)
        for ag in self.ags:
            ag.reset(n, k, rng)
        self.cue = np.zeros(n, int)

    def act(self, t):
        acts = np.stack([ag.act(self.tc[c]) for c, ag in enumerate(self.ags)])
        return acts[self.cue, np.arange(self.n)]

    def update(self, a, r):
        for c, ag in enumerate(self.ags):
            m = self.cue == c
            ag.update_masked(a, r, m)
            self.tc[c, m] += 1


class SWThompsonM(SWThompson):
    """SW-Thompson whose window holds only this agent's own (masked) pulls, per life."""

    def reset(self, n, k, rng):
        self.n, self.k, self.rng = n, k, rng
        self.buf_a = np.zeros((n, self.win), int)
        self.buf_r = np.zeros((n, self.win))
        self.buf_v = np.zeros((n, self.win), bool)
        self.ptr = np.zeros(n, int)

    def act(self, t):
        s = np.zeros((self.n, self.k))
        c = np.zeros((self.n, self.k))
        for j in range(self.k):
            on = self.buf_v & (self.buf_a == j)
            s[:, j] = (self.buf_r * on).sum(1)
            c[:, j] = on.sum(1)
        return np.argmax(self.rng.beta(1 + s, 1 + c - s), 1)

    def update_masked(self, a, r, m):
        i = np.flatnonzero(m)
        p = self.ptr[i] % self.win
        self.buf_a[i, p], self.buf_r[i, p], self.buf_v[i, p] = a[i], r[i], True
        self.ptr[i] += 1


class UCB1M:
    """UCB1 per life on its own (masked) pulls; t = own pull count."""

    def reset(self, n, k, rng):
        self.n, self.k, self.rng = n, k, rng
        self.s, self.c = np.zeros((n, k)), np.zeros((n, k))

    def act(self, tc):
        tot = self.c.sum(1, keepdims=True)
        mean = self.s / np.maximum(self.c, 1)
        bonus = np.sqrt(2 * np.log(np.maximum(tot, 1)) / np.maximum(self.c, 1e-9))
        v = np.where(self.c == 0, 1e9, mean + bonus) + 1e-9 * self.rng.random((self.n, self.k))
        return np.argmax(v, 1)

    def update_masked(self, a, r, m):
        i = np.flatnonzero(m)
        self.s[i, a[i]] += r[i]
        self.c[i, a[i]] += 1


class RandomM:
    def reset(self, n, k, rng):
        self.n, self.k, self.rng = n, k, rng

    def act(self, t):
        return self.rng.integers(0, self.k, self.n)

    def update_masked(self, a, r, m):
        pass
