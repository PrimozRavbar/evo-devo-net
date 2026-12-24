"""Bandit tasks for G2 (vectorized over lives). Regret is pseudo-regret against the best arm
at each moment: sum_t (max_a p_t(a) - p_t(a_t)).
- 'stat':  stationary k-armed, p ~ U[0,1] per arm per life (as tasks2/bandit.py), T=100.
- 'rev':   reversal k=2, p = (0.8, 0.2) in random order, arms swap at a pull drawn in [70, 130], T=200.
Rewards use common random numbers U (n, T, k): r = U < p.
split 'train' / 'test' draw from disjoint RNG streams (held-out lives never seen by ES)."""
import numpy as np

TASKS = {"stat": 100, "rev": 200}
P_HI, P_LO, SWAP_LO, SWAP_HI = 0.8, 0.2, 70, 130


class Bandit:
    def __init__(self, n, task="rev", k=2, seed=0, split="train"):
        T = TASKS[task]
        rng = np.random.default_rng([seed, {"train": 31, "test": 32}[split]])
        if task == "stat":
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


def run_agent(agent, n, task, k=2, seed=0, agent_seed=0, split="test"):
    """Agents with the tasks2/bandit.py interface (reset/act/update). Returns per-life regret."""
    env = Bandit(n, task, k, seed, split)
    agent.reset(n, k, np.random.default_rng(agent_seed))
    reg = np.zeros(n)
    for t in range(env.T):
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
