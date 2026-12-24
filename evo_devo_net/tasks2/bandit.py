"""k-armed Bernoulli bandit, T pulls per episode, arm probs ~U[0,1] drawn per episode.

Metric: mean cumulative pseudo-regret sum_t (p_max - p_{a_t}) per episode over a fixed set of
evaluation episodes (EVAL_SEED). Vectorized over episodes. An agent implements
reset(n_episodes, k, rng), act(t) -> actions (n,), update(actions, rewards).
Baselines (CONTROL/reference, not the system): random, UCB1, Thompson sampling (Beta(1,1)).
"""
import numpy as np

EVAL_SEED = 777


class BanditBatch:
    def __init__(self, n, k=2, T=100, seed=EVAL_SEED):
        self.n, self.k, self.T = n, k, T
        rng = np.random.default_rng(seed)
        self.p = rng.uniform(0, 1, (n, k))
        self.U = rng.uniform(0, 1, (n, T, k))    # common random numbers: reward = U < p
        self.t = 0

    def step(self, a):
        r = (self.U[np.arange(self.n), self.t, a] < self.p[np.arange(self.n), a]).astype(float)
        self.t += 1
        return r

    def regret(self, a):
        return self.p.max(1) - self.p[np.arange(self.n), a]


def run(agent, n=10000, k=2, T=100, seed=EVAL_SEED, agent_seed=0):
    env = BanditBatch(n, k, T, seed)
    agent.reset(n, k, np.random.default_rng(agent_seed))
    reg = np.zeros(n)
    for t in range(T):
        a = agent.act(t)
        r = env.step(a)
        reg += env.regret(a)
        agent.update(a, r)
    return dict(regret_mean=float(reg.mean()), regret_se=float(reg.std() / np.sqrt(n)))


class Random:
    def reset(self, n, k, rng):
        self.n, self.k, self.rng = n, k, rng

    def act(self, t):
        return self.rng.integers(0, self.k, self.n)

    def update(self, a, r):
        pass


class _Counts:
    def reset(self, n, k, rng):
        self.n, self.k, self.rng = n, k, rng
        self.s = np.zeros((n, k))
        self.c = np.zeros((n, k))

    def update(self, a, r):
        i = np.arange(self.n)
        self.s[i, a] += r
        self.c[i, a] += 1


class UCB1(_Counts):
    def act(self, t):
        if t < self.k:
            return np.full(self.n, t)
        mean = self.s / self.c
        bonus = np.sqrt(2 * np.log(t) / self.c)
        return np.argmax(mean + bonus + 1e-9 * self.rng.random((self.n, self.k)), 1)


class Thompson(_Counts):
    def act(self, t):
        th = self.rng.beta(1 + self.s, 1 + self.c - self.s)
        return np.argmax(th, 1)
