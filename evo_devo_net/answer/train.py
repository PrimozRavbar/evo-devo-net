"""Training after development (regime A): the grown net exactly as it is (same links, weights, biases, leaks, votes, adaptation), then backprop through time on its existing
synapses, biases and leaks. No readout is added: the answer stays the mean vote per option (times one trained gain). Development itself has no backprop."""
import numpy as np
import torch
from . import envs as V

torch.set_num_threads(1)


class Spike(torch.autograd.Function):
    """1 above the threshold; its slope in the backward pass is the usual smooth stand-in 1 / (1 + 5 |x|)^2."""
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return (x > 0).float()

    @staticmethod
    def backward(ctx, g):
        return g / (1 + 5 * ctx.saved_tensors[0].abs()) ** 2


class Net(torch.nn.Module):
    """Dense matrices while most of them is used or the net is small, a list of synapses otherwise: no limit on N."""
    def __init__(self, st, genes, C):
        super().__init__()
        src, tgt, w, _, vote, b, la, _, typ, _, va, mm = st
        N, M = len(b), len(mm)
        self.D, self.N, self.C, self.q, self.cap, self.thr = M - N, N, C, float(genes[8]), float(genes[16]), float(genes[54])
        t = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32)  # noqa: E731
        o = np.argsort(tgt, kind="stable")
        self.src, self.tgt = torch.as_tensor(src[o].copy()), torch.as_tensor(tgt[o].copy())
        self.dense = N * M <= max(2e5, 20 * len(w))
        self.w, self.b, self.la, self.g = [torch.nn.Parameter(t(x)) for x in (w[o], b, la, np.log(genes[52]))]
        self.mix = [float(x) for x in genes[41:45]]
        s = np.r_[np.zeros(M - N), typ].astype(bool)
        self.typ, self.spikes = t(typ), bool(np.any(typ))
        self.off, self.gain = t(np.where(s, 0, genes[9] * mm)), t(np.where(s, 1, (va + 1e-3) ** (-0.5 * genes[10])))
        n = np.array([(vote == c).sum() for c in range(C)])
        self.voter, self.vote = torch.as_tensor(np.flatnonzero(vote >= 0)), torch.as_tensor(vote[vote >= 0].copy())
        self.div, self.none = t(np.maximum(n, 1) ** genes[45]), t(np.where(n > 0, 0.0, -5.0))     # an option nobody votes for is not answered

    def curve(self, v):
        f = (torch.tanh, lambda x: x.clamp(0, 1), lambda x: x.clamp(-1, 1), torch.sin)
        return sum(p * q(v) for p, q in zip(self.mix, f) if p > 0)

    def drive(self, z, W):
        if self.dense:
            return z @ W.T
        return torch.zeros(len(z), self.N).index_add(1, self.tgt, z[:, self.src] * self.w)

    def begin(self, n):
        """What stays the same over the steps (leaks, matrix) and the zero state."""
        W = torch.zeros(self.N, self.D + self.N).index_put((self.tgt, self.src), self.w) if self.dense else None
        return (torch.sigmoid(self.la), W), (torch.zeros(n, self.N), torch.zeros(n, self.N))

    def step(self, u, k, s):
        (a, W), (x, mem) = k, s
        v = self.drive((torch.cat([u, x], 1) - self.off) * self.gain, W) + self.b
        y = x + a * (self.curve(v) - x)
        if self.spikes:
            mem = mem + a * (v - mem)
            f = Spike.apply(mem - self.thr)
            mem = mem - self.thr * f
            y = torch.where(self.typ > 0, f, y)
        return y, mem

    def votes(self, x, m):
        v = ((1 - self.q) * x + self.q * m)[:, self.voter]
        return torch.exp(self.g) * torch.zeros(len(x), self.C).index_add(1, self.vote, v) / self.div + self.none

    def forward(self, X):
        k, s = self.begin(len(X))
        m = 0
        for q in range(X.shape[1]):
            s = self.step(X[:, q], k, s)
            m = m + s[0]
        return self.votes(s[0], m / X.shape[1])

    def act(self, u, k, s, ticks):
        """One step of a moving agent: `ticks` net steps on the same input -> vote per action (its value), state."""
        m = 0
        for _ in range(ticks):
            s = self.step(u, k, s)
            m = m + s[0]
        return self.votes(s[0], m / ticks), s

    def after_step(self):
        """Selfish synapses hold in training too: an HN over its cap shrinks all its synapses together."""
        if self.cap < 1e17:
            with torch.no_grad():
                tot = torch.zeros(self.N).index_add(0, self.tgt, self.w.abs())
                self.w *= (self.cap / tot.clamp(min=1e-9)).clamp(max=1)[self.tgt]


class GRU(torch.nn.Module):
    def __init__(self, D, C, H):
        super().__init__()
        self.f, self.g = torch.nn.GRU(D, H, batch_first=True), torch.nn.Linear(2 * H, C)

    def forward(self, X):
        z = self.f(X)[0]
        return self.g(torch.cat([z[:, -1], z.mean(1)], 1))

    def begin(self, n):
        return None, (torch.zeros(n, self.f.hidden_size),)

    def act(self, u, k, s, ticks):
        h = self.f(u[:, None], s[0][None])[0][:, 0]
        return self.g(torch.cat([h, h], 1)), (h,)


def shuffled(st, seed):
    """CONTROL: same N, links per HN, set of weights, votes, biases, leaks; the source of every link and the place of every weight are redrawn."""
    r, st = np.random.default_rng(seed), list(st)
    src, tgt, M = st[0].copy(), st[1], len(st[-1])
    for i in np.unique(tgt):
        k = np.flatnonzero(tgt == i)
        src[k] = r.permutation(M)[:len(k)]
    st[0], st[2] = src, r.permutation(st[2])
    return tuple(st)


def train(net, d, lr, seed, at, batch=32):
    """-> {step: (validation, TEST) accuracy} at the training steps `at`; the same batches for every net with this seed."""
    r, out = np.random.default_rng([seed, 21]), {}
    opt = torch.optim.Adam(net.parameters(), lr)
    acc = lambda k: float((net(torch.as_tensor(d["X" + k][:1000])).argmax(1).numpy() == d["y" + k][:1000]).mean())  # noqa: E731
    for k in range(max(at) + 1):
        if k in at:
            with torch.no_grad():
                out[k] = (acc("v"), acc("t"))
        q = r.integers(0, len(d["y"]), batch)
        loss = torch.nn.functional.cross_entropy(net(torch.as_tensor(d["X"][q])), torch.as_tensor(d["y"][q]))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        if hasattr(net, "after_step"):
            net.after_step()
    return out


def fwd_ops(st, T, n_act=1):
    """Forward ops of one clip, counted as in the game but with every synapse at the full 2 ops (training is dense in time, spikes or not) + the cap."""
    N, M = len(st[5]), len(st[-1])
    return T * (2.0 * len(st[2]) + (5.0 + 2.0 * n_act) * N + 2.0 * (M - N)) + 4 * len(st[2]) / 96


def budget_curve(net, d, lr, seed, spent, per_clip, budgets, parts, batch=32):
    """Accuracy on `parts` at each TOTAL cost in `budgets` (ops). `spent`: what development with its reward and learning has cost already. A training batch costs 3 x its forward pass
    (forward + backward). A net whose development alone costs more than a budget scores a guess (1 / answers) there."""
    r, C = np.random.default_rng([seed, 21]), d["C"]
    opt = torch.optim.Adam(net.parameters(), lr)
    out, steps = [], 0
    for B in budgets:
        if spent > B:
            out.append([1.0 / C] * len(parts))
            continue
        while spent + 3 * batch * per_clip <= B:
            q = r.integers(0, len(d["y"]), batch)
            loss = torch.nn.functional.cross_entropy(net(torch.as_tensor(d["X"][q])), torch.as_tensor(d["y"][q]))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            if hasattr(net, "after_step"):
                net.after_step()
            spent += 3 * batch * per_clip
            steps += 1
        with torch.no_grad():
            out.append([float((net(torch.as_tensor(X)).argmax(1).numpy() == y).mean()) for X, y in parts])
    return np.array(out), steps


def gru_ops(D, H, C, T):
    """Forward ops of a GRU for one clip: three gates (H x (D + H) weights, 2 ops each, + about 5 per unit) and the readout."""
    return T * (3 * H * (2 * (D + H) + 5) + 6 * H) + 4 * H * C


def agent_curve(net, name, lr, seed, life, spent, per_step, budgets, explore, ticks, n_env=16, L=20, gamma=0.99, lam=0.9):
    """Mean return per episode (undivided) at each TOTAL cost in `budgets`, for an agent trained by backprop: values = votes, Q(lambda) targets, 16 copies of the task at once, 20 steps
    per batch, state kept between batches. The same trainer for the grown nets and the GRU. A batch costs 3 x its forward passes + the one that looks ahead. None where development alone
    costs more than the budget. Second result: batches; third: env steps of the tests (not charged)."""
    e, D, A, limit, div = V.ENVS[name]
    r, opt = np.random.default_rng([seed, 22]), torch.optim.Adam(net.parameters(), lr)
    S, G, U = np.zeros((n_env, 8)), np.zeros((n_env, 19, 19), np.int64), np.zeros((n_env, D))
    rew, end = np.zeros(n_env), np.zeros(n_env, np.int64)
    V.start_all(e, S, G, U, life, seed)
    _, s = net.begin(n_env)
    out, batches, tests = [], 0, 0
    f = lambda: torch.as_tensor(U, dtype=torch.float32)  # noqa: E731
    for B in budgets:
        if spent > B:
            out.append(None)
            continue
        while spent + (3 * L + 1) * n_env * per_step <= B:
            k, _ = net.begin(n_env)
            s = tuple(x.detach() for x in s)
            q, R, E, best = [], [], [], []
            for _ in range(L):
                v, s = net.act(f(), k, s, ticks)
                a = np.where(r.random(n_env) < explore, r.integers(0, A, n_env), v.detach().numpy().argmax(1))
                best.append(v.detach().max(1)[0].numpy())
                q.append(v[torch.arange(n_env), torch.as_tensor(a)])
                V.step_all(e, S, G, U, a, limit, life, rew, end)
                R.append(rew / div)
                E.append(end.copy())
                go = torch.as_tensor(end == 0, dtype=torch.float32)[:, None]
                s = tuple(x * go for x in s)
            with torch.no_grad():
                best.append(net.act(f(), k, s, ticks)[0].max(1)[0].numpy())
            g, y = best[L], np.zeros((L, n_env))
            for t in range(L - 1, -1, -1):
                g = R[t] + gamma * (E[t] == 0) * ((1 - lam) * best[t + 1] + lam * g)
                y[t] = g
            loss = torch.nn.functional.smooth_l1_loss(torch.stack(q), torch.as_tensor(y, dtype=torch.float32))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            if hasattr(net, "after_step"):
                net.after_step()
            spent += (3 * L + 1) * n_env * per_step
            batches += 1
        with torch.no_grad():                                # test: the first episode of 16 new copies, best action
            S2, G2, U2, r2, e2 = S * 0, G * 0, U * 0, rew * 0, end * 0
            V.start_all(e, S2, G2, U2, life, seed + 1000003)
            k, s2 = net.begin(n_env)
            ret, on = np.zeros(n_env), np.ones(n_env)
            while on.any():
                v, s2 = net.act(torch.as_tensor(U2, dtype=torch.float32), k, s2, ticks)
                V.step_all(e, S2, G2, U2, v.numpy().argmax(1), limit, life, r2, e2)
                ret += on * r2
                on *= e2 == 0
                tests += n_env
            out.append(ret.mean())
            V.start_all(e, S2, G2, U2, life, seed + 2000003 + batches)     # training goes on with its own random numbers
    return out, batches, tests
