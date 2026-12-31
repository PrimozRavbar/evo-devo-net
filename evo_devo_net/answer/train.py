"""Training after development (regime A): the grown net exactly as it is (same links, weights, biases, leaks, votes, adaptation), then backprop through time on its existing
synapses, biases and leaks. No readout is added: the answer stays the mean vote per option (times one trained gain). Development itself has no backprop."""
import numpy as np
import torch

torch.set_num_threads(1)


class Net(torch.nn.Module):
    def __init__(self, st, genes, C):
        super().__init__()
        src, tgt, w, _, vote, b, la, _, _, va, mm = st
        N, M = len(b), len(mm)
        self.D, self.N, self.C, self.q = M - N, N, C, float(genes[8])
        t = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32)  # noqa: E731
        W, mask = np.zeros((N, M)), np.zeros((N, M))
        np.add.at(W, (tgt, src), w)
        mask[tgt, src] = 1
        self.W, self.b, self.la, self.g = [torch.nn.Parameter(t(x)) for x in (W, b, la, np.log(5.0))]
        self.mask, self.off = t(mask), t(genes[9] * mm)
        self.gain = t((va + 1e-3) ** (-0.5 * genes[10]))
        V = np.zeros((C, N))
        for c in range(C):
            i = vote == c
            V[c, i] = 1 / max(i.sum(), 1)
        self.V, self.none = t(V), t([0.0 if (vote == c).any() else -5.0 for c in range(C)])     # an option nobody votes for is not answered

    def forward(self, X):
        W, a = self.W * self.mask, torch.sigmoid(self.la)
        x, m = torch.zeros(len(X), self.N), 0
        u = (X - self.off[:self.D]) * self.gain[:self.D] @ W[:, :self.D].T + self.b
        R, o, g = W[:, self.D:].T, self.off[self.D:], self.gain[self.D:]
        for k in range(X.shape[1]):
            x = x + a * (torch.tanh(u[:, k] + ((x - o) * g) @ R) - x)
            m = m + x
        return torch.exp(self.g) * ((1 - self.q) * x + self.q * m / X.shape[1]) @ self.V.T + self.none


class GRU(torch.nn.Module):
    def __init__(self, D, C, H):
        super().__init__()
        self.f, self.g = torch.nn.GRU(D, H, batch_first=True), torch.nn.Linear(2 * H, C)

    def forward(self, X):
        z = self.f(X)[0]
        return self.g(torch.cat([z[:, -1], z.mean(1)], 1))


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
    return out
