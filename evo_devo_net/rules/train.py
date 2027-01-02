"""Training after development: the grown net runs its own evolved STEP program; backprop through time on what the GRU control also trains (all its numbers): synapse places STEP reads, HN start states,
constants of STEP, one gain. Same optimiser, loss, clipping, batches and steps as the GRU (answer/train.py: budget_curve, agent_curve)."""
import numba as nb
import numpy as np
import torch

from ..answer import envs as V
from ..answer.train import GRU, Spike, agent_curve, gru_ops  # noqa: F401
from .engine import reach, squares
from .genome import HP, OPS

LIM, GAIN = 50.0, 5.0


FM = {"reassoc", "contract", "nsz"}                          # may reorder sums; NaN and inf stay what they are


@nb.njit(fastmath=FM)
def _sum(ptr, col, v, X, Y):
    B = X.shape[1]
    for i in range(len(ptr) - 1):
        y = Y[i]
        for e in range(ptr[i], ptr[i + 1]):
            x, a = X[col[e]], v[e]
            for b in range(B):
                y[b] += a * x[b]


@nb.njit(fastmath=FM)
def _sum_back(ptr, col, v, X, G, R, gv):
    B = X.shape[1]
    for i in range(len(ptr) - 1):
        g = G[i]
        for e in range(ptr[i], ptr[i + 1]):
            x, r, a, s = X[col[e]], R[col[e]], v[e], np.float32(0)
            for b in range(B):
                s += x[b] * g[b]
            for b in range(B):
                r[b] += a * g[b]
            gv[e] = s


class Sum(torch.autograd.Function):
    """y[clip, i] = sum over the synapses e of i of v[e] * x[clip, col[e]], and its exact gradient. Only faster than index_add; the maths is the same."""
    @staticmethod
    def forward(c, x, v, ptr, col):
        X, c.v, c.ptr, c.col = np.ascontiguousarray(x.detach().numpy().T), v.detach().numpy(), ptr, col
        Y = np.zeros((len(ptr) - 1, X.shape[1]), np.float32)
        _sum(ptr, col, c.v, X, Y)
        c.X = X
        return torch.from_numpy(np.ascontiguousarray(Y.T))

    @staticmethod
    def backward(c, g):
        r, gv = np.zeros_like(c.X), np.zeros(len(c.col), np.float32)
        _sum_back(c.ptr, c.col, c.v, c.X, np.ascontiguousarray(g.numpy().T), r, gv)
        return torch.from_numpy(np.ascontiguousarray(r.T)), torch.from_numpy(gv), None, None


def by(i, j, n):
    """Synapses sorted by end i of n: order, where each i starts, their other end j."""
    o = np.argsort(i, kind="stable")
    return torch.as_tensor(o), np.r_[0, np.cumsum(np.bincount(i, minlength=n))].astype(np.int64), j[o].astype(np.int64)


class Net(torch.nn.Module):
    def __init__(self, net, r, C, D):
        super().__init__()
        H, S, src, tgt, G = net[:5]
        t = lambda x: torch.as_tensor(np.array(x), dtype=torch.float32)  # noqa: E731
        self.I, K = r["STEP"]
        m = r["misc"]
        self.D, self.N, self.C, self.ticks, self.power, self.near = D, len(H) - D, C, int(m[3]), float(m[11]), (float(m[12]), float(r["space"][0]))
        self.pos, self.same = H, {}                          # where the HNs sit: only `near` uses it, training never moves them
        self.K, self.far = torch.nn.Parameter(t(K)), [float(x) for x in K[:, 0]]     # how far `near` looks: a rule, training leaves it
        self.g = torch.nn.Parameter(t(np.log(GAIN)))
        self.src, self.tgt = torch.as_tensor(src.copy()), torch.as_tensor(tgt.copy())
        used = sorted({int(q[3]) for q in self.I if OPS[q[0]] in ("in", "out")} - {1})
        self.S = torch.nn.ParameterDict({str(b): torch.nn.Parameter(t(S[:, b])) for b in used})
        H0 = H.copy()
        for q in range(HP):                                  # what a clip or episode starts from
            if r["reset"][q] and q not in (2, 4):
                H0[:, q] = r["birth"][q]
        self.opt, self.moves = t(H0[:, 2]), any(int(q[1]) == 2 and OPS[q[0]] != "off" for q in self.I)
        self.H0 = torch.nn.ParameterList([torch.nn.Parameter(t(H0[:, q]), requires_grad=q not in (2, 3, 4)) for q in range(HP)])
        self.G = t(np.r_[G[0], 0, 0, 0, G[4:]])
        self.mask = None
        self.dense = self.N * (self.D + self.N) <= 4 * len(src)
        self.lists = {} if self.dense else {"in": by(np.array(tgt), np.array(src), self.N), "out": by(np.array(src), np.array(tgt), self.D + self.N)}

    def collect(self, op, x, b, W, far):
        M, D, N = self.D + self.N, self.D, self.N
        if op == "in":
            y = x @ W[op, b].T if self.dense else Sum.apply(x, W[op, b], *self.lists[op][1:])
            return torch.cat([torch.zeros(len(x), D), y], 1)
        if op == "out":
            return x[:, D:] @ W[op, b] if self.dense else Sum.apply(x[:, D:], W[op, b], *self.lists[op][1:])
        if op == "all":
            return x[:, D:].mean(1, keepdim=True).expand(-1, M)
        if far not in self.same:                             # near: the others in its square of the grid
            of = torch.as_tensor(squares(self.pos, D, N, reach(self.near[0], far, self.near[1]))[2])
            self.same[far] = of, torch.bincount(of)
        of, n = self.same[far]
        z = x[:, D:]
        y = (torch.zeros(len(x), len(n), dtype=z.dtype).index_add(1, of, z)[:, of] - z) / (n[of] - 1).clamp(min=1)
        return torch.cat([torch.zeros(len(x), D, dtype=z.dtype), y], 1)

    def w(self, b):
        return self.S[str(b)] if b != 1 else torch.ones(len(self.src))

    def begin(self, n):
        W = {}
        for q in self.I:
            op, b = OPS[q[0]], int(q[3])
            if op in ("in", "out"):
                W[op, b] = torch.zeros(self.N, self.D + self.N).index_put((self.tgt, self.src), self.w(b)) if self.dense else self.w(b)[self.lists[op][0]]
        return W, tuple(torch.zeros(n, self.D + self.N) for _ in range(HP))     # the state is kept as the distance from the start state

    def step(self, u, W, H):
        """One net step on the list of places H."""
        n = len(u)
        put = lambda y, to: torch.cat([u, y[:, self.D:]], 1) if to == 0 else y  # noqa: E731
        H = list(H)
        H[0] = torch.cat([u, H[0][:, self.D:]], 1)
        for (op, to, a, b), (c1, c2), far in zip(self.I.tolist(), self.K, self.far):
            op = OPS[op]
            if to in (3, 4) or op == "off":
                continue
            if op in ("in", "out", "near", "all"):
                y = self.collect(op, H[a], b, W, far)
            elif op == "glob":
                y = self.G[a].expand(n, self.D + self.N)
            else:
                x, z = H[a], H[b]
                if op == "lin": y = c1 * x + c2 * z  # noqa: E701
                elif op == "mul": y = c1 * x * z  # noqa: E701
                elif op == "div": y = c1 * x / (z.abs() + c2.abs() + 1e-2)  # noqa: E701
                elif op == "min": y = torch.minimum(x, z)  # noqa: E701
                elif op == "max": y = torch.maximum(x, z)  # noqa: E701
                elif op == "abs": y = c1 * x.abs()  # noqa: E701
                elif op == "tanh": y = torch.tanh(c1 * x + c2)  # noqa: E701
                elif op == "clip": y = (c1 * x + c2).clamp(0, 1)  # noqa: E701
                elif op == "sin": y = torch.sin(c1 * x + c2)  # noqa: E701
                elif op == "exp": y = torch.exp((c1 * x + c2).clamp(max=4.0))  # noqa: E701
                elif op == "log": y = c1 * torch.log(x.abs() + 1e-6)  # noqa: E701
                elif op == "step": y = Spike.apply(x - c1 * z - c2)  # noqa: E701
                elif op == "mix": y = H[to] + (x - H[to]) * torch.sigmoid(c1)  # noqa: E701
                elif op == "copy": y = x  # noqa: E701
                elif op == "const": y = c1.expand(n, self.D + self.N)  # noqa: E701
                else: y = torch.zeros(n, self.D + self.N)  # noqa: E701     noise: none in training
            H[to] = put(y.clamp(-LIM, LIM), to)
        if self.mask is not None:                            # scoring only (effective number of HNs)
            for q in (0, 1):
                H[q] = torch.cat([H[q][:, :self.D], H[q][:, self.D:] * self.mask], 1)
        return H

    def votes(self, H):
        o = (H[2] if self.moves else self.opt.expand(len(H[1]), -1))[:, self.D:].detach()
        on = (o >= 0).float()
        k = o.clamp(min=0).long() % self.C
        z = torch.zeros(len(o), self.C)
        n = z.scatter_add(1, k, on)
        v = torch.exp(self.g) * z.scatter_add(1, k, H[1][:, self.D:] * on) / n.clamp(min=1) ** self.power
        return torch.where(n > 0, v, v.detach().min(1, keepdim=True)[0] - 5)      # an option nobody votes for is not answered

    def run(self, u, W, s, ticks):
        H = [x + h for x, h in zip(s, self.H0)]
        for _ in range(ticks):
            H = self.step(u, W, H)
        return H

    def forward(self, X):
        W, s = self.begin(len(X))
        H = [x + h for x, h in zip(s, self.H0)]
        for q in range(X.shape[1]):
            for _ in range(self.ticks):
                H = self.step(X[:, q], W, H)
        return self.votes(H)

    def act(self, u, W, s, ticks):
        H = self.run(u, W, s, self.ticks)
        return self.votes(H), tuple(x - h for x, h in zip(H, self.H0))


MEM = 1.5e9                                                   # numbers x 4 bytes one piece of a batch may hold for the backward pass


def piece(net, L):
    """Clips of L inputs that fit in MEM at once in training, bytes per clip. Synapses hold nothing per clip (their gradient is summed over the clips of a piece)."""
    per = 4.0 * L * net.ticks * 8 * len(net.I) * (net.D + net.N)
    return int(max(1, MEM // per)), per


def look(net):
    """Clips scored at once without a gradient: only the places of the HNs are in memory."""
    return int(max(1, min(300, MEM // (4.0 * 3 * HP * (net.D + net.N)))))


def clips_curve(net, d, lr, seed, points, parts, batch=32, most=1e18, ops=0.0):
    """budget_curve of the GRU control (same batches, loss, Adam, clipping), for nets of any size: a batch goes through in pieces and the gradients add up, which is the same gradient.
    Scores on `parts` at the training steps `points`. Safety stop: training ends when its ops would pass `most`; the later points then keep the last score. -> scores, steps, stopped."""
    r, k, out, steps, stop = np.random.default_rng([seed, 21]), piece(net, d["X"].shape[1])[0], [], 0, False
    opt = torch.optim.Adam(net.parameters(), lr)
    for B in points:
        fresh = not out or steps < B
        while steps < B and not stop:
            if (steps + 1) * 3 * batch * ops > most:
                stop = True
                break
            q = r.integers(0, len(d["y"]), batch)
            opt.zero_grad()
            for j in range(0, batch, k):
                i = q[j:j + k]
                (torch.nn.functional.cross_entropy(net(torch.as_tensor(d["X"][i])), torch.as_tensor(d["y"][i]), reduction="sum") / batch).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            steps += 1
            fresh = True
        if fresh and not (stop and out and steps == last):
            with torch.no_grad():
                h = look(net)
                out.append([float(np.mean(np.concatenate([net(torch.as_tensor(X[j:j + h])).argmax(1).numpy() for j in range(0, len(X), h)]) == y)) for X, y in parts])
            last = steps
        else:
            out.append(out[-1])
    return np.array(out), steps, stop


def share(c):
    """(sum c)^2 / sum c^2, scaled first so that huge values do not overflow to NaN."""
    if not c.max() > 1e-6:
        return 0.0
    c = np.asarray(c, float) / float(c.max())
    return float(c.sum() ** 2 / (c ** 2).sum())


def effective(net, X=None, name=None, life=None, seed=0, each=False):
    """Effective number of HNs, (sum c)^2 / sum c^2; c: how much the pull of an HN on the given answer varies over clips (output x its effect). Scoring only."""
    B = len(X) if X is not None else 16
    k = piece(net, X.shape[1] if X is not None else 10)[0]
    if k < B:                                                # large nets: in pieces, or on fewer copies of an agent's task
        if X is None:
            B = max(2, k)
        else:
            c = np.nan_to_num(np.concatenate([effective(net, X[j:j + k], each=None) for j in range(0, B, k)]).std(0))
            return c if each else share(c)
    net.mask = torch.ones(B, net.N, requires_grad=True)
    if X is not None:
        v = net(torch.as_tensor(X)).max(1)[0].sum()
    else:
        e, D, A, limit, div = V.ENVS[name]
        S, G, U, r, end, v = np.zeros((B, 8)), np.zeros((B, 19, 19), np.int64), np.zeros((B, D)), np.zeros(B), np.zeros(B, np.int64), 0
        V.start_all(e, S, G, U, life, seed)
        k, s = net.begin(B)
        rng = np.random.default_rng(seed)
        for _ in range(10):
            q, s = net.act(torch.as_tensor(U, dtype=torch.float32), k, s, 1)
            v = v + q.max(1)[0].sum()
            V.step_all(e, S, G, U, rng.integers(0, A, B), limit, life, r, end)
    if not v.requires_grad:
        net.mask = None
        return np.zeros((B, net.N)) if each is None else np.zeros(net.N) if each else 0.0
    g = torch.autograd.grad(v, net.mask, allow_unused=True)[0]
    net.mask = None
    if each is None:
        return np.nan_to_num(g.numpy()) if g is not None else np.zeros((B, net.N))
    c = np.nan_to_num(g.numpy().std(0)) if g is not None else np.zeros(net.N)
    if each:
        return c
    return share(c)
