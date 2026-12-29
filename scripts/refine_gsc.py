"""Regime A on GSC: SHORT BPTT of a grown TRY-AND-KEEP net (after development; allowed by CLAUDE.md "Direction" and the user).
Development and genome are untouched. Trained: the synapses development made (recurrent, input), biases, linear readout.
Fixed: topology, leaks. Readout starts from the ridge solution, so epoch 0 = the dev-only score.
Arms: grown | CONTROL sparse (scripts/sparse_random_control.randomise: same N and per-HN counts, random partners and weights;
setting by validation before backprop). Same clips, batch order, optimiser, epochs. Epoch chosen by validation, TEST logged per
epoch, never used to choose. Ops counted: 3 x forward of the sparse net + readout, plus the ridge fit; ES and development apart.
Usage: OMP_NUM_THREADS=1 python scripts/refine_gsc.py --run runs/trykeep/ES_gsc_fitA_s5.log --log runs/trykeep/REFINE_gsc_fitA_s5.log"""
import argparse
import copy
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sparse_random_control as R  # noqa: E402
from evo_devo_net.devnet import game as G  # noqa: E402
from evo_devo_net.tasks2 import gsc as M  # noqa: E402

GAIN, SEED = 10.0, 7171
F32 = torch.float32


class Net(torch.nn.Module):
    def __init__(self, net):
        super().__init__()
        A = np.flatnonzero(net.alive)
        idx = np.full(net.cap + 1, -1)
        idx[A] = np.arange(len(A))
        S, self.n = idx[net.src[A]], len(A)
        r, j = np.nonzero(S >= 0)
        ri, ci = np.nonzero(net.wu[A])
        self.r, self.c, self.ri, self.ci = map(torch.tensor, (r, S[r, j], ri, ci))
        t = lambda x: torch.nn.Parameter(torch.tensor(np.asarray(x), dtype=F32))  # noqa: E731
        self.w, self.wu, self.b = t(net.w[A][r, j]), t(net.wu[A][ri, ci]), t(net.b[A])
        self.a = torch.tensor(np.asarray(net.a[A]), dtype=F32)
        self.out = torch.nn.Linear(2 * self.n, M.NCLS)

    def feats(self, U):
        n = self.n
        W = torch.zeros(n, n).index_put((self.r, self.c), self.w, accumulate=True).T
        D = U @ torch.zeros(n, U.shape[2]).index_put((self.ri, self.ci), self.wu).T + self.b
        x, tot = torch.zeros(len(U), n), 0.0
        for d in D.unbind(1):
            x = (1 - self.a) * x + self.a * torch.tanh(x @ W + d)
            tot = tot + x
        return torch.cat([x, tot / U.shape[1]], 1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--log", required=True)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--check", action="store_true", help="torch = numpy forward, seconds per step; no TEST")
    a = p.parse_args()
    torch.set_num_threads(1)
    X, y, _, Xt, yt = M.data5()
    y, yt = np.asarray(y, np.int64), np.asarray(yt)
    fp, vp = M.pools()
    ten = lambda Q, i: torch.tensor(np.asarray(Q[i], np.float32))  # noqa: E731
    base = R.grow(a.run)
    assert not (base.nm or base.cfg.gate_syn or base.ig), "plain neuron only"
    if a.check:
        m, U = Net(base), ten(X, fp[:64])
        q = R.G.shd_query(base)
        base.frozen_flag = True
        print("max |torch - numpy|", np.abs(m.feats(U).detach().numpy() - q[0](U.numpy())).max(), "fwd/step", q[1])
        t = time.time()
        for _ in range(5):
            m.out(m.feats(U)).sum().backward()
        return print(f"{(time.time() - t) / 5:.3f} s per train step of 64; steps per epoch {len(fp) // 64}")
    f = open(a.log, "a")

    def say(s):
        print(s, flush=True)
        f.write(s + "\n")
        f.flush()
    fi = np.sort(np.random.default_rng(M.GSC_SEED).choice(fp, M.N_FIT_TEST, replace=False))
    acc = lambda Q, z: float((Q.argmax(1).numpy() == z).mean())  # noqa: E731

    def feats(m, Q, idx):
        with torch.no_grad():
            return torch.cat([m.feats(ten(Q, idx[i:i + 500])) for i in range(0, len(idx), 500)])

    def ridge(m):
        """Readout from the ridge fit, alpha by validation -> (acc_val, ops)."""
        F, Fv = feats(m, X, fi).double(), feats(m, X, vp).double()
        mu, Y = F.mean(0), torch.nn.functional.one_hot(torch.tensor(y[fi]), M.NCLS).double()
        ev, V = torch.linalg.eigh((F - mu).T @ (F - mu))
        B, best = V.T @ ((F - mu).T @ (Y - Y.mean(0))), (-1,)
        for al in 10.0 ** np.arange(-9, 1.0):
            W = V @ (B / (ev.clamp(min=0) + al * ev[-1])[:, None])
            v = acc((Fv - mu) @ W, y[vp])
            if v > best[0]:
                best = (v, W)
        with torch.no_grad():
            m.out.weight.copy_((GAIN * best[1].T).float())
            m.out.bias.copy_((GAIN * (Y.mean(0) - mu @ best[1])).float())
        return best[0], 2 * len(fi) * F.shape[1] ** 2 + 10 * F.shape[1] ** 3

    def arm(name, net):
        torch.manual_seed(SEED)
        rng, m, t0 = np.random.default_rng(SEED), Net(net), time.time()
        net.frozen_flag = True
        fwd = (G.shd_query(net)[1] + 2 * m.n) * M.T_BINS
        v, ops = ridge(m)
        ops += fwd * len(fi)
        hist = [(v, acc(m.out(feats(m, Xt, np.arange(len(yt)))), yt), 0, ops)]
        head = f"{name} N {m.n} E {len(m.w)} E_in {len(m.wu)} lr {a.lr:g}"
        say(f"{head} | epoch 0 (ridge, no backprop) acc_val {v:.4f} acc_test {hist[0][1]:.4f} ops {ops:.3g}")
        opt = torch.optim.Adam(m.parameters(), lr=a.lr)
        for ep in range(1, a.epochs + 1):
            o, ls = rng.permutation(fp), []
            for i in range(0, len(o) - 63, 64):
                j = np.sort(o[i:i + 64])
                loss = torch.nn.functional.cross_entropy(m.out(m.feats(ten(X, j))), torch.tensor(y[j]))
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step()
                ls.append(loss.item())
            ops += 3 * 64 * len(ls) * (fwd + 2 * m.out.weight.numel())
            with torch.no_grad():
                v, te = acc(m.out(feats(m, X, vp)), y[vp]), acc(m.out(feats(m, Xt, np.arange(len(yt)))), yt)
            hist.append((v, te, ep, ops))
            say(f"  {name} epoch {ep} loss {np.mean(ls):.3f} acc_val {v:.4f} acc_test {te:.4f} ops {ops:.3g} | {time.time() - t0:.0f}s")
        b = max(hist, key=lambda h: h[0])
        say(f"FINAL {head} best-by-val epoch {b[2]} acc_val {b[0]:.4f} acc_test {b[1]:.4f} ops {b[3]:.3g} | before {hist[0][1]:.4f}")
        return hist[0][1], b[1]
    say(f"refine_gsc run {a.run} lr {a.lr:g} epochs {a.epochs} | GRU H128 CONTROL: 0.7503 at 9.9e11 ops, 0.8871 at 8.9e12")
    g = arm("grown", copy.deepcopy(base))
    nets = [R.randomise(copy.deepcopy(base), c, 0) for c in R.CFGS]
    vs = [ridge(Net(n))[0] for n in nets]
    s = arm(f"CONTROL sparse (setting {int(np.argmax(vs))})", nets[int(np.argmax(vs))])
    say(f"RESULT refine_gsc grown {g[0]:.4f} -> {g[1]:.4f} | CONTROL sparse {s[0]:.4f} -> {s[1]:.4f} | grown - sparse before "
        f"{g[0] - s[0]:+.4f} after {g[1] - s[1]:+.4f}")


if __name__ == "__main__":
    main()
