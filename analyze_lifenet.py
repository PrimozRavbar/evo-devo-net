"""Analysis of G2 thetas on held-out lives (split 'test'): per-pull log of action, reward, motor
logits, callers, ops, bias/leak changes, synapse edits; regret around the reversal; motor-bias vs c_i;
arm-order-swap check (same lives with the two arms' p and U columns swapped).
Usage: python analyze_lifenet.py runs/lifenet/screen_g2v2_rev_s0_theta.npy [...] --out runs/lifenet/analysis.txt"""
import argparse

import numpy as np

from evo_devo_net.lifenet import env as E
from evo_devo_net.lifenet import game as G

TEST_SEED = 777


class Swapped(E.Bandit):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.p, self.U = self.p[:, :, ::-1].copy(), self.U[:, :, ::-1].copy()
        self.best = self.p.max(2)


def analyse(path, L, out):
    cfg = G.Cfg()
    th = np.load(path)
    rows = []
    lay = G.Layout(cfg)
    outs = lay.out

    def hook(e):
        st = e["st"]
        db = st.bias != e["bias"]
        dl = st.leak != e["leak"]
        dw = (st.w != e["w"]) & st.fill & e["fill"]
        rows.append(dict(t=e["t"], a=e["a"].copy(), r=e["r"].copy(), d=e["d"].copy(),
                         lg=e["logits"].copy(), cl=e["cl"], cc=e["cc"], op=e["op"],
                         sleep=e["sleep"], db=db, dl=dl, ndw=dw.sum(), bias=st.bias.copy(),
                         c=st.c.copy(), x=st.x.copy(), E=st.fill.sum((1, 2))))

    env = E.Bandit(L, cfg.task, cfg.k, TEST_SEED, "test")
    res = G.run_lives(th, cfg, TEST_SEED, L, split="test", hook=hook)
    T = env.T
    A = np.stack([r["a"] for r in rows], 1)                                   # (L, T)
    best = env.p.argmax(2)                                                    # (L, T)
    reg = env.best - np.take_along_axis(env.p, A[:, :, None], 2)[:, :, 0]
    sw = env.swap
    pr = lambda s: out.write(s + "\n") or print(s)
    pr(f"== {path}  L={L} test lives: regret {res['regret_mean']:.2f}  N {res['N']:.1f} E {res['E']:.2f} "
       f"calls {res['calls']:.0f} syn edits/life {res['edits']:.2f}")
    rel = np.arange(T)[None] - sw[:, None]
    pb = (A == best)
    bins = [(-200, -60), (-60, -20), (-20, 0), (0, 10), (10, 20), (20, 40), (40, 200)]
    pr("P(best arm) by pull rel. to swap: " + " ".join(
        f"[{a},{b}) {pb[(rel >= a) & (rel < b)].mean():.2f}" for a, b in bins))
    pre_reg = np.array([reg[i, :sw[i]].sum() for i in range(L)])
    post_reg = np.array([reg[i, sw[i]:].sum() for i in range(L)])
    npre, npost = sw.mean(), (T - sw).mean()
    pr(f"regret before swap {pre_reg.mean():.2f} ({pre_reg.mean() / npre:.3f}/pull)  after {post_reg.mean():.2f} "
       f"({post_reg.mean() / npost:.3f}/pull); random = 0.300/pull")
    # who calls, which ops
    ops_out = np.zeros(G.N_OPS, int)
    ops_hid = np.zeros(G.N_OPS, int)
    for r in rows:
        if len(r["op"]):
            o = np.isin(r["cc"], outs)
            np.add.at(ops_out, r["op"][o], 1)
            np.add.at(ops_hid, r["op"][~o], 1)
    pr("ops motor  " + " ".join(f"{n} {v}" for n, v in zip(G.OPS, ops_out)))
    pr("ops hidden " + " ".join(f"{n} {v}" for n, v in zip(G.OPS, ops_hid)))
    # motor bias changes vs c_i at the call
    cb, nb, ob, xb = [], [], [], []
    for k, r in enumerate(rows):
        for l, c, o in zip(r["cl"], r["cc"], r["op"]):
            if c in outs and o == G.SET_BIAS:
                prev = rows[k - 1]["bias"][l, c] if k else 0.0
                cb.append(r["c"][l, c]); nb.append(r["bias"][l, c]); ob.append(prev); xb.append(r["x"][l, c])
    cb, nb, ob = map(np.array, (cb, nb, ob))
    if cb.size > 2:
        pr(f"motor SET_BIAS n={cb.size}: corr(new bias, c_i) {np.corrcoef(nb, cb)[0, 1]:+.2f}  "
           f"corr(new-old, c_i) {np.corrcoef(nb - ob, cb)[0, 1]:+.2f}  mean|bias| {np.abs(nb).mean():.2f}")
    # motor bias difference tracks the best arm?
    B = np.stack([r["bias"][:, outs] for r in rows], 1)                     # (L, T, k)
    LG = np.stack([r["lg"] for r in rows], 1)
    sgn = np.where(best == 0, 1, -1)
    pr(f"(bias0-bias1)*sign(best=0): mean {((B[..., 0] - B[..., 1]) * sgn).mean():+.3f}; "
       f"(logit0-logit1)*sign: before swap {((LG[..., 0] - LG[..., 1]) * sgn)[rel < 0].mean():+.3f} "
       f"after+20 {((LG[..., 0] - LG[..., 1]) * sgn)[rel >= 20].mean():+.3f}")
    Es = np.stack([r["E"] for r in rows], 1)
    pr(f"E per life at pull 10/100/199: {Es[:, 10].mean():.2f}/{Es[:, 100].mean():.2f}/{Es[:, -1].mean():.2f}; "
       f"synapse edits total {sum(r['ndw'] for r in rows)}")
    # life 0 trace, first 30 pulls after swap
    i = 0
    s = sw[i]
    pr(f"life 0 swap {s}, best before {best[i, 0]}: pulls swap-5..swap+25 a=" +
       "".join(str(v) for v in A[i, s - 5:s + 25]) + " r=" + "".join(str(int(v)) for v in
                                                                     np.stack([r['r'] for r in rows], 1)[i, s - 5:s + 25]))
    pr("  motor bias over same pulls: " + " ".join(f"{B[i, t, 0] - B[i, t, 1]:+.1f}" for t in range(s - 5, s + 25, 3)))
    # arm-order swap check on more lives (no hook)
    n2 = 1000
    a0 = G.run_lives(th, cfg, TEST_SEED, n2, split="test")
    Gb = G.Bandit
    G.Bandit = Swapped
    try:
        a1 = G.run_lives(th, cfg, TEST_SEED, n2, split="test")
    finally:
        G.Bandit = Gb
    pr(f"arm-order swap check ({n2} lives): regret orig {a0['regret_mean']:.2f}+-{a0['regret'].std() / np.sqrt(n2):.2f} "
       f"swapped {a1['regret_mean']:.2f}+-{a1['regret'].std() / np.sqrt(n2):.2f}")
    e0 = E.Bandit(n2, cfg.task, cfg.k, TEST_SEED, "test")
    hi0 = e0.p[:, 0, 0] > e0.p[:, 0, 1]
    pr(f"  orig regret | arm0 best first {a0['regret'][hi0].mean():.2f}  arm1 best first {a0['regret'][~hi0].mean():.2f}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("thetas", nargs="+")
    p.add_argument("--lives", type=int, default=50)
    p.add_argument("--out", default="runs/lifenet/analysis_g2v2.txt")
    a = p.parse_args()
    with open(a.out, "w") as out:
        for th in a.thetas:
            analyse(th, a.lives, out)


if __name__ == "__main__":
    main()
