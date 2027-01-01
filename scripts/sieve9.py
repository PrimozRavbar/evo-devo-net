"""Version 9 sieve (docs/game_one_list.md, 6): blind random LEARN lists, untrained score, validation clips. Each seed has its own sieve. No learning rule is given.
Stage 1: small quick nets on iris (1 life, 320 clips). Stage 2: 4 new lives iris, 2 cancer. Stage 3: 12 new lives on iris, cancer with the true and with a wrong reward (CONTROL, reported, not used to choose).
Survivors of stage 2 are written to a file as proposals for the start selection. All ops are counted (test clips at the net's ops per development clip).
Drawn blind besides the list: the call chances tgt_b, src_b ~ N(0, 2): with the start values (-3.5, 2) only ~3% of the synapses are called."""
import argparse
import os
import sys
import time
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, ".")
from evo_devo_net.answer.train import gru_ops  # noqa: E402
from evo_devo_net.rules import engine as E, genome as G  # noqa: E402
from evo_devo_net.tasks2 import standard  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--seed", type=int, default=0); p.add_argument("--n", type=int, default=1000000); p.add_argument("--workers", type=int, default=2); p.add_argument("--out", default="")  # noqa: E702
p.add_argument("--no-prod", action="store_true", help="CONTROL: the alphabet without `prod`")
a = p.parse_args()
DATA = {t: standard.load(t) for t in ("iris", "cancer")}
if a.no_prod:
    for k in ("net", "hn", "syn"):
        G.ALLOWED[k] = [x for x in G.ALLOWED[k] if x != G.OP["prod"]]


def genome(i):
    """Start genome with the declared start programs, its list drawn blind."""
    r = np.random.default_rng([a.seed, 91, i])
    th = G.start([a.seed, 90, i % 64])
    x = G.part(th, "LEARN")
    act = x[[q for q in range(len(x)) if G.WHO[G.pick(x[q, :3], "who")] == "act" and G.pick(x[q, 3:6], "op") > 0][:1]].copy()
    x[:] = r.normal(size=x.shape) * 0.3
    x[:, :-2] = r.normal(size=(len(x), G.LROW - 2)) * 0.6
    x[r.random(len(x)) >= r.choice([0.1, 0.2, 0.4]), 3:6] = G.CODES["op"][0]
    x[r.integers(len(x))] = act[0]
    G.part(th, "misc")[[G.MISC.index("tgt_b"), G.MISC.index("src_b")]] = r.normal(size=2) * 2
    return G.rescale(th, 0.35)


def score(r, t, s, clips, wrong=False):
    d = DATA[t]
    D, L, C = d["X"].shape[2], d["X"].shape[1], d["C"]
    o = E.develop(r, d["X"], d["y"], np.random.default_rng(s).integers(0, len(d["y"]), clips), C, s, 32 * gru_ops(D, 16, C, L), 2e8, wrong)
    R, learn = o[5][0], o[5][1]
    v = -1.0 if learn > 1.01 * max(R, 1) else float((E.test(r, o, d["Xv"][:120], C) == d["yv"][:120]).mean())
    return v, R + learn + (0 if learn > 1.01 * max(R, 1) else R / max(o[5][5], 1) * min(120, len(d["yv"])))


def one(i):
    r = G.decode(genome(i))
    I = r["LEARN"][0]
    k = [x for x in I if x[0] == 2 and x[1] == G.OP["prod"]]
    own = lambda q: 0 if q < 16 else 1 if q < 32 else 2 if q < 48 else 3  # noqa: E731
    form = any(sorted(own(q) for q in x[3:6]) == [1, 2, 3] and 3 * G.HP + 1 in x[3:6] for x in k)     # reward x receiver x sender, logged only
    v, ops = score(r, "iris", 10 * i, 320)
    out = [v]
    if v >= 0.6:
        q = [score(r, "iris", 10 * i + 1 + z, 640) for z in range(4)] + [score(r, "cancer", 10 * i + 5 + z, 640) for z in range(2)]
        ops += sum(x[1] for x in q)
        out += [np.mean([x[0] for x in q[:4]]), np.mean([x[0] for x in q[4:]])]
    return i, out, ops, form, np.bincount(I[:, 0], minlength=5)


def check(j):
    i, t, s, w = j
    return score(G.decode(genome(i)), t, 2_000_000_000 + 100 * (i % 10_000_000) + s, 640, w)


if __name__ == "__main__":
    fh, t0, n1, found, ops, forms, over, who = open(a.out + ".log", "a") if a.out else None, time.time(), 0, [], 0.0, 0, 0, np.zeros(5)

    def say(s):
        print(s, flush=True)
        if fh:
            fh.write(s + "\n"); fh.flush()  # noqa: E702
    say(f"sieve {vars(a)}")
    with ProcessPoolExecutor(a.workers, mp_context=mp.get_context("fork")) as pool:
        b0 = 0
        if a.out and os.path.exists(a.out + ".npz"):         # goes on after a restart
            z = np.load(a.out + ".npz")
            b0, found, ops = int(z["n"]), z["found"].tolist(), float(z["ops"])
            say(f"resumed at {b0} (counts in the lines below start again, except ops and past stage 2)")
        for b in range(b0, a.n, 20000):
            for i, v, o, f, k in pool.map(one, range(b, min(a.n, b + 20000)), chunksize=100):
                ops += o; forms += f; who += k; over += v[0] < 0; n1 += len(v) > 1  # noqa: E702
                if len(v) > 1 and v[1] >= 0.55 and v[2] >= 0.8:
                    w = [np.array(list(pool.map(check, [(i, t, s, x) for s in range(12)]))) for t in ("iris", "cancer") for x in (False, True)]
                    ops += sum(x[:, 1].sum() for x in w)
                    w = [x[:, 0] for x in w]
                    found.append(i)
                    say(f"list {i}: iris {v[1]:.2f} cancer {v[2]:.2f} | 12 new lives true/wrong reward: iris {w[0].mean():.2f}/{w[1].mean():.2f} ({np.hypot(w[0].std(), w[1].std()) / 3.3:.2f}) cancer {w[2].mean():.2f}/{w[3].mean():.2f} ({np.hypot(w[2].std(), w[3].std()) / 3.3:.2f}) | " + G.show(G.decode(genome(i))).split("LEARN: ")[1][:700])
            say(f"-- {min(a.n, b + 20000)} lists: over bound {over}, past stage 1 {n1}, past stage 2 {len(found)}, lists with reward x receiver x sender {forms}, lines net/hn/syn/cut/act {np.round(who / who.sum(), 2).tolist()} | ops {ops:.2e} | {time.time() - t0:.0f}s")
            if a.out:
                np.savez(a.out + ".npz", found=found, th=np.array([genome(i) for i in found]), ops=ops, n=min(a.n, b + 20000))
    say("DONE")
