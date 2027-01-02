"""Nets grown by one evolved genome against a CONTROL: a standard GRU trained by the same trainer (batches, loss, Adam, clipping). Two comparisons at every training step of --points:
  same steps:   GRU after the same number of training steps
  same compute: GRU after as many steps as the grown net has paid for in all (development + its learning + training); at step 0 the GRU gets the development's ops
The GRU is favoured: size and learning rate are chosen on validation per task AND per point; the grown nets use the one learning rate of the ES and nothing is chosen for them.
Clips: chosen on validation clips, TEST on the test set. Agents: chosen on other lives than the ones reported. Every seed is printed. The ES cost is not charged here (report it separately).
argv example: python scripts/compare_gru.py --ck runs/rules/V9_s1_ck.npz --tasks std_iris --seeds 3 --out runs/rules/cmp_s1"""
import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from evo_devo_net.answer import envs as V  # noqa: E402
from evo_devo_net.answer.es import RANDOM  # noqa: E402
from evo_devo_net.rules import engine as E, es as S, genome as G, train as T  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--ck", required=True)
p.add_argument("--which", default="th", choices=["th", "th0"], help="evolved genome or its start genome")
p.add_argument("--tasks", required=True)
p.add_argument("--points", default="0,5,15,50,500")
p.add_argument("--seeds", type=int, default=5)
p.add_argument("--first-seed", type=int, default=20_000_000, help="not used by the ES")
p.add_argument("--sizes", default="16,64,256")
p.add_argument("--lrs", default="0.001,0.003,0.01,0.03")
p.add_argument("--max-ops", type=float, default=2e10)
p.add_argument("--max-train", type=float, default=2e12)
p.add_argument("--gru-cap", type=int, default=5000, help="most training steps of the GRU; printed where it binds")
p.add_argument("--out", default="")
a = p.parse_args()
PTS, LR = [int(x) for x in a.points.split(",")], 1e-2
SEEDS = [a.first_seed + 7919 * s for s in range(a.seeds)]
fh = open(a.out + ".log", "a") if a.out else None


def say(s):
    print(s, flush=True)
    if fh:
        fh.write(s + "\n")
        fh.flush()


def grown(r, t, seed):
    """The same steps as es.life, with more training steps. -> test score per point, total ops per point, N, steps really done, over the learning bound"""
    T.torch.manual_seed(seed)
    if t.startswith("env_"):
        name = t[4:]
        _, D, C, _, div = V.ENVS[name]
        o = E.agent(r, name, int(r["misc"][2]), seed, 640 * T.gru_ops(D, 16, C, 1), a.max_ops, False)
        T_, unit, low = 1, 61 * 16, (V.WORST[name] - RANDOM[name]) / div
    else:
        d = S.DATA[t]
        D, C, T_ = d["X"].shape[2], d["C"], d["X"].shape[1]
        g = np.random.default_rng([seed, 1])
        o = E.develop(r, d["X"], d["y"], g.integers(0, len(d["y"]), int(r["misc"][1])), C, seed, 32 * T.gru_ops(D, 16, C, T_), a.max_ops, False)
        unit, low = 96, 1 / C
    H, src, c = o[0], o[2], o[5]
    ops = (2.0 * len(src) + sum(E.COST[q[0]] + {E.GN.OP["near"]: 5, E.GN.OP["all"]: 1}.get(int(q[0]), 0) for q in r["STEP"][0]) * len(H)) * T_ * r["misc"][3]
    with open(S.LOCK, "a") as f, open(S.LOCK + "2", "a") as f2:
        if len(src) > S.HUGE:
            S.wait((f, f2), len(src))
        net = T.Net(o, r, C, D)
        can = [x for x in PTS if x * ops * unit <= a.max_train]
        if t.startswith("env_"):
            if 16 * 20 * 4.0 * net.ticks * (2 * len(net.I) * (net.D + net.N) + len(src)) > 2.4e9:
                can = [0]
            q = [(x - RANDOM[name]) / div for x in T.agent_curve(net, name, LR, seed, V.life_numbers(seed), 0, 1, [x * unit for x in can], 0.1, 1)[0]]
        else:
            q = T.clips_curve(net, d, LR, seed, can, [(d["Xt"][:1000], d["yt"][:1000])], ops=ops)[0][:, 0]
    q = np.nan_to_num(np.array(q, float), nan=low)
    q = np.r_[q, [q[-1]] * (len(PTS) - len(q))]              # points out of reach keep the last score (and its cost)
    steps = np.r_[can, [can[-1]] * (len(PTS) - len(can))]
    return q, c[0] + c[1] + steps * unit * ops, len(H) - D, steps, bool(c[1] / max(c[0], 1.0) > 1.01)


def gru(t, H, lr, seed, steps):
    """-> [validation, test] score at each of `steps` (any order)."""
    at = sorted(set(steps))
    T.torch.manual_seed(seed)
    if t.startswith("env_"):
        name = t[4:]
        _, D, C, _, div = V.ENVS[name]
        q = [[(x - RANDOM[name]) / div] * 2 for x in T.agent_curve(T.GRU(D, C, H), name, lr, seed, V.life_numbers(seed), 0, 1, [x * 61 * 16 for x in at], 0.1, 1)[0]]
    else:
        d = S.DATA[t]
        net = T.GRU(d["X"].shape[2], d["C"], H)
        net.D, net.N, net.ticks, net.I = d["X"].shape[2], H, 1, [0]      # sizes the trainer reads to cut batches to memory
        q = T.clips_curve(net, d, lr, seed, at, [(d["Xv"][:300], d["yv"][:300]), (d["Xt"][:1000], d["yt"][:1000])])[0]
    return np.array([q[at.index(x)] for x in steps], float)


def main():
    z = np.load(a.ck)
    r, t0 = G.decode(z[a.which]), time.time()
    P = G.in_use(r)
    say(f"config {vars(a)} round {int(z['it'])} P {P}")
    for t in a.tasks.split(","):
        S.need(t)
        env = t.startswith("env_")
        R = [grown(r, t, s) for s in SEEDS]
        q, cost = np.array([x[0] for x in R]), np.array([x[1] for x in R])
        N = [x[2] for x in R]
        say(f"{t} GROWN at {PTS} mean {q.mean(0).round(3).tolist()} each {q.round(3).tolist()} N {N} N/P {np.mean(N) / P:.1f} steps done {[x[3].tolist() for x in R if list(x[3]) != PTS] or 'all'} over bound {sum(x[4] for x in R)} ops {['%.1e' % x for x in cost.mean(0)]} | {time.time() - t0:.0f}s")
        D, C, T_ = (*V.ENVS[t[4:]][1:3], 1) if env else (S.DATA[t]["X"].shape[2], S.DATA[t]["C"], S.DATA[t]["X"].shape[1])
        val, test, same = {}, {}, {}
        for H in map(int, a.sizes.split(",")):
            full = (cost.mean(0) / ((61 * 16 if env else 96) * T.gru_ops(D, H, C, T_))).astype(int)
            same[H] = np.minimum(full, a.gru_cap)
            if (full > a.gru_cap).any():
                say(f"{t} GRU H {H}: same compute would be {full.tolist()} steps, cut to {a.gru_cap}")
            for lr in map(float, a.lrs.split(",")):
                st = PTS + same[H].tolist()
                x = np.array([gru(t, H, lr, s, st) for s in SEEDS])
                test[H, lr] = x[:, :, 1]
                val[H, lr] = np.mean([gru(t, H, lr, s + 1_000_003, st) for s in SEEDS], 0)[:, 0] if env else x[:, :, 0].mean(0)
        for who, off in (("same steps", 0), ("same compute", len(PTS))):
            b = [max(val, key=lambda k: val[k][off + i]) for i in range(len(PTS))]
            g = np.array([test[k][:, off + i] for i, k in enumerate(b)]).T
            m = q - g                                        # grown minus GRU, seed by seed
            se = m.std(0, ddof=1) / np.sqrt(len(m)) if len(m) > 1 else m[0] * np.nan
            say(f"{t} CONTROL GRU {who} mean {g.mean(0).round(3).tolist()} each {g.round(3).tolist()} (H, lr) {b} steps {[int(same[k[0]][i]) if off else PTS[i] for i, k in enumerate(b)]} | grown - GRU {m.mean(0).round(3).tolist()} error {se.round(3).tolist()} | {time.time() - t0:.0f}s")
    say("DONE")


main()
