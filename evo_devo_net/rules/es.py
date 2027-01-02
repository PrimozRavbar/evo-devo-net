"""ES on the genome of the game RULES AS PROGRAMS (docs/game_rules_as_programs.md): antithetic +/- perturbations of one vector, scored over many tasks. Nothing else is learned."""
import argparse
import fcntl
import hashlib
import json
import multiprocessing as mp
import os
import re
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from ..answer import envs as V
from ..answer.es import RANDOM, ranks, signal
from . import engine as E
from . import genome as G

p = argparse.ArgumentParser()
for n, t, d, h in (("tasks", str, "", "std_x, env_x"), ("points", str, "0,5,15,50", "training steps after which a net is scored"), ("lr_train", float, 1e-2, "training after development: same for all genomes"),
                   ("iters", int, 300, ""), ("pairs", int, 12, "antithetic pairs"), ("sigma", float, 0.012, "start size of the changes; evolves"), ("contest", int, 2, "fresh lives per task when a new genome is compared with its parent"), ("size", float, 0.35, "length of the choice numbers: smaller = more flips"), ("sample", int, 10, "tasks per iteration"), ("lives", int, 2, "per genome and task"),
                   ("n_starts", int, 64, "random start genomes, half with the declared start programs"), ("n_val", int, 300, ""), ("w_cost", float, 0.1, ""), ("w_np", float, 0.05, ""), ("w_gru", float, 0.25, "p-cost: falling short of a GRU given the same compute, per spread of the start genomes"), ("max_ops", float, 2e10, "safety stop, ops per life"),
                   ("n_test_dev", int, 5, ""), ("workers", int, 2, ""), ("seed", int, 0, ""), ("full_every", int, 25, ""), ("out", str, "", "")):
    p.add_argument("--" + n.replace("_", "-"), type=t, default=d, help=h)
p.add_argument("--rate", type=float, default=6.0, help="start value of the evolving number of moved choices")
p.add_argument("--sieve", default="", help="npz of scripts/sieve9.py")
p.add_argument("--max-train", type=float, default=0.0, help="safety stop of the training, ops per life; 0: 2 x max-ops")
p.add_argument("--n-sieve", type=int, default=32)
DATA, POINTS, LR, MAX_TRAIN = {}, [], 0.01, 0.0              # MAX_TRAIN: safety stop of the training alone, ops per life; 0: 2 x max_ops
NUMBER = 0.5
BAR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gru_bar.json")     # CONTROL, scripts/gru_bar.py
BAR = json.load(open(BAR)) if os.path.exists(BAR) else {}
HUGE, LOCK = 1_000_000, "/tmp/evo_rules_huge.lock"        # of the nets with more synapses, two are trained and tested at a time on this machine, above 3 x HUGE one (memory; about 3 GB each at 2e6)


def wait(files, n):
    """Hold one of the two places for huge nets, or both for a net of more than 3 x HUGE synapses. Let go when the files close, also after a crash. Changes when a life runs, never its score."""
    if n > 3 * HUGE:
        for f in files:                                      # always in the same order, and the others hold only one: nobody waits in a circle
            fcntl.flock(f, fcntl.LOCK_EX)
        return
    while True:
        for f in files:
            try:
                return fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                pass
        time.sleep(0.5)


def bar(t, units):
    """Score of a GRU trained by backprop with this much compute (in units of 15 steps of a GRU-16), between the measured points on a log scale."""
    if t not in BAR:
        return -np.inf
    f = lambda x: np.log10(np.maximum(x, 0.01))  # noqa: E731
    return float(np.interp(f(units), f(np.array(BAR[t]["units"], float)), BAR[t]["score"]))


def life(*args):
    with open(LOCK, "a") as f, open(LOCK + "2", "a") as g:
        return _life((f, g), *args)


def _life(lock, th, t, seed, n_val, max_ops, test=False, control=""):
    """Development, then short training. val = mean score at the training steps of POINTS. A net over the learning bound scores below every net within it, worse the further it is over."""
    from . import train as T
    r, t0, seed = G.decode(th), time.time(), seed & 0x7fffffff
    T.torch.manual_seed(seed)
    env = t.startswith("env_")
    if env:
        name = t[4:]
        _, D, C, _, div = V.ENVS[name]
        T_, low = 1, (V.WORST[name] - RANDOM[name]) / div
        o = E.agent(r, name, int(r["misc"][2]), seed, 640 * T.gru_ops(D, 16, C, 1), max_ops, control == "wrong")
    else:
        d = DATA[t]
        D, C, T_, low = d["X"].shape[2], d["C"], d["X"].shape[1], 0.0
        g = np.random.default_rng([seed, 1])
        o = E.develop(r, d["X"], d["y"], g.integers(0, len(d["y"]), int(r["misc"][1])), C, seed, 32 * T.gru_ops(D, 16, C, T_), max_ops, control == "wrong")
    H, S, src, tgt, _, c, h = o
    if control == "shuffled":                                # same N, synapses per HN and set of weights; sources and places of the weights redrawn
        q = np.random.default_rng(seed)
        src = src.copy()
        for i in np.unique(tgt):
            k = np.flatnonzero(tgt == i)
            src[k] = q.permutation(len(H))[:len(k)]
        o = (H, S[q.permutation(len(S))], src, tgt, *o[4:])
    ratio = c[1] / max(c[0], 1.0)
    out = dict(N=len(H) - D, path=int(c[6]), E=len(src), voters=int((H[D:, 2] >= 0).sum()), learn=ratio, ops=c[0], ops_learn=c[1], stopped=c[7], clips=c[5], eff=0.0, dead=0.0, removed=0, cost=ratio, ops_train=0.0, above=0.0, over=float(ratio > 1.01), short=0.0)
    if out["over"] and not test:
        out.update({f"at{k}": low for k in range(len(POINTS))}, val=low - 1 - np.log10(min(ratio, 1e9)) / 10, short=max(0.0, bar(t, 1e9) - low), secs=time.time() - t0)
        return out
    if len(src) > HUGE:
        wait(lock, len(src))
    net = T.Net(o, r, C, D)
    if control == "idle":                                    # the HNs that together give the last 1% of all pull on the answers are cut off and lose their vote
        e = T.effective(net, *((None, name, V.life_numbers(seed)) if env else (d["Xv"][:64],)), each=True)
        z = np.argsort(e)
        out_ = np.zeros(len(H), bool)
        out_[D + z[np.cumsum(e[z]) <= 0.01 * e.sum()]] = True
        keep = ~(out_[src] | out_[D + tgt])
        H = H.copy()
        H[out_, 2] = -1
        src, tgt, o = src[keep], tgt[keep], (H, S[keep], src[keep], tgt[keep], *o[4:])
        net, out["removed"] = T.Net(o, r, C, D), int(out_.sum())
    e_ops = (2.0 * len(src) + sum(E.COST[q[0]] + {E.GN.OP["near"]: 5, E.GN.OP["all"]: 1}.get(int(q[0]), 0) for q in r["STEP"][0]) * len(H)) * T_ * r["misc"][3]
    pts = POINTS
    if not test and T.effective(net, *((None, name, V.life_numbers(seed)) if env else (d["Xv"][:16 if len(src) > HUGE else 64],))) == 0:
        pts, out["dead"] = [0], 1.0                                            # in the ES only: a net whose answer does not depend on any HN's output is scored once, untrained, for all points
    if env:
        L = V.life_numbers(seed)
        fit = 16 * 20 * 4.0 * net.ticks * (2 * len(net.I) * (net.D + net.N) + len(src)) <= 2.4e9     # safety stop: only the training steps this machine can afford
        can = [x for x in pts if x == 0 or fit and x * e_ops * 61 * 16 <= (MAX_TRAIN or 2 * max_ops)]
        pts, out["stopped"] = can, max(out["stopped"], float(len(can) < len(pts)))
        q, b, tests = T.agent_curve(net, name, LR, seed, L, 0, 1, [x * 61 * 16 for x in pts], 0.1, 1)
        q = [[(x - RANDOM[name]) / div] for x in q]
        out["eff"], out["ops_train"], chance, batch = 0.0 if out["dead"] else T.effective(net, name=name, life=L), e_ops * (tests + b * 61 * 16), 0.05, 61 * 16
    else:
        i = g.permutation(len(d["yv"]))[:64 if out["dead"] and len(src) > HUGE else n_val]
        q, b, stop = T.clips_curve(net, d, LR, seed, pts, [(d["Xv"][i], d["yv"][i])] + ([(d["Xt"][:1000], d["yt"][:1000])] if test else []), most=MAX_TRAIN or 2 * max_ops, ops=e_ops)
        out["stopped"] = max(out["stopped"], float(stop))
        out["eff"], out["ops_train"], chance, batch = 0.0 if out["dead"] else T.effective(net, d["Xv"][:16 if len(src) > HUGE else 64]), e_ops * (b * 96 + len(i) * len(pts)), 1 / C + 0.05, 96
    # cost, a sum: learning / own forward + development / own training + all ops of the net (development, its learning, training to the last point, 3 x forward for the backward pass included), log10, in units of a GRU with 16 units trained as long: a net 10 x as expensive is 1 worse
    q = np.nan_to_num(np.array(q, float), nan=low)
    q = np.concatenate([q] + [q[-1:]] * (len(POINTS) - len(q)))      # points not reached keep the last score
    out.update({f"at{k}": q[k, -1] for k in range(len(q))}, val=q[:, 0].mean(), cost=ratio + (c[0] + c[1]) / max(50 * batch * e_ops, 1.0) + float(np.log10((c[0] + c[1] + POINTS[-1] * batch * e_ops) / (max(POINTS[-1], 1) * batch * T.gru_ops(D, 16, C, T_)))), secs=time.time() - t0)
    out["above"] = float(out["val"] > chance)
    ops = c[0] + c[1] + POINTS[-1] * batch * e_ops
    out["short"] = max(0.0, bar(t, ops / (15 * batch * T.gru_ops(D, 16, C, T_))) - q[-1, 0])      # p-cost: below the GRU at the same total compute
    if test:
        out["test"] = (low if env else 1 / C) if out["over"] else q[:, -1].mean()     # over the bound: a guess, in the test as well
    return out


def lives(j):
    th, t, seed, k, n_val, max_ops = j
    R = [life(th, t, seed + 7919 * q, n_val, max_ops) for q in range(k)]
    return dict({x: float(np.mean([r[x] for r in R])) for x in R[0]}, v=[r["val"] for r in R])


def tested(j):
    return life(*j[:5], True, j[5])


def need(t):
    if t.startswith("std_"):
        from ..tasks2 import standard
        DATA[t] = standard.load(t[4:])
    else:
        assert t[4:] in V.ENVS, t


def fitness(q, P, w_cost, w_np, w_gru=0.0):
    """Ranks among the genomes of one task: score 1, cost, N/P. The last two only for genomes above a guess; the others get the lowest value there."""
    a = np.array([r["above"] > 0 for r in q])
    f = ranks([r["val"] for r in q]) + w_gru * ranks([-r["short"] for r in q])
    for w, x in ((w_cost, [-r["cost"] for r in q]), (w_np, [r["eff"] / P[i] for i, r in enumerate(q)])):
        z = np.full(len(q), -0.5)
        if a.any():
            z[a] = ranks(np.array(x)[a])
        f = f + w * z
    return f


def change(rng, sigma, n, dim, rate=0.0, move=0.35, rate_n=0.0):
    """n random changes of the genome. Size: sigma x a random factor (so that the size can evolve). Same length whether spread over all numbers, a tenth or a fiftieth of them.
    Every second change also moves 1 + Poisson(rate x a random factor) choices by about their own length, so that rules keep flipping; every fourth one moves 1 + Poisson(rate_n x a factor) plain numbers of the
    game (reach, mix of partners, children, costs of time, ...: log or logit scale) by about NUMBER, as sigma alone hardly moves them. -> sizes, rates used for choices, for numbers (0: none), changes"""
    size = sigma * np.exp(0.5 * rng.normal(size=n))
    share = rng.choice([1.0, 0.1, 0.02], n)
    e = np.stack([a * rng.normal(size=dim) * (rng.random(dim) < b) / np.sqrt(b) for a, b in zip(size, share)])
    r = np.where(np.arange(n) % 2 == 0, rate * np.exp(0.5 * rng.normal(size=n)), 0.0)
    m = np.where(np.arange(n) % 4 == 1, rate_n * np.exp(0.5 * rng.normal(size=n)), 0.0)
    for k in np.flatnonzero(m):
        q = rng.choice(G.NUM, min(1 + rng.poisson(m[k]), len(G.NUM)), replace=False, p=G.NUMP)
        e[k, q] += NUMBER * rng.normal(size=len(q))
    for k in np.flatnonzero(r):
        q = rng.choice(len(G.CH), min(1 + rng.poisson(r[k]), len(G.CH)), replace=False)
        e[k, G.CH[q]] += move * rng.normal(size=(len(q), 3))
    return size, r, m, e


def sharp(f):
    """Weights of the best quarter: softmax of the returns, sharp enough that the best one has half of the weight."""
    k = max(2, len(f) // 4)
    i, lo, hi = np.argsort(-f)[:k], 0.0, 1e4
    for _ in range(60):
        b = (lo + hi) / 2
        w = np.exp(b * (f[i] - f[i[0]]))
        lo, hi = (b, hi) if w[0] / w.sum() < 0.5 else (lo, b)
    u = np.zeros(len(f))
    u[i] = w / w.sum()
    return u


def rules(r):
    """The rules without their constants, to count how many change."""
    return set(re.sub(r",-?[0-9]+[.][0-9]+", "", x).strip() for x in G.show(r).replace("\n", ";").split(";") if "G-COSTS" not in x)


def better(R, P, spread, w_cost, w_np, w_gru=0.0):
    """R[task][genome]; genome 0 is the parent. Mean gain over the parent per task, in units of the spread of the start genomes on that task, task by task. -> d[task][genome]"""
    d = np.zeros((len(R), len(P)))
    for k, q in enumerate(R):
        for i, r in enumerate(q):
            d[k, i] = np.clip((r["val"] - q[0]["val"]) / spread[k], -2, 2) + w_gru * np.clip((q[0]["short"] - r["short"]) / spread[k], -2, 2)
            if r["above"] > 0 and q[0]["above"] > 0:
                d[k, i] += w_cost * np.clip(q[0]["cost"] - r["cost"], -1, 1) + w_np * np.clip(np.log10(max(r["eff"], 1) / P[i]) - np.log10(max(q[0]["eff"], 1) / P[0]), -1, 1)
    return d


def gain(d):
    return d.mean(0), d.std(0, ddof=1) / np.sqrt(len(d))


def main():
    global POINTS, LR, MAX_TRAIN
    a = p.parse_args()
    POINTS, LR = [int(x) for x in a.points.split(",")], a.lr_train
    MAX_TRAIN = a.max_train
    T, t0 = a.tasks.split(","), time.time()
    from ..tasks2.standard import HELD
    assert not set(T) & set(HELD), "held-out task"
    for t in T:
        need(t)
    assert not a.w_gru or not set(T) - set(BAR), "no GRU bar for " + str(set(T) - set(BAR))
    fh = open(a.out + ".log", "a")
    say = lambda s: (print(s, flush=True), fh.write(s + "\n"), fh.flush())  # noqa: E731
    ck, sd = a.out + "_ck.npz", lambda it, k: int(np.random.default_rng([a.seed, it + 1, k]).integers(1 << 30))
    tot = np.zeros(3)

    done, kept = a.out + "_lives.jsonl", {}                  # finished lives of the running round: a restart of the machine does not lose them. Same numbers, nothing is scored differently
    if os.path.exists(done):
        for q in open(done):
            try:
                kept.update([json.loads(q)])
            except ValueError:                               # a line cut off by the restart
                pass
    here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "HASH")      # lives scored by another version of the code are not reused
    code = open(here).read() if os.path.exists(here) else ""
    name = lambda f, j: hashlib.sha1(repr((code, f.__name__, POINTS, LR, MAX_TRAIN, j[0].tobytes(), j[1:])).encode()).hexdigest()  # noqa: E731

    def run(f, js):
        k = [name(f, j) for j in js]
        new = [q for q in range(len(js)) if k[q] not in kept]
        if len(new) < len(js):
            say(f"   {len(js) - len(new)} of {len(js)} lives read back after a restart")
        with open(done, "a") as out:
            for q, r in zip(new, pool.map(f, [js[q] for q in new])):
                out.write("\n" * (q == new[0]) + json.dumps([k[q], r], default=float) + "\n")
                out.flush()
                kept[k[q]] = r
        R = [kept[q] for q in k]
        k = [j[3] if f is lives else 1 for j in js]
        tot[:] += np.sum([[r["ops"] * q, r["ops_learn"] * q, r["ops_train"] * q] for q, r in zip(k, R)], 0)
        return R

    def contest(x, it, key=1000):
        """All tasks, fresh lives, the same for all genomes in x. -> R[task][genome]"""
        R = run(lives, [(y, t, sd(it, key + k), a.contest, a.n_val, a.max_ops) for k, t in enumerate(T) for y in x])
        return [R[k * len(x):(k + 1) * len(x)] for k in range(len(T))]
    with ProcessPoolExecutor(a.workers, mp_context=mp.get_context("fork")) as pool:
        if os.path.exists(ck):
            z = np.load(ck)
            th, th0, sigma, rate, spread, wins, it0 = G.longer(z["th"]), G.longer(z["th0"]), float(z["sigma"]), float(z["rate"]), z["spread"], int(z["wins"]), int(z["it"]) + 1
            tot[:] = z["tot"]
            rate_n = float(z["rate_n"]) if "rate_n" in z else a.rate
            say(f"resumed at iteration {it0} points {POINTS} max ops {a.max_ops:.0e} max train {MAX_TRAIN:.0e}")
        else:
            say("config " + json.dumps(vars(a)) + f" genome {G.DIM}")
            c = [G.rescale(G.start([a.seed, q], q % 2 == 1), a.size) for q in range(a.n_starts)]
            if a.sieve:                                          # proposals of this seed's own blind sieve; its ops count
                z = np.load(a.sieve)
                c += [G.longer(x) for x in z["th"][:a.n_sieve]]
                tot[1] += float(z["ops"])
                say(f"sieve {a.sieve}: {int(z['n'])} lists tried, {len(c) - a.n_starts} proposals from genome {a.n_starts} on, ops {float(z['ops']):.2e} (counted under learn)")
            q = [run(lives, [(x, t, sd(-1, k), a.lives, a.n_val, a.max_ops) for x in c]) for k, t in enumerate(T)]
            w = np.array([signal(x) for x in q])
            s = np.sum([y * ranks([r["val"] for r in x]) for x, y in zip(q, w)], 0)
            ok = [np.mean([x[i]["over"] == 0 for x in q]) for i in range(len(c))]
            say("start weights " + " ".join(f"{t} {x:.2f}" for t, x in zip(T, w)))
            say(f"start: {len(c)} genomes, within the bound: with start programs {np.mean(ok[:a.n_starts:2]):.2f}, all random {np.mean(ok[1:a.n_starts:2]):.2f}; best with start programs {np.max(s[:a.n_starts:2]):.2f}, best all random {np.max(s[1:a.n_starts:2]):.2f}, best of the sieve {max(s[a.n_starts:], default=-9):.2f}; chosen {int(np.argmax(s))} | {time.time() - t0:.0f}s")
            spread = np.array([max(np.std([r["val"] for r in x if r["over"] == 0]), 0.02) for x in q])
            top = [c[i] for i in np.argsort(-s)[:4]]             # the best four again on fresh lives
            d = better(contest(top, -1), [G.in_use(G.decode(x)) for x in top], spread, 0, 0).mean(0)
            th = th0 = top[int(np.argmax(d))]
            say("spread " + " ".join(f"{t} {x:.2f}" for t, x in zip(T, spread)) + f" | second look at the best four {np.round(d, 2).tolist()} -> genome {int(np.argsort(-s)[np.argmax(d)])}")
            sigma, rate, rate_n, wins, it0 = a.sigma, a.rate, a.rate, 0, 0
            np.savez(ck, th=th, th0=th0, sigma=sigma, rate=rate, rate_n=rate_n, spread=spread, wins=0, it=-1, tot=tot)     # the start selection takes hours
        for it in range(it0, a.iters):
            rng = np.random.default_rng([a.seed, it, 5])
            size, used, used_n, e = change(rng, sigma, a.pairs, G.DIM, rate, a.size, rate_n)
            pop = [th] + [th + s * x for x in e for s in (1, -1)]
            dec = [G.decode(x) for x in pop]
            P, base = [G.in_use(r) for r in dec], rules(dec[0])
            flips = np.mean([len(base - rules(r)) for r in dec[1:]])
            kk = np.sort(np.random.default_rng([a.seed, it, 9]).permutation(len(T))[:a.sample or len(T)])
            R = run(lives, [(x, T[k], sd(it, k), a.lives, a.n_val, a.max_ops) for k in kk for x in pop])     # one queue for all tasks: no waiting between them
            R = [R[k * len(pop):(k + 1) * len(pop)] for k in range(len(kk))]
            w = np.array([signal(q[1:]) for q in R])
            f = np.sum([c * fitness(q[1:], P[1:], a.w_cost, a.w_np, a.w_gru) for c, q in zip(w, R)], 0) / max(w.sum(), 1e-9)
            h = f[::2] - f[1::2]
            step = (h[:, None] * e).sum(0) / max(np.abs(h).sum(), 1e-9)      # changes weighted by the returns
            u = sharp(f)                                         # best quarter, weighted by the returns; stretched so that the best one's change counts in full (half a move of a choice would not flip it)
            top = (u[:, None] * (np.stack(pop[1:]) - th)).sum(0) / u.max()
            new = [th, th + step, th + 3 * step, th + top] + ([th0] if (it + 1) % 10 == 0 else [])
            new = [G.rescale(x, a.size) for x in new]
            Pn, Q = [G.in_use(G.decode(x)) for x in new], contest(new, it)
            D = better(Q, Pn, spread, a.w_cost, a.w_np, a.w_gru)
            d, se = gain(D)
            i = 1 + int(np.argmax(d[1:4]))
            win, again = 0, ""
            if d[i] > se[i] and d[i] > 0:                        # the parent stays unless the new genome is better on fresh lives of all tasks, and again on new lives (no luck of the best of three)
                D2 = better(contest([new[0], new[i]], it, 2000), [Pn[0], Pn[i]], spread, a.w_cost, a.w_np, a.w_gru)[:, 1]
                (d2, s2), (both, sb) = gain(D2), gain((D[:, i] + D2) / 2)
                win, again = (i if d2 > 0 and both > sb else 0), f" | second look {d2:+.3f}({s2:.3f}) both {both:+.3f}({sb:.3f})"
            th, wins = new[win], wins + (win > 0)
            good = np.argsort(-f)[:max(1, a.pairs // 2)] // 2    # the size of the changes evolves: towards the sizes of the best quarter
            sigma = float(np.clip(sigma * np.exp(0.5 * np.log(size[good] / sigma).mean()), 0.005, 0.05))
            rate, rate_n = [float(np.clip(x * np.exp(0.5 * np.log(z / x).mean()), 0.5, 40)) if len(z) else x for x, z in ((rate, used[good][used[good] > 0]), (rate_n, used_n[good][used_n[good] > 0]))]     # so do the numbers of moved choices and plain numbers
            np.savez(ck[:-4] + "_tmp.npz", th=th, th0=th0, sigma=sigma, rate=rate, rate_n=rate_n, spread=spread, wins=wins, it=it, tot=tot)
            os.replace(ck[:-4] + "_tmp.npz", ck)
            kept.clear()
            open(done, "w").close()
            z, q = [r for q in R for r in q], [x[win] for x in Q]
            say(f"it {it} gain over parent, fresh lives: small {d[1]:+.3f}({se[1]:.3f}) large {d[2]:+.3f}({se[2]:.3f}) best quarter {d[3]:+.3f}({se[3]:.3f}) -> {('parent stays', 'small', 'large', 'best quarter')[win]}, {wins} wins{again}"
                + (f" | parent over START {-d[4]:+.3f}({se[4]:.3f})" if len(new) > 4 else "") + f" | sigma {sigma:.4f} rate {rate:.2f} numbers {rate_n:.2f} flips {flips:.1f} weights " + "/".join(f"{x:.2f}" for x in w)
                + f" | N max {max(r['N'] for r in z):.0f} over bound {np.mean([r['over'] for r in z]):.2f} stopped {sum(r['stopped'] for r in z):.0f} dead {np.mean([r['dead'] for r in z]):.2f} | ES ops fwd {tot[0]:.2e} learn {tot[1]:.2e} train {tot[2]:.2e} | level with the GRU (same compute, or the most it was given) on {sum(r['short'] == 0 for r in q)} of {len(q)} tasks | {time.time() - t0:.0f}s")
            say(f"   genome {it} P {Pn[win]} task score(at0,at last)/N/learn/short of the GRU " + " ".join(f"{t} {r['val']:.2f}({r['at0']:.2f},{r['at' + str(len(POINTS) - 1)]:.2f})/{r['N']:.0f}/{r['learn']:.2f}/{r['short']:.2f}" for t, r in zip(T, q)))
            if (it + 1) % a.full_every == 0:
                say(f"rules after it {it}:\n" + G.show(G.decode(th)))
        for who, x, ctl in (("start", th0, ""), ("final", th, ""), ("CONTROL wrong dopamine, final", th, "wrong"), ("CONTROL shuffled wiring, final", th, "shuffled"), ("CONTROL idle HNs removed, final", th, "idle")):
            P = G.in_use(G.decode(x))
            for t in T:
                q = run(tested, [(x, t, 10_000_000 + 1000 * a.seed + s, a.n_val, a.max_ops, ctl) for s in range(a.n_test_dev)])
                mu = lambda k: np.mean([r[k] for r in q])  # noqa: E731
                say(f"{who} {t} TEST {mu('test'):.3f} each {[round(float(r['test']), 3) for r in q]} at steps {POINTS} {[round(float(mu(f'at{k}')), 3) for k in range(len(POINTS))]} N {mu('N'):.0f} eff {mu('eff'):.0f} E {mu('E'):.0f} P {P} N/P {mu('N') / P:.2f} eff/P {mu('eff') / P:.2f} learn/fwd {mu('learn'):.2f} over bound {mu('over'):.1f} stopped {mu('stopped'):.1f} removed {mu('removed'):.0f}")
        say("DONE")


if __name__ == "__main__":
    main()
