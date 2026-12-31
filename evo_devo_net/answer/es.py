"""ES on the shared policy + game genes of game ANSWER HNs. Antithetic +/- pairs, centred ranks per task, mean over tasks, Adam.
Score of a genome on a task = validation accuracy of the frozen net after one life. TEST only at the end, for the final and the start genome."""
import argparse, json, multiprocessing as mp, os, time
from concurrent.futures import ProcessPoolExecutor
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
from . import game as A
from ..tasks2 import seqcls as SQ

p = argparse.ArgumentParser()
p.add_argument("--tasks", default="gsc_g1,gsc_g2")
p.add_argument("--clips", type=int, default=5000)
p.add_argument("--max-ops", type=float, default=1e10, help="forward ops one life may use; the life ends there")
p.add_argument("--pairs", type=int, default=12)
p.add_argument("--iters", type=int, default=30)
p.add_argument("--sigma", type=float, default=0.1)
p.add_argument("--lr", type=float, default=0.05)
p.add_argument("--n-starts", type=int, default=48)
p.add_argument("--n-val", type=int, default=600)
p.add_argument("--n-test-dev", type=int, default=10)
p.add_argument("--workers", type=int, default=3)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--init", default="", help="checkpoint of an earlier run: start from its final genome instead of random policies")
p.add_argument("--sample", type=int, default=0, help="tasks drawn anew each iteration (0: all of them), the same for every genome")
p.add_argument("--weigh", type=int, default=0, help="1: weight of a task = how repeatable the genomes' differences on it are (signal())")
p.add_argument("--budgets", default="", help="total costs (development + reward + learning + training) at which a net is scored, in units of one training batch of a standard GRU with 16 units on that task, e.g. 5,15,50; empty: no training")
p.add_argument("--full-every", type=int, default=25, help="with --sample: score the current genome on every task each so many iterations")
p.add_argument("--steps", type=int, default=6000, help="environment steps of a moving agent's life")
p.add_argument("--div-up", type=float, default=0.0, help="added once to the start genome's DIVIDE offset (an ordinary evolvable weight)")
p.add_argument("--lives", type=int, default=8, help="lives per genome on a pattern or word task")
p.add_argument("--print-every", type=int, default=1)
p.add_argument("--out", required=True, help="run path without extension")
DATA, LIVES, STEPS, BUDGETS = {}, 8, 6000, None                                         # LIVES: lives per genome on a pattern task (cheap)


def load(t):
    M = SQ.module(t)
    Xtr, ytr, _, Xte, yte = M.data5()
    fp, vp = M.pools()
    get = lambda X, i: np.concatenate([np.asarray(M.seqs(X[i[k:k + 500]]), np.float32) for k in range(0, len(i), 500)])  # noqa: E731
    DATA[t] = dict(X=get(Xtr, fp), y=ytr[fp].astype(np.int64), Xv=get(Xtr, vp), yv=ytr[vp].astype(np.int64),
                   Xt=get(Xte, np.arange(len(yte))), yt=yte.astype(np.int64), C=M.NCLS)


def pattern_task(t, seed, clips, n_val, test):
    """pat_<C>_<K>: every life has its own K random prototypes (40 channels, 10 steps held) + noise, and its own random prototype -> answer table with C
    answers. Nothing can be known beforehand, so a net scores above 1 / C only by learning from the reward in its life."""
    C, K, *low = map(int, t.split("_")[1:])
    r = np.random.default_rng([seed, 3 + test])
    proto, lab = r.normal(size=(K, 40)), r.permutation(np.arange(K) % C)
    if low:                                                  # patl_<C>_<K>_<d>: prototypes in d random directions: weighted sums of the inputs do badly
        proto = proto[:, :low[0]] @ np.random.default_rng([seed, 11]).normal(size=(low[0], 40)) / np.sqrt(low[0])
    common = np.random.default_rng([seed, 9]).uniform(0.5, 1.5, 40)

    def draw(n):
        k = r.integers(0, K, n)
        x = proto[k][:, None] + 0.5 * r.normal(size=(n, 10, 40))
        if t.startswith("patc_"):                            # as in speech: one signal common to all channels carries ~80% of the variance
            x = (x + 2.2 * r.normal(size=(n, 1, 1)) * common) / 2.5
        return x.astype(np.float32), lab[k].astype(np.int64)
    (X, y), (Xv, yv), (Xt, yt) = draw(clips), draw(n_val), draw(1000 if test else 1)
    return dict(X=X, y=y, Xv=Xv, yv=yv, Xt=Xt, yt=yt, C=C)


def words_task(t, seed, clips, n_val, test):
    """word_<C>: real speech, every life has its own C random words out of the 28 of groups g1-g4 (never g5), frames averaged by 4 (24 steps)."""
    C, r = int(t.split("_")[1]), np.random.default_rng([seed, 5 + test])
    pick = r.permutation(28)[:C]

    def draw(k, n):
        x, y = [], r.integers(0, C, n)
        for c in range(C):
            d = DATA[f"gsc_g{pick[c] // 7 + 1}"]
            i = np.flatnonzero(d["y" + k] == pick[c] % 7)
            q = np.flatnonzero(y == c)
            x.append((q, d["X" + k][i[r.integers(0, len(i), len(q))]]))
        X = np.zeros((n, 24, 40), np.float32)
        for q, z in x:
            X[q] = z[:, :96].reshape(len(z), 24, 4, 40).mean(2)
        return X, y
    (X, y), (Xv, yv), (Xt, yt) = draw("", clips), draw("v", n_val), draw("t", 1000 if test else 1)
    return dict(X=X, y=y, Xv=Xv, yv=yv, Xt=Xt, yt=yt, C=C)


def job(j):
    """(theta, task, seed, clips, n_val, test, kw) -> dict. The seed sets the clip stream, all game draws and the validation subset."""
    th, t, seed, clips, n_val, test, kw = j
    if t.startswith("env_"):                                 # moving agent: the score is the return with learning on; TEST = other seeds
        if BUDGETS:
            return np_mean([agent_training(th, t[4:], seed + 7919 * q, kw) for q in range(LIVES)])
        return np_mean([agent_life(th, t[4:], seed + 7919 * q, STEPS, kw) for q in range(LIVES)])
    if t.startswith("std_"):
        return np_mean([life(th, t, seed + 7919 * q, clips, n_val, test, kw, DATA[t]) for q in range(LIVES)])
    if t.startswith(("pat", "word")):                         # new patterns (words) in every life
        make = pattern_task if t.startswith("pat") else words_task
        return np_mean([life(th, t, seed + 7919 * q, clips, n_val, test, kw, make(t, seed + 7919 * q, clips, min(n_val, 200), test)) for q in range(LIVES)])
    return life(th, t, seed, clips, n_val, test, kw, DATA[t])


def agent_life(th, name, seed, steps, kw):
    """val = return per episode, 0 = random actions, in units of the task's reward divisor."""
    t0 = time.time()
    st, c, h, ret = A.agent(A.pad(th), name, steps, seed & 0x7fffffff, **kw)
    v = (ret - RANDOM[name]) / A.V.ENVS[name][4]
    return dict(N=len(st[5]), E=len(st[2]), voters=int((st[4] >= 0).sum()), groups=len(set(st[4][st[4] >= 0].tolist())), learn=c[1] / c[0], ops=c[0], clips=int(c[5]),
                skipped=int(c[2]), calls_s=c[3], live=v, secs=time.time() - t0, val=v, test=v, ret=ret, ops_val=0.0)


# mean return per episode of random actions (200,000 steps)
RANDOM = dict(lake=0.014, cliff=-2045.5, taxi=-773.5, cartpole=22.25, mountaincar=-200.0, acrobot=-498.7, empty8=0.284, fourrooms=0.038, doorkey6=0.089, tmaze=-2.075,
              darkroom=0.641, forage=-0.252, catch=-0.595, deepsea=-0.002, bandit=25.08, repeat=-13.95)


def agent_training(th, name, seed, kw):
    """As life_and_training, for a moving agent. Score: return with the best actions, 0 = random actions, in units of the task's divisor, averaged over the budgets. raw: before training."""
    from . import train as TR
    kw, t0, seed = dict(kw), time.time(), seed & 0x7fffffff
    control, th = kw.pop("control", ""), A.pad(th)
    genes, (_, D, C, _, div) = A.unpack(th)[1], A.V.ENVS[name]
    B = costs(D, C, 1, 320)
    st, c, h, ret = A.agent(th, name, int(genes[56]), seed, **dict(kw, max_ops=max(B)), shuffle_d=control == "wrong")
    if control == "shuffled":
        st = TR.shuffled(st, seed)
    ticks, per, v = int(genes[28]), 0.0, lambda x: (x - RANDOM[name]) / div  # noqa: E731
    per = TR.fwd_ops(st, ticks, int((genes[41:45] > 0).sum()))
    TR.torch.manual_seed(seed)
    q, batches, tests = TR.agent_curve(TR.Net(st, genes, A.V.ENVS[name][2]), name, float(genes[30]), seed, A.V.life_numbers(seed), c[0] + c[1], per, B, float(genes[57]), ticks)
    q = [v(A.V.WORST[name]) if x is None else v(x) for x in q]     # too dear for this budget: the worst return
    raw = v(ret)
    out = dict(N=len(st[5]), E=len(st[2]), voters=int((st[4] >= 0).sum()), groups=len(set(st[4][st[4] >= 0].tolist())), learn=c[1] / c[0], ops=c[0], clips=int(c[5]), skipped=int(c[2]),
               calls_s=c[3], live=raw, raw=raw, batches=batches, secs=time.time() - t0, val=float(np.mean(q)), test=float(np.mean(q)), ops_val=per * (tests + batches * 61 * 16), spiking=int(st[8].sum()))
    return dict(out, **{f"at{k}": float(x) for k, x in enumerate(q)})


def np_mean(R):
    out = {k: (sum if k in ("ops", "ops_val") else max if k == "learn" else np.mean)([r[k] for r in R]) for k in R[0]}
    return dict(out, v=[r["val"] for r in R])                 # the lives one by one


def life(th, t, seed, clips, n_val, test, kw, d):
    if BUDGETS:
        return life_and_training(A.pad(th), seed, n_val, test, kw, d)
    th = A.pad(th)
    genes = A.unpack(th)[1]
    n_val, t0, r = min(n_val, len(d["yv"])), time.time(), np.random.default_rng([seed, 1])
    st, c, h = A.develop(th, d["X"], d["y"], r.integers(0, len(d["y"]), clips), d["C"], seed & 0x7fffffff, **kw)
    out = dict(N=len(st[5]), E=len(st[2]), voters=int((st[4] >= 0).sum()), groups=len(set(st[4][st[4] >= 0].tolist())), learn=c[1] / c[0], ops=c[0], clips=int(c[5]),
               skipped=int(c[2]), calls_s=c[3], live=float(h[-1, 0] / max(h[-1, 1], 1)), secs=time.time() - t0)
    i = r.permutation(len(d["yv"]))[:n_val]
    out["val"] = float((A.frozen(d["Xv"], i, st, d["C"], 1, genes) == d["yv"][i]).mean())
    out["ops_val"] = n_val * d["X"].shape[1] * (2.0 * out["E"] + 7.0 * out["N"] + 2.0 * d["X"].shape[2])
    if test:
        out["test"] = float((A.frozen(d["Xt"], np.arange(len(d["yt"])), st, d["C"], 1, genes) == d["yt"]).mean())
    return out


def costs(D, C, T, clips):
    """The budgets in ops for a task with D channels, C answers, T steps per clip: one unit = forward + backward of one batch of a GRU with 16 units."""
    from . import train as TR
    return [b * 3 * clips * TR.gru_ops(D, 16, C, T) for b in BUDGETS]


def life_and_training(th, seed, n_val, test, kw, d):
    """Development (its length is a gene), then short training by backprop (its learning rate is a gene). Score: accuracy averaged over fixed TOTAL costs, development + reward + learning +
    training all counted: a net that needs less training, or a cheaper development, scores higher at the small budgets."""
    from . import train as TR
    kw = dict(kw)
    control = kw.pop("control", "")
    genes, t0, r, T = A.unpack(th)[1], time.time(), np.random.default_rng([seed, 1]), d["X"].shape[1]
    B = costs(d["X"].shape[2], d["C"], T, 32)
    st, c, h = A.develop(th, d["X"], d["y"], r.integers(0, len(d["y"]), int(genes[29])), d["C"], seed & 0x7fffffff, **dict(kw, max_ops=max(B)), shuffle_d=control == "wrong")
    if control == "shuffled":
        st = TR.shuffled(st, seed)
    i = r.permutation(len(d["yv"]))[:n_val]
    parts = [(d["Xv"][i], d["yv"][i])] + ([(d["Xt"][:1000], d["yt"][:1000])] if test else [])
    N = len(st[5])
    ops, batch = TR.fwd_ops(st, T, int((genes[41:45] > 0).sum())), int(genes[51])
    TR.torch.manual_seed(seed & 0x7fffffff)
    q, steps = TR.budget_curve(TR.Net(st, genes, d["C"]), d, float(genes[30]), seed, c[0] + c[1], ops, B, parts, batch)
    raw = float((A.frozen(parts[0][0], np.arange(len(i)), st, d["C"], 1, genes) == parts[0][1]).mean())
    out = dict(N=N, E=len(st[2]), voters=int((st[4] >= 0).sum()), groups=len(set(st[4][st[4] >= 0].tolist())), learn=c[1] / c[0], ops=c[0], clips=int(c[5]), skipped=int(c[2]), calls_s=c[3],
               live=raw, raw=raw, batches=steps, secs=time.time() - t0, val=float(q[:, 0].mean()), ops_val=len(BUDGETS) * len(i) * ops + 3 * batch * steps * ops, spiking=int(st[8].sum()))
    out.update({f"at{k}": float(q[k, -1]) for k in range(len(q))})
    if test:
        out["test"] = float(q[:, 1].mean())
    return out


def need(t):
    if t.startswith("std_"):                                 # standard tasks, tasks2/standard.py
        from ..tasks2 import standard
        DATA[t] = standard.load(t[4:])
        return
    for g in [t] if t.startswith("gsc") else [f"gsc_g{k}" for k in (1, 2, 3, 4)] if t.startswith("word") else []:
        load(g)


def begin(path, div_up):
    """Start genome from an earlier run: genes and outputs it did not have get their start value 0; DIVIDE offset raised by div_up."""
    old = np.load(path)["th"]
    x = A.pad(old)
    g = x[A.P:]
    if len(old) < A.DIM:                                     # genes it did not have, or had switched off
        ng = {443 - 25: 16, 417: 15, 413: 11, 395: 11, 382: 9, 381: 8}[len(old)]
        g[ng:] = A.G0[ng:]
    g[g < -50] = A.G0[g < -50]
    x[:A.P] = np.where(x[:A.P] < -50, 0.0, x[:A.P])
    x[A.P - A.NM * A.MO - 4 * A.RF - 9 - (A.NACT + 4) * (A.HH + 1) + A.A_DIV * (A.HH + 1) + A.HH] += div_up
    return x


def signal(q):
    """How repeatable the differences between the genomes are on a task: correlation of their scores in one half of the lives with those in the other half, 0 if not above 0.1.
    A task on which all genomes are at chance only adds noise; it gets weight 0 until some genome does better in both halves."""
    v = np.array([r["v"] for r in q])
    if v.shape[1] < 2:
        return 1.0
    a, b = v[:, ::2].mean(1), v[:, 1::2].mean(1)
    if a.std() < 1e-9 or b.std() < 1e-9:
        return 0.0
    return max(0.0, float(np.corrcoef(ranks(a), ranks(b))[0, 1]) - 0.1)


def ranks(v):
    v = np.asarray(v)
    return np.array([(v < x).mean() + (v == x).mean() / 2 for x in v]) - 0.5       # ties share a rank


def main():
    global LIVES, STEPS, BUDGETS
    a = p.parse_args()
    LIVES, STEPS = a.lives, a.steps
    BUDGETS = [float(x) for x in a.budgets.split(",")] if a.budgets else None
    KW = dict(max_ops=a.max_ops)
    T, t0 = a.tasks.split(","), time.time()
    assert all(t in ("gsc_g1", "gsc_g2", "gsc_g3", "gsc_g4") or t.startswith(("pat", "word", "std_", "env_")) for t in T), "gsc_g5 is held out; plain gsc contains its words"
    from ..tasks2.standard import HELD
    assert not set(T) & set(HELD), "held-out task"
    fh = open(a.out + ".log", "a")
    say = lambda s: (print(s, flush=True), fh.write(s + "\n"), fh.flush())  # noqa: E731
    for t in T:
        need(t)
    ck, rng = a.out + "_ck.npz", np.random.default_rng([a.seed, 77])
    sd = lambda it, k: int(np.random.default_rng([a.seed, it + 1, k]).integers(1 << 31))  # noqa: E731
    tot = np.zeros(3)                                        # forward ops of lives, learning ops, validation ops: everything the ES has spent

    def run(js):
        R = list(pool.map(job, js))
        tot[:] += np.sum([[r["ops"], r["learn"] * r["ops"], r["ops_val"]] for r in R], 0)
        return R
    with ProcessPoolExecutor(a.workers, mp_context=mp.get_context("fork")) as pool:   # a killed worker raises; the run resumes from its checkpoint
        if os.path.exists(ck):
            z = np.load(ck)
            th, th0, m, v, it0 = z["th"], z["th0"], z["m"], z["v"], int(z["it"]) + 1
            tot[:] = z["tot"]
            say(f"resumed at iteration {it0}")
        else:
            say("config " + json.dumps(vars(a)) + f" P {A.P} genes {len(A.GENES)}")
            c = [begin(a.init, a.div_up)] if a.init else [A.start([a.seed, q]) for q in range(a.n_starts)]
            q = [run([(x, t, sd(-1, k), a.clips, a.n_val, False, KW) for x in c]) for k, t in enumerate(T)]
            s = np.mean([[r["val"] for r in x] for x in q], 0)
            if a.weigh and len(c) > 1:                       # random starts: weighted ranks, so no task counts by its scale
                s = np.sum([signal(x) * ranks([r["val"] for r in x]) for x in q], 0)
                say("start weights " + " ".join(f"{t} {signal(x):.2f}" for t, x in zip(T, q)))
            if a.init:
                q = np.load(a.init)
                tot[:] += q["tot"] if "tot" in q else 0        # cost of the parent run (its own parents: see the page)
            say(f"start: {len(c)} {'given genome' if a.init else 'random policies'}, mean val best 5 {np.round(np.sort(s)[::-1][:5], 3)} median {np.median(s):.3f} | {time.time() - t0:.0f}s")
            th = th0 = c[int(np.argmax(s))]
            m, v, it0 = np.zeros(A.DIM), np.zeros(A.DIM), 0
        for it in range(it0, a.iters):
            e = np.random.default_rng([a.seed, it, 5]).normal(size=(a.pairs, A.DIM))
            pop = [th] + [th + s * a.sigma * x for x in e for s in (1, -1)]
            now = T if not a.sample else [T[k] for k in np.sort(np.random.default_rng([a.seed, it, 9]).permutation(len(T))[:a.sample])]
            R = [run([(x, t, sd(it, k), a.clips, a.n_val, False, KW) for x in pop]) for k, t in enumerate(now)]
            wt = np.array([signal(q[1:]) for q in R]) if a.weigh else np.ones(len(R))
            f = np.sum([c * ranks([r["val"] for r in q[1:]]) for c, q in zip(wt, R)], 0) / max(wt.sum(), 1e-9)
            g = ((f[::2] - f[1::2])[:, None] * e).mean(0) / a.sigma
            m, v = 0.9 * m + 0.1 * g, 0.99 * v + 0.01 * g * g
            th = th + a.lr * (m / (1 - 0.9 ** (it + 1))) / (np.sqrt(v / (1 - 0.99 ** (it + 1))) + 1e-8)
            tmp = ck[:-4] + "_tmp.npz"
            np.savez(tmp, th=th, th0=th0, m=m, v=v, it=it, tot=tot)
            os.replace(tmp, ck)
            if it % a.print_every and it < a.iters - 1:
                continue
            say(f"it {it} centre " + " ".join(f"{t} {q[0]['val']:.3f}" for t, q in zip(now, R)) + " pop mean " + " ".join(f"{np.mean([r['val'] for r in q]):.3f}/{max(r['val'] for r in q):.3f}" for q in R)
                + (" weights " + "/".join(f"{x:.2f}" for x in wt) if a.weigh else "") + " | centre N " + "/".join(str(q[0]["N"]) for q in R) + " E " + "/".join(str(q[0]["E"]) for q in R) + " voters " + "/".join(f"{q[0]['voters']}({q[0]['groups']})" for q in R)
                + f" learn/fwd {np.mean([q[0]['learn'] for q in R]):.2f} max {max(r['learn'] for q in R for r in q):.2f} over bound {sum(r['learn'] > 1.01 for q in R for r in q)} clips centre {"/".join(str(q[0]['clips']) for q in R)} min {min(r['clips'] for q in R for r in q)} N max {max(r['N'] for q in R for r in q)} | ES ops fwd {tot[0]:.2e} learn {tot[1]:.2e} val {tot[2]:.2e} | {time.time() - t0:.0f}s")
            if a.sample and (it + 1) % a.full_every == 0:
                q = run([(th, t, sd(10 ** 6, k), a.clips, a.n_val, False, KW) for k, t in enumerate(T)])
                say(f"all tasks after it {it}: " + " ".join(f"{t} {r['val']:.3f}(N{r['N']:.0f})" for t, r in zip(T, q)))
        for who, x, more in (("start", th0, {}), ("final", th, {})) + ((("CONTROL final, wrong dopamine", th, dict(control="wrong")), ("CONTROL final, shuffled wiring", th, dict(control="shuffled"))) if BUDGETS else ()):
            for t in T:
                q = run([(x, t, 10_000_000 + 1000 * a.seed + s, a.clips, 1000 if BUDGETS else 100000, True, dict(KW, **more)) for s in range(a.n_test_dev)])
                mu = lambda k: np.mean([r[k] for r in q])  # noqa: E731
                say(f"{who} {t} TEST {mu('test'):.3f} sd {np.std([r['test'] for r in q]):.3f} val {mu('val'):.3f} N {mu('N'):.0f} E {mu('E'):.0f} voters {mu('voters'):.0f} groups {mu('groups'):.1f} N/P {mu('N') / A.DIM:.2f} learn/fwd_dev {mu('learn'):.2f} ops {mu('ops'):.2e} clips {mu('clips'):.0f} each {[round(r['test'], 3) for r in q]}"
                    + (f" untrained {mu('raw'):.3f} at budgets {[round(mu(f'at{k}'), 3) for k in range(len(BUDGETS))]} spiking {mu('spiking'):.0f} batches {mu('batches'):.0f}" if BUDGETS else ""))
        say("DONE")


if __name__ == "__main__":
    main()
