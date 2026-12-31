"""All standard tasks, one life of <clips> clips each, TEST. Columns: chance (most frequent answer), genomes (unchanged, validation-free), CONTROL random net + hand-written
reward rule (setting by validation), CONTROL GRU by backprop (gets the right answers, same clips once, lr by validation). argv: <clips> <seeds> <genome.npz,...> [task,...]"""
import sys, time
sys.path[:0] = ['.']
import numpy as np, torch
from evo_devo_net.answer import es as S
from evo_devo_net.tasks2 import standard
torch.set_num_threads(1)
n, seeds, G = int(sys.argv[1]), int(sys.argv[2]), [g for g in sys.argv[3].split(",") if g != "none"]
T = sys.argv[4].split(",") if len(sys.argv) > 4 else standard.NAMES
h = open("scripts/answer_bar_words.py").read()
src = h[h.index("def net("):h.index("sd, sets = 777")]
N = 300
exec(src)


def gru(d, o, lr, seed, H=64):
    torch.manual_seed(seed)
    f, g = torch.nn.GRU(d["X"].shape[2], H, batch_first=True), torch.nn.Linear(2 * H, d["C"])
    opt = torch.optim.Adam([*f.parameters(), *g.parameters()], lr)
    out = lambda X: (lambda z: g(torch.cat([z[:, -1], z.mean(1)], 1)))(f(torch.as_tensor(X))[0])  # noqa: E731
    for k in range(0, len(o), 16):
        q = o[k:k + 16]
        loss = torch.nn.functional.cross_entropy(out(d["X"][q]), torch.as_tensor(d["y"][q]))
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(f.parameters(), 1.0); opt.step()  # noqa: E702
    with torch.no_grad():
        return [float((out(d["X" + k]).argmax(1).numpy() == d["y" + k]).mean()) for k in ("v", "t")]


for t in T:
    t0 = time.time()
    S.need("std_" + t)
    d = S.DATA["std_" + t]
    O = [np.random.default_rng([s, 1]).integers(0, len(d["y"]), n) for s in range(seeds)]
    r = [f"{t:10s} C {d['C']:2d} chance {np.bincount(d['yt']).max() / len(d['yt']):.3f}"]
    for g in G:
        q = [S.job((np.load(g)["th"], "std_" + t, s, n, 2000, True, dict(max_ops=1e11))) for s in range(seeds)]
        r.append(f"{g.split('/')[-1][:-4]} {np.mean([z['test'] for z in q]):.3f} (N {np.mean([z['N'] for z in q]):.0f} learn {np.mean([z['learn'] for z in q]):.2f})")
    best = (-1,)
    for z in ((.25, 0., .1), (.5, .6, .3), (1., .6, 1.)):
        fs = [net(s, *z, D=d["X"].shape[2], k_in=min(2, d["X"].shape[2])) if d["X"].shape[2] >= 5 else None for s in range(seeds)]
        if fs[0] is None:
            break
        F = [(f(d["X"][o]), f(d["Xv"]), f(d["Xt"])) for f, o in zip(fs, O)]
        for lr in (.03, .1, .3):
            a = [[(life(f, d["y"][o], v, d["C"], lr, np.random.default_rng(s)) == y).mean() for v, y in ((fv, d["yv"]), (ft, d["yt"]))] for s, ((f, fv, ft), o) in enumerate(zip(F, O))]
            best = max(best, tuple(np.mean(a, 0)))
    r.append(f"rule N{N} {best[1]:.3f}" if len(best) > 1 else "rule n/a (fewer than 5 channels)")
    a = max(tuple(np.mean([gru(d, o, lr, s) for s, o in enumerate(O)], 0)) for lr in (1e-3, 3e-3, 1e-2))
    r.append(f"GRU backprop {a[1]:.3f}")
    print(" | ".join(r) + f" | {time.time() - t0:.0f}s", flush=True)
    del S.DATA["std_" + t]
