"""BAR: a standard GRU trained by backprop from scratch, scored at the same TOTAL costs as the genomes' nets (es.py --budgets). Size and learning rate by validation, per task.
argv (moving agents as env_<name>): <budgets> <seeds> <task,...>"""
import sys, time
sys.path[:0] = ['.']
import numpy as np
from evo_devo_net.answer import es as S, train as TR, envs as V
S.BUDGETS, seeds = [float(x) for x in sys.argv[1].split(",")], int(sys.argv[2])
def agent_bar(t):
    e, D, A, _, div = V.ENVS[t]
    t0, best, B = time.time(), None, S.costs(D, A, 1, 320)
    for H in (8, 16, 32, 64):
        for lr in (3e-3, 1e-2, 3e-2, 1e-1):
            for ex in (0.03, 0.1, 0.3):
                def go(s):
                    TR.torch.manual_seed(s)
                    return [(x - S.RANDOM[t]) / div for x in TR.agent_curve(TR.GRU(D, A, H), t, lr, s, V.life_numbers(s), 0.0, TR.gru_ops(D, H, A, 1), B, ex, 1)[0]]
                q = np.mean([go(s) for s in range(seeds)], 0)
                if best is None or q.mean() > best[0].mean():
                    best = q, H, lr, ex, go
    q = np.mean([best[4](1000 + s) for s in range(2 * seeds)], 0)              # fresh seeds: the chosen setting was picked on the others
    print(f"env_{t} GRU H {best[1]} lr {best[2]} explore {best[3]} val {best[0].mean():.3f} TEST {q.mean():.3f} at budgets {np.round(q, 3).tolist()} | {time.time() - t0:.0f}s", flush=True)


for t in sys.argv[3].split(","):
    if t.startswith("env_"):
        agent_bar(t[4:])
        continue
    S.need("std_" + t)
    d, t0, best = S.DATA["std_" + t], time.time(), None
    T, D = d["X"].shape[1:]
    B = S.costs(D, d["C"], T, 32)
    for H in (4, 8, 16, 32):
        for lr, batch in [(lr, b) for lr in (1e-2, 3e-2, 1e-1, 3e-1) for b in (8, 32)]:
            q = []
            for s in range(seeds):
                TR.torch.manual_seed(s)
                q.append(TR.budget_curve(TR.GRU(D, d["C"], H), d, lr, s, 0.0, TR.gru_ops(D, H, d["C"], T), B, [(d["Xv"][:300], d["yv"][:300]), (d["Xt"][:1000], d["yt"][:1000])], batch)[0])
            q = np.mean(q, 0)
            if best is None or q[:, 0].mean() > best[0][:, 0].mean():
                best = q, H, lr, batch
    print(f"{t} GRU H {best[1]} lr {best[2]} batch {best[3]} val {best[0][:, 0].mean():.3f} TEST {best[0][:, 1].mean():.3f} at budgets {np.round(best[0][:, 1], 3).tolist()} | {time.time() - t0:.0f}s", flush=True)
