"""BAR: a standard GRU trained by backprop from scratch, scored at the same TOTAL costs as the genomes' nets (es.py --budgets). Size and learning rate by validation, per task.
argv: <budgets> <seeds> <task,...>"""
import sys, time
sys.path[:0] = ['.']
import numpy as np
from evo_devo_net.answer import es as S, train as TR
B, seeds = [float(x) for x in sys.argv[1].split(",")], int(sys.argv[2])
for t in sys.argv[3].split(","):
    S.need("std_" + t)
    d, t0, best = S.DATA["std_" + t], time.time(), None
    T, D = d["X"].shape[1:]
    for H in (16, 32, 64):
        for lr in (3e-3, 1e-2, 3e-2):
            q = []
            for s in range(seeds):
                TR.torch.manual_seed(s)
                q.append(TR.budget_curve(TR.GRU(D, d["C"], H), d, lr, s, 0.0, TR.gru_ops(D, H, d["C"], T), B, [(d["Xv"][:300], d["yv"][:300]), (d["Xt"][:1000], d["yt"][:1000])])[0])
            q = np.mean(q, 0)
            if best is None or q[:, 0].mean() > best[0][:, 0].mean():
                best = q, H, lr
    print(f"{t} GRU H {best[1]} lr {best[2]} val {best[0][:, 0].mean():.3f} TEST {best[0][:, 1].mean():.3f} at budgets {np.round(best[0][:, 1], 3).tolist()} | {time.time() - t0:.0f}s", flush=True)
