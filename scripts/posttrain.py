"""Short training after development, TEST accuracy after 0, 10, 30, 100, 300 batches of 32. Learning rate per net type by validation at the last step.
grown = the genome's net; shuffled = its links and weights redrawn (CONTROL); gru = standard GRU with about as many weights. argv: <genome.npz|hand> <seeds> <task,...>"""
import sys, time
sys.path[:0] = ['.', 'scripts']
import numpy as np, torch
from evo_devo_net.answer import es as S, train as TR
A, AT = S.A, (0, 10, 30, 100, 300)
seeds = int(sys.argv[2])
if sys.argv[1] == "hand":
    from answer_hand_std import G
    th, n0 = G(-6., 2., scale=5.), 200
else:
    th, n0 = A.pad(np.load(sys.argv[1])["th"]), 64
genes = A.unpack(th)[1]
for t in sys.argv[3].split(","):
    S.need("std_" + t)
    d, t0, res = S.DATA["std_" + t], time.time(), {}
    P = [A.develop(th, d["X"], d["y"], np.random.default_rng([s, 1]).integers(0, len(d["y"]), 1500), d["C"], s, n0=n0, max_ops=1e11)[0] for s in range(seeds)]
    E, D = np.mean([len(p[2]) for p in P]), d["X"].shape[2]
    H = max(4, int((-(D + 2) + np.sqrt((D + 2) ** 2 + 4 * E / 3)) / 2))
    for kind in ("grown", "shuffled", "gru"):
        for lr in (3e-3, 1e-2):
            q = []
            for s in range(seeds):
                torch.manual_seed(s)
                net = TR.GRU(D, d["C"], H) if kind == "gru" else TR.Net(P[s] if kind == "grown" else TR.shuffled(P[s], s), genes, d["C"])
                o = TR.train(net, d, lr, s, AT)
                q.append([o[k] for k in AT])
            q = np.mean(q, 0)
            if kind not in res or q[-1, 0] > res[kind][-1, 0]:
                res[kind] = q
    print(f"{t:9s} N {np.mean([len(p[5]) for p in P]):.0f} E {E:.0f} GRU H {H} | " + " | ".join(f"{k} " + " ".join(f"{x:.3f}" for x in res[k][:, 1]) for k in res) + f" | {time.time() - t0:.0f}s", flush=True)
