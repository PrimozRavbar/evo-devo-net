"""CONTROL only, no policy (hand-written ideal rule, upper-bound check): can output HNs learn speech in life from ONE global number per clip?
argv: <group> <N> <net seed>. Random local net as in output_room_check.py; one output HN per word, no trained head; answer = strongest output HN.
Each synapse uses only: its source's state at clip end and clip mean (minus the source's slow running mean), its output HN's activity, whether that HN
gave the answer, and the global reward (1 right, 0 wrong).
 dopamine: only the answering HN's synapses change, dw = lr (reward - own activity) x source; answers explore with probability eps.
 told: CONTROL, every output HN is told the right answer (supervised delta rule, the most such a rule can do) | ridge: full trained head.
lr by validation accuracy; TEST at 300 .. 40000 clips lived."""
import sys, time
import numpy as np
T, N, S, T0 = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), time.time()
sys.argv = ["x", T, str(N), "nets-only"]
src = open("scripts/output_room_check.py").read().split("\nfor s in (11, 12):")[0]
exec(src)                                                    # M, n, net()
run = net(S)
Xtr, ytr, _, Xte, yte = M.data5()
fp, vp = M.pools()
nt = getattr(M, "N_TEST", None) or len(yte)


def feats(X, idx):
    p = [run(np.asarray(M.seqs(X[idx[i:i + 128]]), np.float64)) for i in range(0, len(idx), 128)]
    return np.vstack([np.hstack(q) for q in p])


F, V, Q = feats(Xtr, fp), feats(Xtr, vp), feats(Xte, np.arange(nt))
yf, yv, yq, C = ytr[fp], ytr[vp], yte[:nt], M.NCLS
print(T, "N", N, "net", S, "fit clips", len(F), "val", len(V), "test", len(Q), f"| {time.time() - T0:.0f}s", flush=True)
MARK = (300, 1000, 3000, 10000, 20000, 40000)


def live(arm, lr, seed, eps=.1):
    r = np.random.default_rng(seed)
    W, mu, sd, out, win = np.zeros((C, F.shape[1])), F[0].copy(), 0.1, [], 0
    for k in range(1, MARK[-1] + 1):
        i = r.integers(len(F))
        mu += (F[i] - mu) / min(k + 1, 1000)
        x = F[i] - mu
        y = W @ x + 1 / C
        g = lr / (x @ x + 1e-6)                              # x.x = the output HN's own total input power (local to it)
        if arm == "told":
            W += g * np.outer((np.arange(C) == yf[i]) - y, x)
        else:
            a = r.integers(C) if r.random() < eps else int(np.argmax(y + 1e-6 * r.random(C)))
            W[a] += g * ((a == yf[i]) - y[a]) * x
        if k in MARK:
            out.append([(((Z - mu) @ W.T).argmax(1) == t).mean() for Z, t in ((V, yv), (Q, yq))])
    return np.array(out)


RAW = (F, V, Q)
for pre in ("raw", "sd", "white"):                           # sd: each source / its own sd | white: decorrelated states (what lateral wiring could reach)
  if pre != "raw":
    m, e = RAW[0].mean(0), RAW[0].std(0) + 1e-6
    tr = [(Z - m) / e for Z in RAW]
    if pre == "white":
        w, U = np.linalg.eigh(tr[0].T @ tr[0] / len(tr[0]))
        tr = [Z @ U / np.sqrt(w + 1e-2) for Z in tr]
    F, V, Q = tr
  for arm in ("dopamine", "told"):
      res = {lr: live(arm, lr, 0) for lr in (.003, .01, .03, .1, .3, 1.)}
      for j, k in enumerate(MARK):
          b = max(res, key=lambda q: res[q][j, 0])
          print(f"  {pre} {arm} {k} clips: lr {b} val {res[b][j, 0]:.3f} TEST {res[b][j, 1]:.3f} | {time.time() - T0:.0f}s", flush=True)
