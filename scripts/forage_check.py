"""CONTROL / task check (info only): food/poison foraging, --task forage (tasks2/forage.py).
Same pipeline, trials and seeds as the reported TEST of --task forage (FORAGE_SEED): fit/valx
trials driven by the exploration controller, ridge to the soft-normalised value gradient, closed
loop on val (alpha by valx MSE; config picked by closed-loop val score) and test (refit fit+valx).
esn: random DENSE leaky tanh ESN (dense recurrent N x N, normal / sqrt(N) * rho; every neuron sees
  all din channels, U[-in, in]); grid (rho, in, leak); x = 0 at each trial start.
gru: GRU-H trained by BPTT (Adam 1e-3, batch 64 trials, MSE to ghat at every step) on FRESH
  exploration trials (independent seeds); its own linear head steers closed loop; checkpoint by
  closed-loop val score every 250 steps; test once.
ref: teacher-gradient controller (upper bound), blind controller (cue-free), sensors-only ridge.
Example: python scripts/forage_check.py --model esn --N 200"""
import argparse
import itertools
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from evo_devo_net.tasks2 import forage as F  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--model", choices=["esn", "gru", "ref"], required=True)
p.add_argument("--N", type=int, default=200)
p.add_argument("--grid", default="full", help="full | rho,in,leak (one point)")
p.add_argument("--steps", type=int, default=3000)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--mode", default="multi", help="multi | poison")
a = p.parse_args()
t0 = time.time()
S = F.FORAGE_SEED
M = a.mode
DIN = F.input_dim(M)
print(f"forage mode {M} din {DIN}", flush=True)


def fmt(r):
    return (f"score_val {r['score_val']:+.4f} score_test {r['score_test']:+.4f} (sd {r['score_test_sd']:.3f}) "
            f"r2_val {r['r2_val']:.4f} r2_cl_test {r['r2_cl_test']:.4f} alpha {r['alpha']:.0e} | teacher_test "
            f"{r['teacher_test']:+.4f} blind_test {r['blind_test']:+.4f}")


if a.model == "ref":
    r = F.evaluate_forage(lambda B: (lambda u: u), S, True, mode=M)
    print(f"RESULT CONTROL sensors-only ridge (N {DIN}) {fmt(r)} | {time.time() - t0:.0f}s", flush=True)
    print(f"RESULT CONTROL teacher-gradient controller score_val {r['teacher_val']:+.4f} score_test "
          f"{r['teacher_test']:+.4f} | blind controller score_val {r['blind_val']:+.4f} score_test "
          f"{r['blind_test']:+.4f} | trials val {F.N_VAL} test {F.N_TEST} T {F.T_TRIAL}", flush=True)
elif a.model == "esn":
    N = a.N
    grid = (list(itertools.product([0.9, 1.1], [0.2, 0.6], [0.3, 1.0])) if a.grid == "full"
            else [tuple(float(x) for x in a.grid.split(","))])
    best = None
    for gi, (rho, ins, leak) in enumerate(grid):
        rng = np.random.default_rng([a.seed, gi, N])
        Wt = (rng.standard_normal((N, N)) / np.sqrt(N) * rho).T.copy()
        Win = rng.uniform(-ins, ins, (DIN, N))
        b = rng.uniform(-0.2, 0.2, N)

        def make_step(B):
            st = [np.zeros((B, N))]

            def step(u):
                st[0] = (1 - leak) * st[0] + leak * np.tanh(st[0] @ Wt + u @ Win + b)
                return st[0]
            return step

        r = F.evaluate_forage(make_step, S, True, mode=M)
        print(f"  esn N {N} rho {rho} in {ins} leak {leak} {fmt(r)} | {time.time() - t0:.0f}s", flush=True)
        if best is None or r["score_val"] > best[0]["score_val"]:
            best = (r, rho, ins, leak)
    r = best[0]
    print(f"RESULT CONTROL esn N {N} (dense) best-by-val {fmt(r)} (rho {best[1]} in {best[2]} leak "
          f"{best[3]}) | {time.time() - t0:.0f}s", flush=True)
else:
    import torch
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    H = a.N
    rnn = torch.nn.GRU(DIN, H, batch_first=True)
    head = torch.nn.Linear(H, 2)
    params = list(rnn.parameters()) + list(head.parameters())
    opt = torch.optim.Adam(params, 1e-3)
    cell = torch.nn.GRUCell(DIN, H)

    def sync():
        with torch.no_grad():
            cell.weight_ih.copy_(rnn.weight_ih_l0)
            cell.weight_hh.copy_(rnn.weight_hh_l0)
            cell.bias_ih.copy_(rnn.bias_ih_l0)
            cell.bias_hh.copy_(rnn.bias_hh_l0)

    def make_step(B):
        st = [torch.zeros(B, H)]

        def step(u):
            with torch.no_grad():
                st[0] = cell(torch.tensor(u, dtype=torch.float32), st[0])
            return st[0].numpy().astype(np.float64)
        return step

    def readout(x):
        with torch.no_grad():
            return head(torch.tensor(x, dtype=torch.float32)).numpy().astype(np.float64)

    def closed(n, stream):
        sync()
        return F.run_closed(make_step, readout, n, S, stream, M)

    best = (-np.inf, 0, None)
    for s in range(a.steps):
        _, U, Y, _ = F.run_open(None, 64, 10 ** 7 + 1000 * a.seed + s, 0, mode=M)
        pred = head(rnn(torch.tensor(U, dtype=torch.float32))[0])
        loss = ((pred - torch.tensor(Y.reshape(64, F.T_TRIAL, 2), dtype=torch.float32)) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if (s + 1) % 250 == 0 or s == a.steps - 1:
            sv, r2v = closed(F.N_VAL, 3)
            if sv.mean() > best[0]:
                best = (float(sv.mean()), s + 1, [q.detach().clone() for q in params])
            print(f"  gru H {H} step {s + 1} loss {loss.item():.4f} cl score_val {sv.mean():+.4f} r2_cl_val "
                  f"{r2v:.4f} | {time.time() - t0:.0f}s", flush=True)
    with torch.no_grad():
        for q, v in zip(params, best[2]):
            q.copy_(v)
    st, r2t = closed(F.N_TEST, 4)
    print(f"RESULT CONTROL gru H {H} BPTT steps {a.steps} (fresh exploration trials, batch 64) best-val "
          f"step {best[1]} score_val {best[0]:+.4f} score_test {st.mean():+.4f} (sd {st.std():.3f}) "
          f"r2_cl_test {r2t:.4f} teacher_test {F.run_policy(F.N_TEST, S, 4, 'teacher', M).mean():+.4f} params "
          f"{sum(q.numel() for q in params)} | {time.time() - t0:.0f}s", flush=True)
