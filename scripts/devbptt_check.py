"""Regime A test on char-LM (tiny Shakespeare): does the developed net train with BPTT faster than
backprop alone? (USER criterion 1 of "beating backprop".)

1. DEVELOP (framework): genome runs/devnet/CLGRP_charlm_screen_s0_theta.npy, unchanged, develops a net
   with the devnet game; game flags from that run's log config line (group layout C 5, task charlm),
   only the grid is set (--grid 32: H W 32, in_cols 32, T_d 8000, the run's scale-fit size-32 grid).
   Development stream = the charlm task's own stream (tasks2/charlm.dev_stream, one-hot chars in the
   fixed vocab permutation), seed game.CHARLM_DEV_TEST_SEED + --seed, net seed --seed.
2. EXPORT: frozen net -> torch RecNet (devppo_check.export / torch_modules), checked against
   Net.frozen_batch (float64, max abs err logged).
3. STEP 0: ridge readout on the frozen net (tasks2/charlm.evaluate_charlm: 20k fit chars, alpha on
   5k val, 20k test), before any training. dev and rand arms.
4. BPTT (post-development learner, allowed in regime A by user direction), same protocol as
   scripts/charlm_check.py (GRU): batch 32, seq 100 (state from 0 each batch), Adam, grad clip 1.0,
   eval on the first 20000 chars of val / test from state 0. Input = one-hot in the charlm vocab
   permutation (dev/rand); GRU uses Embedding(65, 32) as charlm_check.
   Arms:
     dev  : developed net; trainable = recurrent weights on their developed sparse mask, input
            weights on their mask, biases, linear readout n -> 65 (leak fixed unless --train-leak).
     rand : CONTROL random_like(dev): same N, in-degree multiset, #gate synapses, input mask rows
            permuted, ESN init rho 0.9. Same trainables.
     gru  : CONTROL GRU H (--H, default 256), as charlm_check.
FLOPs (analytic): fwd per char F (dev/rand: devppo fwd_flops + readout 2nV + V; gru: 3 gates
2(32H + H^2) + 10H + readout); training step = 3 F * batch * seq + 10 flops / param (Adam).
Development flops (fwd_dev + learn_dev) logged for the dev arm; step-0 ridge flops logged.
Example: OMP_NUM_THREADS=1 python scripts/devbptt_check.py --arm dev --steps 300 --seed 0
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
import devppo_check as D  # noqa: E402
from evo_devo_net.devnet import game as G  # noqa: E402
from evo_devo_net.tasks2 import charlm as CL  # noqa: E402

GENOME_LOG = "runs/devnet/CLGRP_charlm_screen_s0.log"
GENOME_THETA = "runs/devnet/CLGRP_charlm_screen_s0_theta.npy"
GRIDS = {16: dict(H=16, W=16, in_cols=16, T_d=2000), 32: dict(H=32, W=32, in_cols=32, T_d=8000)}
EVAL_L = 20000


def develop_charlm(grid, seed, log=GENOME_LOG, theta_path=GENOME_THETA, T_d=None):
    with open(log) as fh:
        conf = next(json.loads(ln[7:]) for ln in fh if ln.startswith("config "))
    keys = G.Cfg().dict()
    kw = {k: type(keys[k])(conf[k]) for k in keys if k in conf}
    kw.update(GRIDS[grid])
    if T_d is not None:
        kw["T_d"] = T_d
    kw.update(fit_alpha=0.0)
    cfg = G.Cfg(**kw)
    assert cfg.task == "charlm" and cfg.in_layout == "group"
    spec = G.spec_for(cfg)
    theta = np.load(theta_path)
    assert theta.shape == (spec.P,), (theta.shape, spec.P)
    net = G.Net(cfg, seed)
    U = CL.dev_stream(cfg.T_d, G.CHARLM_DEV_TEST_SEED + seed)
    t0 = time.time()
    net.develop(theta, spec, U)
    net.frozen_flag = True
    c = net.cnt
    info = dict(N=net.N, E=net.edges(), P=spec.P, E_in=int((net.wu[net.alive] != 0).sum()),
                fwd_dev=float(c["fwd"]), learn_dev=float(c["obs"] + c["pol"]),
                dev_s=round(time.time() - t0, 1), T_d=cfg.T_d, coverage=net.retino_coverage())
    return net, info


def onehot_t(ids):
    import torch
    return torch.as_tensor(CL.onehot(np.asarray(ids).ravel()).reshape(*np.shape(ids), -1),
                           dtype=torch.float32)


def build_models(ex, V, train_leak=False):
    import torch
    RecNet = D.torch_modules()[0]
    core = RecNet(ex)
    core.a.requires_grad_(bool(train_leak))
    out = torch.nn.Linear(core.n, V)
    return core, out


def run_rec(core, U):
    """U (B, T, V) -> states (B, T, n) from x = 0."""
    import torch
    x = core.init_state(U.shape[0]).to(U.dtype)
    hs = []
    for t in range(U.shape[1]):
        x = core(x, U[:, t])
        hs.append(core.xof(x))                      # readout reads x only (--twocomp)
    return torch.stack(hs, 1)


def step0(ex):
    """Ridge readout on the frozen net (float64 torch forward of the exported net)."""
    import torch
    RecNet = D.torch_modules()[0]
    m = RecNet(ex, dtype=torch.float64)

    def states(U):
        with torch.no_grad():
            return run_rec(m, torch.as_tensor(U, dtype=torch.float64)[None])[0].numpy()
    return CL.evaluate_charlm(states, CL.CHARLM_SEED, True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arm", choices=["dev", "rand", "gru"], required=True)
    p.add_argument("--grid", type=int, default=32)
    p.add_argument("--T_d", type=int, default=None, help="override development length (tests)")
    p.add_argument("--H", type=int, default=256, help="gru hidden size")
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--seq", type=int, default=100)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--train-leak", type=int, default=0)
    p.add_argument("--mi-twin", type=float, default=0.0,
                   help="CONTROL (arm rand): >0 = MI-DEND twin of the random net, tags B w.p. this")
    p.add_argument("--mi-g", type=float, default=1.0, help="g of every HN in the --mi-twin net")
    p.add_argument("--tc-twin", type=float, default=0.0,
                   help="CONTROL: >0 = TWO-COMP twin of the net, recurrent syns c-tagged w.p. this, r log-uniform")
    p.add_argument("--eval-L", type=int, default=EVAL_L)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--log", default=None)
    a = p.parse_args()
    import torch
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    fh = open(a.log, "a") if a.log else None

    def log(s):
        print(s, flush=True)
        if fh:
            fh.write(s + "\n")
            fh.flush()

    t0 = time.time()
    tr, va, te, V, _ = CL.data()
    log("config " + json.dumps(dict(vars(a), genome=GENOME_THETA, genome_log=GENOME_LOG,
                                    refs=CL.REFS)))
    rng = np.random.default_rng(a.seed)
    if a.arm == "gru":
        emb = torch.nn.Embedding(V, 32)
        rnn = torch.nn.GRU(32, a.H, batch_first=True)
        out = torch.nn.Linear(a.H, V)
        ps = list(emb.parameters()) + list(rnn.parameters()) + list(out.parameters())
        H = a.H
        F = 3 * 2 * (32 * H + H * H) + 10 * H + 2 * H * V + V

        def logits(ids):
            h, _ = rnn(emb(ids))
            return out(h)
        nparam = sum(q.numel() for q in ps)
        log(f"arm gru CONTROL H {H} params {nparam} fwd/char {F}")
    else:
        net, info = develop_charlm(a.grid, a.seed, T_d=a.T_d)
        ex = D.export(net)
        err = D.check_export(net, ex)
        _, fs = net.frozen_batch()
        assert D.fwd_flops(ex) == fs
        log(f"develop {json.dumps(info)} dev_flops {info['fwd_dev'] + info['learn_dev']:.4g} "
            f"export_err {err:.2e} | {time.time() - t0:.0f}s")
        assert err < 1e-5, err
        if a.arm == "rand":
            ex = D.random_like(ex, a.seed)
            log("arm rand CONTROL random_like(dev): same N, in-degrees, #gate syn, input mask (rows permuted)")
            if a.mi_twin > 0:
                ex = D.mi_twin(ex, a.seed, a.mi_twin, a.mi_g)
                a.arm = "randmi"
                log(f"CONTROL mi_twin: same random net, drive synapses tagged B w.p. {a.mi_twin} "
                    f"(E_B {int(ex['TB'].sum())} E_in_B {int(ex['TBI'].sum())}), g {a.mi_g} every HN")
        if a.tc_twin > 0:
            ex = D.tc_twin(ex, a.seed, a.tc_twin)
            a.arm = a.arm + "tc"
            log(f"CONTROL tc_twin: same net, recurrent synapses c-tagged w.p. {a.tc_twin} "
                f"(E_c {int(ex['TC'].sum())}), r log-uniform [0.005, 0.5] per HN")
        r0 = step0(ex)
        log(f"step0 {a.arm} ridge acc_test {r0['acc_test']:.4f} bpc_test {r0['bpc_test']:.3f} "
            f"acc_val {r0['acc_val']:.4f} ridge_flops {r0['readout_flops']:.4g} | {time.time() - t0:.0f}s")
        core, out = build_models(ex, V, a.train_leak)
        ps = [q for q in list(core.parameters()) + list(out.parameters()) if q.requires_grad]
        n = core.n
        F = D.fwd_flops(ex) + 2 * n * V + V
        nparam = int(core.fill.sum() + core.umask.sum()) + n + (n if a.train_leak else 0) + n * V + V

        def logits(ids):
            return out(run_rec(core, onehot_t(ids)))
        log(f"arm {a.arm} N {n} E {int(core.fill.sum())} E_in {int(core.umask.sum())} "
            f"trainable {nparam} fwd/char {F}")
    opt = torch.optim.Adam(ps, lr=a.lr)
    step_fl = 3 * F * a.batch * a.seq + 10 * nparam
    eval_fl = 2 * F * a.eval_L

    def evaluate(d):
        with torch.no_grad():
            z = logits(torch.as_tensor(d[:a.eval_L])[None])[0].double().numpy()
        y = d[1:a.eval_L + 1]
        return CL.softmax_ce(z, y), float((z.argmax(1) == y).mean())

    best, tstep = None, []
    for s in range(a.steps + 1):
        if s % a.eval_every == 0 or s == a.steps:
            bv, av = evaluate(va)
            bt, at = evaluate(te)
            if best is None or bv < best[0]:
                best = (bv, av, bt, at, s)
            sp = np.mean(tstep) if tstep else float("nan")
            log(f"eval {a.arm} step {s} acc_test {at:.4f} bpc_test {bt:.3f} acc_val {av:.4f} "
                f"bpc_val {bv:.3f} train_flops {s * step_fl:.4g} s/step {sp:.3f} | {time.time() - t0:.0f}s")
        if s == a.steps:
            break
        st = rng.integers(0, len(tr) - a.seq - 1, a.batch)
        x = torch.as_tensor(np.stack([tr[i:i + a.seq + 1] for i in st]))
        ts = time.time()
        z = logits(x[:, :-1])
        loss = torch.nn.functional.cross_entropy(z.reshape(-1, V), x[:, 1:].reshape(-1))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(ps, 1.0)
        opt.step()
        tstep.append(time.time() - ts)
    log(f"RESULT{' CONTROL' if a.arm != 'dev' else ''} devbptt charlm arm {a.arm} seed {a.seed} lr {a.lr} "
        f"steps {a.steps} best-val step {best[4]} acc_test {best[3]:.4f} bpc_test {best[2]:.3f} "
        f"train_flops/step {step_fl:.4g} fwd/char {F} params {nparam} s/step {np.mean(tstep):.3f} "
        f"| {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
