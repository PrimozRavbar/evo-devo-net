"""--task seqcls (--tasks shd,gsc,...): sequence-classification task registry and the FIXED
normalisation refs of the multi-task ES fitness (set before launch; logged in the config line).
Per member t: s_t = (acc_val_t - RAND_t) / (BP_t - RAND_t); fitness = mean_t s_t.
RAND_t = random ESN (leaky tanh, ridge [final, mean], best of the CONTROL grid by val) at N256, val acc
on the full val pool; BP_t = GRU H128 BPTT (head on [final, mean] h, Adam 3e-3, 15 min, 1 thread)
best-by-val val acc. Sources: runs/shd_ctl/*.log (CONTROL)."""
import numpy as np

REFS = {                               # task: (RAND val acc, BP val acc)
    "shd": (0.5843, 0.7639),           # esn256_grid2 best val (rho 1.1 in 1 leak .01) / gru128_fm_lr3e-3 best val
    "gsc": (0.6166, 0.8988),           # gsc_esn256 best val (rho .99 in .5 leak .1) / gsc_gru128_fm best val
}


def module(t):
    if t == "shd":
        from . import shd as M
    elif t == "gsc":
        from . import gsc as M
    else:
        raise ValueError(t)
    return M


def members(tasks):
    ts = [t for t in tasks.split(",") if t]
    assert ts and len(set(ts)) == len(ts) and all(t in REFS for t in ts), tasks
    for t in ts:
        assert REFS[t][0] is not None and REFS[t][1] > REFS[t][0], f"seqcls: refs for {t} not set"
    return ts


def norm(t, acc):
    r, b = REFS[t]
    return (acc - r) / (b - r)


def input_dim(tasks):
    """gcd of member input dims (game-gene in_C must divide every member's din)."""
    return int(np.gcd.reduce([module(t).DIN for t in tasks.split(",") if t]))
