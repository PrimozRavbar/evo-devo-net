"""--task seqcls (--tasks shd,gsc,...): sequence-classification task registry and the FIXED
normalisation refs of the multi-task ES fitness (set before launch; logged in the config line).
Per member t: s_t = (acc_val_t - RAND_t) / (BP_t - RAND_t); fitness = mean_t s_t.
RAND_t = random ESN (leaky tanh, ridge [final, mean], best of the CONTROL grid by val) at N256, val acc
on the full val pool; BP_t = GRU H128 BPTT (head on [final, mean] h, Adam 3e-3, 15 min, 1 thread)
best-by-val val acc. Sources: runs/shd_ctl/*.log (CONTROL)."""
import numpy as np

from .gsc_groups import GROUPS, HELD_OUT  # noqa: F401

REFS = {                               # ES fitness refs, SAME protocol as the fitness (--sq-fit 600 --sq-val 300):
    "shd": (0.4203, 0.6910),           # mean val acc over 10 readout seeds (data_seeds(1000..1009)), ridge on
    "gsc": (0.2993, 0.8327),           # [final, mean]: RAND = ESN N256 best config, BP = trained GRU H128 (fm head,
}                                      # 15 min BPTT) frozen + ridge. runs/shd_ctl/sub_*.log
SQ_FIT, SQ_VAL = 600, 300              # the protocol the REFS were measured on (asserted at launch)
REFS_TEST = {                          # TEST normalisation (full protocol, acc_test): RAND = ESN N256 best-by-val,
    "shd": (0.6170, 0.8057),           # BP = GRU H128 fm best-by-val trained-head acc_test
    "gsc": (0.6009, 0.8871),
}


def module(t):
    if t == "shd":
        from . import shd as M
    elif t == "gsc":
        from . import gsc as M
    elif t in GROUPS:
        from .gsc_groups import module as group
        M = group(t)
    else:
        raise ValueError(t)
    return M


def check_es(tasks):
    """An ES score never uses a held-out version; plain gsc holds every group's words, so it does not go with the groups."""
    ts = members(tasks)
    assert not set(ts) & set(HELD_OUT), f"{HELD_OUT} is held out: never in an ES score"
    assert "gsc" not in ts or not set(ts) & set(GROUPS), "gsc contains the words of every group, the held-out one included"
    return ts


def members(tasks):
    ts = [t for t in tasks.split(",") if t]
    assert ts and len(set(ts)) == len(ts) and all(t in REFS for t in ts), tasks
    for t in ts:
        assert REFS[t][0] is not None and REFS[t][1] > REFS[t][0], f"seqcls: refs for {t} not set"
    return ts


def norm(t, acc, test=False):
    r, b = (REFS_TEST if test else REFS)[t]
    return (acc - r) / (b - r)


def input_dim(tasks):
    """gcd of member input dims (game-gene in_C must divide every member's din)."""
    return int(np.gcd.reduce([module(t).DIN for t in tasks.split(",") if t]))
