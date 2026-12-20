"""Checkpoint / resume of a whole training run (train_scale.py --save-every / --resume).

The run state is pickled as a whole: the ScaleMAPPO object (hypernet tensors, traces, statistics, banks, game
state, wake state, TD weights, MuJoCo models and data, the env's generators and numpy rng, the policy, Adam,
the alpha learner, the iteration counter), plus the global RNGs (torch, numpy, python) and the caller's extras
(log position, running best). Written atomically: a temporary file, fsync, then rename.
"""
from __future__ import annotations

import os
import pickle
import random

import numpy as np
import torch


def save_ckpt(path: str, algo, extra: dict | None = None) -> None:
    state = {"algo": algo, "extra": extra or {},
             "rng": {"torch": torch.get_rng_state(), "numpy": np.random.get_state(), "python": random.getstate()}}
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump(state, f, protocol=pickle.HIGHEST_PROTOCOL)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def load_ckpt(path: str):
    """Returns (algo, extra) and restores the global RNGs."""
    with open(path, "rb") as f:
        state = pickle.load(f)
    r = state["rng"]
    torch.set_rng_state(r["torch"])
    np.random.set_state(r["numpy"])
    random.setstate(r["python"])
    return state["algo"], state["extra"]
