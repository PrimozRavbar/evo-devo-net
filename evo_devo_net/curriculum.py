"""Curriculum over stages (agent count, task, wiring cost, ...).

The shared policy scores candidate targets by their features, never by agent IDs,
so the same weights run with any number of agents. Learning a task with few agents
and then moving to 32 is much faster than starting with 32: with many hidden agents
wiring at random, the rare useful connection is hard to find.
"""
from __future__ import annotations

import copy

import torch

from .config import Config
from .mappo import MAPPO


def run_curriculum(base: Config, stages: list[dict], device: torch.device, callback=None):
    """stages: list of dicts with keys from EnvConfig / PPOConfig plus 'iterations'.

    Example: [{"n_agents": 8, "iterations": 60}, {"n_agents": 32, "iterations": 60}]
    Returns (algo of the last stage, history with a 'stage' field)."""
    state, history, algo = None, [], None
    for s, stage in enumerate(stages):
        cfg = copy.deepcopy(base)
        for k, v in stage.items():
            if k == "iterations":
                cfg.ppo.iterations = v
            elif hasattr(cfg.env, k):
                setattr(cfg.env, k, v)
            elif hasattr(cfg.ppo, k):
                setattr(cfg.ppo, k, v)
            else:
                raise KeyError(k)
        algo = MAPPO(cfg, device)
        if state is not None:
            algo.model.load_state_dict(state)
        offset = len(history)

        def cb(rec, s=s, offset=offset):
            rec["stage"] = s
            rec["iter"] += offset
            if callback is not None:
                callback(rec)

        history += algo.train(callback=cb)
        state = algo.model.state_dict()
    return algo, history
