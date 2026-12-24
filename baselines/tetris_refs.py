"""CONTROL references for the Tetris task (baselines/tasks/tetris.py): speed, random policy, scripted greedy placement.
Random: 64 episodes, actions uniform from default_rng(seed). Greedy: 16 episodes (Greedy in tetris.py, not a learner).
Episode seeds 9_000_000 + k (reset_episode), cap 5000 steps."""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from baselines.tasks.tetris import CAP, Environment, Greedy, make_env  # noqa: E402


def run(env, pick, ep_seed):
    env.reset_episode(ep_seed)
    R, n = 0.0, 0
    while n < CAP:
        r, d = env.act(pick(env))
        R += r; n += 1
        if d:
            break
    return R, env.lines, n


def report(tag, out):
    out = np.array(out)
    print(f"{tag} n {len(out)} return {out[:, 0].mean():.3f} sd {out[:, 0].std():.3f} lines {out[:, 1].mean():.3f} "
          f"len {out[:, 2].mean():.1f} capped {int((out[:, 2] >= CAP).sum())}", flush=True)


def main():
    env = make_env("tetris", 0.1)
    rng = np.random.default_rng(0)
    pick = lambda e: int(rng.integers(6))
    run(env, pick, 1)
    t0, n = time.time(), 0
    while time.time() - t0 < 10:
        n += run(env, pick, n)[2]
    print(f"SPEED random policy act() only {n / (time.time() - t0):.0f} steps/s/core", flush=True)
    t0, m = time.time(), 0
    while time.time() - t0 < 10:
        env.reset_episode(m); d = False
        while not d:
            _, d = env.act(int(rng.integers(6))); env.state(); m += 1
    print(f"SPEED act()+state() {m / (time.time() - t0):.0f} steps/s/core", flush=True)
    rng = np.random.default_rng(0)
    report("RANDOM", [run(env, pick, 9_000_000 + k) for k in range(64)])
    report("GREEDY", [run(env, Greedy(), 9_000_000 + k) for k in range(16)])
    report("GREEDY_sticky0.1 (not the task)", [run(Environment("tetris", 0.1), Greedy(), 9_000_000 + k) for k in range(16)])


if __name__ == "__main__":
    main()
