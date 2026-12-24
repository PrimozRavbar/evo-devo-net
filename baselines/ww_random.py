"""CONTROL: WaterWorld speed, random play and constant-action scores on the held-out 16 seeds (+ 64 extra seeds for random)."""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from baselines.tasks.waterworld import WaterWorld, HELDOUT, N_ACT, EP_LEN


def run(env, seeds, pick):
    env.reset(seeds); R = np.zeros(len(seeds)); done = False
    while not done:
        _, r, done = env.step(pick()); R += r
    return R


env = WaterWorld(16)
rng = np.random.default_rng(0)
t0 = time.time(); R = run(env, HELDOUT, lambda: rng.integers(N_ACT, size=16)); dt = time.time() - t0
print(f"SPEED B16 {16 * EP_LEN / dt:.0f} env-steps/s/core (incl obs)")
print(f"RANDOM heldout16 mean {R.mean():.3f} sd {R.std(ddof=1):.3f} min {R.min():.0f} max {R.max():.0f}")
env64 = WaterWorld(64)
R = run(env64, [8_000_000 + k for k in range(64)], lambda: rng.integers(N_ACT, size=64))
print(f"RANDOM extra64 mean {R.mean():.3f} sd {R.std(ddof=1):.3f}")
for a in range(N_ACT):
    R = run(env, HELDOUT, lambda: np.full(16, a))
    print(f"CONST a{a} heldout16 mean {R.mean():.3f} sd {R.std(ddof=1):.3f}")
