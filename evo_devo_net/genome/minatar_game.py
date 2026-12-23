"""MinAtar game for the Pixel Genome (--env minatar --game space_invaders | asterix), MinAtar 1.0.15.

Game rules (fixed, same as the CONTROL PPO yardstick baselines/ppo_minatar.py):
- sticky actions STICKY = 0.1, difficulty ramping on (MinAtar default), all 6 actions.
- the env RNG (sticky draws + game randomness) is seeded per phase from (episode seed, MINATAR_KEY, phase)
  (phase 0 growth, 1 scoring): pair-shared via the shared episode seed; held-out seeds are fresh.
- growth: T_g game steps, unscored, auto-reset on game over (same RNG stream continues);
  scoring: fresh reset (phase-1 RNG), frozen net, to termination or T_s steps (cap).
- sensor HN k reads 2 * bit - 1 of screen cell (row r, col c, channel ch), k = (r * 10 + c) * n_ch + ch.
- action = argmax of the 6 motor HN outputs; ties -> lowest index (all equal, e.g. all zero -> action 0).
"""
from __future__ import annotations

import numpy as np
from minatar import Environment

STICKY = 0.1
MINATAR_KEY = 11
N_ACT = 6
PIX = 10                                                                   # MinAtar screen 10 x 10
LAYOUT_SEED = 20261224                                                     # fixed rng of the seed hidden-HN placement
C_AXON = 1e-4                                                              # declared fixed axon fee for --env minatar (score units = game points)


def env_seed(ep_seed: int, phase: int) -> int:
    return int(np.random.SeedSequence([int(ep_seed), MINATAR_KEY, int(phase)]).generate_state(1)[0])


def n_channels(game: str) -> int:
    return Environment(game, sticky_action_prob=STICKY).state_shape()[2]


def grid_shape(stride: int) -> tuple[int, int]:
    """Pixel (r, c) owns the (2 s) x (3 s) block at rows 2 s r .., cols 3 s c ..; grid 20 s x 30 s."""
    return 2 * stride * PIX, 3 * stride * PIX


def layout(stride: int, n_ch: int, n_hidden0: int):
    """Fixed seed layout (cells y * W + x). Spacing rule: channel ch of pixel (r, c) at block offset
    (s * (ch // 3), s * (ch % 3)); every other block cell is free (s >= 2: no two sensors adjacent).
    Motors: evenly spaced, column round((k + 0.5) W / 6), on the first sensor-free row at or below H // 2.
    Seed hidden HNs: n_hidden0 cells drawn without replacement from the free cells (not the motor row)
    by a fixed rng (LAYOUT_SEED); same every episode, not aligned to pixels by construction."""
    assert stride >= 2 and n_ch <= 6
    H, W = grid_shape(stride)
    r, c, ch = np.meshgrid(np.arange(PIX), np.arange(PIX), np.arange(n_ch), indexing="ij")
    r, c, ch = r.ravel(), c.ravel(), ch.ravel()                            # order k = (r * 10 + c) * n_ch + ch
    ys = 2 * stride * r + stride * (ch // 3)
    xs = 3 * stride * c + stride * (ch % 3)
    sensors = (ys * W + xs).astype(np.int64)
    srows = set(ys.tolist())
    my = next(y for y in range(H // 2, H) if y not in srows)
    motors = np.array([my * W + int(round((k + 0.5) * W / N_ACT)) for k in range(N_ACT)], np.int64)
    taken = np.zeros(H * W, bool)
    taken[sensors] = True
    taken[my * W:(my + 1) * W] = True
    free = np.flatnonzero(~taken)
    hidden = np.sort(np.random.default_rng(LAYOUT_SEED).choice(free, n_hidden0, replace=False)).astype(np.int64)
    return H, W, sensors, motors, hidden


class MinAtarGame:
    def __init__(self, game: str):
        self.game = game
        self.env = Environment(game, sticky_action_prob=STICKY)
        self.n_ch = self.env.state_shape()[2]

    def start(self, ep_seed: int, phase: int) -> None:
        self.env.seed(env_seed(ep_seed, phase))
        self.env.last_action = 0
        self.env.reset()

    def reset(self) -> None:                                               # growth auto-reset: same rng stream
        self.env.reset()

    def sensors(self) -> np.ndarray:
        return 2.0 * self.env.state().reshape(-1).astype(np.float64) - 1.0

    def step(self, a: int) -> tuple[float, bool]:
        r, d = self.env.act(int(a))
        return float(r), bool(d)


def action_of(u: np.ndarray) -> int:
    """argmax of motor outputs, ties -> lowest index (np.argmax)."""
    return int(np.argmax(u))
