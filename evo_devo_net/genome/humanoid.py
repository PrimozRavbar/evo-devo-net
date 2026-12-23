"""Task: MuJoCo Humanoid-v5 (gymnasium 1.x, same env as baselines/ppo_humanoid.py): 348 obs, 17 actions in
[-0.4, 0.4], frame skip 5; reward, termination (torso z outside [1, 2]) and reset noise (0.01) are gymnasium's.
The genome game uses the cheetah layout: one sensor HN per obs dim (row 0, centred), one motor HN per action
(row H-1, centred), the seed hidden block unchanged. Fixed I/O game rules (no learning):
  sensor k reads tanh((obs_k - mu_k) / s_k), mu/s fixed tables (seeded random-action run, computed once);
  action j = ACT_HI * x(motor j) (x = tanh in [-1, 1], so the action is inside the bounds; 1 multiply per motor)."""
from __future__ import annotations


import numpy as np

ENV_ID = "Humanoid-v5"
N_OBS, N_ACT = 348, 17
ACT_HI = 0.4
SCALE_SEED, SCALE_STEPS = 12345, 3000

_TAB = None


def _make():
    import gymnasium as gym
    return gym.make(ENV_ID).unwrapped                                     # no wrappers; the game caps T_s itself


def obs_table() -> tuple[np.ndarray, np.ndarray]:
    """Fixed sensor map (mu, s): mean and max(2 sd, 0.1) of each obs dim under uniform random actions,
    seeded run of SCALE_STEPS steps with resets on termination. Same in every episode and seed."""
    global _TAB
    if _TAB is None:
        env = _make()
        rng = np.random.default_rng(SCALE_SEED)
        o, _ = env.reset(seed=SCALE_SEED)
        obs = []
        for i in range(SCALE_STEPS):
            o, _, term, _, _ = env.step(rng.uniform(-ACT_HI, ACT_HI, N_ACT))
            obs.append(o)
            if term:
                o, _ = env.reset(seed=SCALE_SEED + 1 + i)
        obs = np.asarray(obs)
        _TAB = (obs.mean(0), np.maximum(2 * obs.std(0), 0.1))
    return _TAB


class HumanoidBody:
    """Same interface as body.Body for the plain cheetah path (no dr/push/cmd/cripple)."""

    def __init__(self):
        self.env = _make()
        self.d = self.env.data
        self.mu, self.s = obs_table()
        self.o = np.zeros(N_OBS)
        self.terminated = False
        self.sim_wall = 0.0

    def set_params(self, ep_seed: int, D: float, copy_: bool = False) -> int:
        assert D <= 0 and not copy_, "humanoid: standard model only"
        return 0

    def reset(self, rng: np.random.Generator):
        """Gymnasium reset seeded from the game's rng stream (episode-seed keyed; pair-shared)."""
        self.o, _ = self.env.reset(seed=int(rng.integers(2 ** 31)))
        self.terminated = False

    def sensors(self) -> np.ndarray:
        """(obs - mu) / s; the net applies tanh."""
        return (self.o - self.mu) / self.s

    def step(self, u: np.ndarray) -> float:
        assert not self.terminated
        self.o, r, term, _, _ = self.env.step(ACT_HI * u)
        self.terminated = bool(term)
        return float(r)


def place_io(net, n_obs: int = N_OBS, n_act: int = N_ACT):
    """Move the cheetah seed I/O cells (17 sensors at row 0 cols cx-8.., 6 motors at row H-1 cols cx-3..) to the
    humanoid layout: n_obs sensors at row 0 cols cx - n_obs//2 + k, n_act motors at row H-1 cols cx - n_act//2 + k.
    Hidden seed block and birth roles unchanged (plain layout). Returns the net."""
    from .net import FREE, MOTOR, SENSOR
    assert not (net.pools or net.motor_units or net.rf or net.pop or net.px or net.mt), "humanoid: plain layout only"
    H, W, cx = net.H, net.W, net.W // 2
    assert W >= n_obs + 2 and W >= n_act + 2
    net.role[net.sensors] = FREE
    net.role[net.motors] = FREE
    net.sensors = np.arange(n_obs, dtype=np.int64) + (cx - n_obs // 2)
    net.motors = np.arange(n_act, dtype=np.int64) + ((H - 1) * W + cx - n_act // 2)
    assert (net.role[net.sensors] == FREE).all() and (net.role[net.motors] == FREE).all()
    net.role[net.sensors] = SENSOR
    net.role[net.motors] = MOTOR
    net.n_obs = n_obs
    return net
