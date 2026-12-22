"""MuJoCo HalfCheetah body (same model as Gymnasium HalfCheetah-v5): 17 obs, 6 torques in [-1, 1],
frame skip 5, reward = forward velocity - 0.1 * sum(torque^2), reset noise 0.1."""
from __future__ import annotations

import os

import mujoco
import numpy as np

FRAME_SKIP = 5
CTRL_COST = 0.1
RESET_NOISE = 0.1
N_OBS, N_ACT = 17, 6

_MODEL = None
_OBS_SCALE = None
_OBS_SD = None


def _model_path() -> str:
    import gymnasium
    return os.path.join(os.path.dirname(gymnasium.__file__), "envs", "mujoco", "assets", "half_cheetah.xml")


def model():
    global _MODEL
    if _MODEL is None:
        _MODEL = mujoco.MjModel.from_xml_path(_model_path())
    return _MODEL


def obs_scale() -> np.ndarray:
    """Fixed sensor scale: 2 x the std of each observation under random torques (seeded run)."""
    global _OBS_SCALE, _OBS_SD
    if _OBS_SCALE is None:
        m = model()
        d, rng, obs = mujoco.MjData(m), np.random.default_rng(12345), []
        for i in range(3000):
            if i % 500 == 0:
                mujoco.mj_resetData(m, d)
            d.ctrl[:] = rng.uniform(-1, 1, N_ACT)
            mujoco.mj_step(m, d, FRAME_SKIP)
            obs.append(np.concatenate([d.qpos[1:], d.qvel]))
        _OBS_SD = np.std(obs, 0)
        _OBS_SCALE = np.maximum(2 * _OBS_SD, 0.1)
    return _OBS_SCALE


def obs_sd() -> np.ndarray:
    """Fixed per-channel sd table sd_c (raw units) from the same seeded random-torque run as obs_scale
    (computed once; identical across episodes and seeds; no running normaliser)."""
    obs_scale()
    return _OBS_SD


class Body:
    def __init__(self):
        self.m = model()
        self.d = mujoco.MjData(self.m)
        self.dt = self.m.opt.timestep * FRAME_SKIP
        self.scale = obs_scale()

    def reset(self, rng: np.random.Generator):
        m, d = self.m, self.d
        mujoco.mj_resetData(m, d)
        d.qpos[:] = m.qpos0 + rng.uniform(-RESET_NOISE, RESET_NOISE, m.nq)
        d.qvel[:] = RESET_NOISE * rng.standard_normal(m.nv)
        mujoco.mj_forward(m, d)

    def sensors(self) -> np.ndarray:
        """obs / scale, the normalized observation (the net applies its sensor map)."""
        d = self.d
        return np.concatenate([d.qpos[1:], d.qvel]) / self.scale

    def step(self, u: np.ndarray) -> float:
        d = self.d
        x0 = d.qpos[0]
        d.ctrl[:] = u
        mujoco.mj_step(self.m, d, FRAME_SKIP)
        return (d.qpos[0] - x0) / self.dt - CTRL_COST * float(np.dot(u, u))
