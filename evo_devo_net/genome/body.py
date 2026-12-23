"""MuJoCo HalfCheetah body (same model as Gymnasium HalfCheetah-v5): 17 obs, 6 torques in [-1, 1],
frame skip 5, reward = forward velocity - 0.1 * sum(torque^2), reset noise 0.1."""
from __future__ import annotations

import copy
import os
import time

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


# Domain randomization (--dr D): per-element log-uniform factors, log-range proportional to D.
# At D = 0.3: body_mass (and body_inertia, same factor) x[0.7, 1.4], geom_friction (all 3 columns, one factor
# per geom) x[0.5, 1.5], dof_damping x[0.5, 2], actuator_gear (column 0) x[0.75, 1.25].
# General D: log factor ~ U(ln lo, ln hi) * D / 0.3.
DR_REF = 0.3
DR_RANGE = {"body_mass": (0.7, 1.4), "geom_friction": (0.5, 1.5), "dof_damping": (0.5, 2.0), "actuator_gear": (0.75, 1.25)}
DR_KEY = 7                         # rng stream [ep_seed, DR_KEY] (growth reset uses [ep_seed, 0], scoring [ep_seed, 1])
PUSH_KEY = 8                       # push schedule stream [ep_seed, PUSH_KEY]
PUSH_FRAMES = 5                    # each push lasts 5 physics frames = 1 body step (FRAME_SKIP 5)
assert PUSH_FRAMES == FRAME_SKIP
PUSH_T0 = 100                      # pushes drawn in scoring steps [PUSH_T0, T_s - 1)
PUSH_F = (40.0, 120.0)             # |Fx| ~ U, sign +-1 (N)
PUSH_TQ = (10.0, 30.0)             # |pitch torque| ~ U, sign +-1 (N m), about the y axis
# Commanded velocity (--cmd): target v* piecewise constant in segments of CMD_SEG steps, v* ~ U[CMD_LO, CMD_HI] m/s.
# Growth and scoring phases draw from separate streams [ep_seed, CMD_KEY, 0] / [ep_seed, CMD_KEY, 1] (pair-shared).
# Reward per step: CMD_BASE - |v_x - v*| - CTRL_COST * sum(u^2), v_x = (x1 - x0) / dt as in Body.step.
CMD_KEY = 9
CMD_SEG = 250
CMD_LO, CMD_HI = -1.5, 3.0
CMD_BASE = 1.5
CMD_OBS = 3.0                      # the command channel reads v* / CMD_OBS
# Crippled actuator (--cripple 1): each CRIP_SEG-step segment, one actuator j ~ U{0..5} has its gear (column 0,
# on top of the episode's dr factor) scaled by g ~ U{CRIP_G}; the others stay at the episode's gear. Growth and scoring
# phases draw from [ep_seed, CRIP_KEY, 0] / [ep_seed, CRIP_KEY, 1] (pair-shared). Never observed. Reward unchanged.
CRIP_KEY = 10
CRIP_SEG = 250
CRIP_G = (0.0, 0.3, 1.0)
CRIP_OPS = 10                      # per segment: 2 draws + 6 gear writes + 2 index ops
DR_FIELDS = ("body_mass", "body_inertia", "geom_friction", "dof_damping", "actuator_gear")


def nominal_params(m) -> dict:
    return {f: getattr(m, f).copy() for f in DR_FIELDS}


def push_schedule(ep_seed: int, K: int, T_s: int) -> dict:
    """K pushes at distinct scoring steps hashed from the episode seed (pair-shared): step -> xfrc row
    [Fx, 0, 0, 0, tau_y, 0]. Fixed magnitudes; same for every candidate on that seed."""
    if K <= 0:
        return {}
    rng = np.random.default_rng([ep_seed, PUSH_KEY])
    ts = rng.choice(np.arange(PUSH_T0, max(T_s - 1, PUSH_T0 + K)), K, replace=False)
    out = {}
    for t in sorted(ts.tolist()):
        f = rng.choice([-1.0, 1.0]) * rng.uniform(*PUSH_F)
        tq = rng.choice([-1.0, 1.0]) * rng.uniform(*PUSH_TQ)
        out[int(t)] = np.array([f, 0.0, 0.0, 0.0, tq, 0.0])
    return out


def cmd_targets(ep_seed: int, phase: int, T: int) -> np.ndarray:
    """v* for each of T steps of one phase (0 growth, 1 scoring; 1 also for a PPO episode):
    ceil(T / CMD_SEG) segments, each v* ~ U[CMD_LO, CMD_HI] from rng [ep_seed, CMD_KEY, phase]. Fixed distribution."""
    n = max(-(-T // CMD_SEG), 1)
    vs = np.random.default_rng([ep_seed, CMD_KEY, phase]).uniform(CMD_LO, CMD_HI, n)
    return np.repeat(vs, CMD_SEG)[:T]


def cripple_schedule(ep_seed: int, phase: int, T: int) -> tuple[np.ndarray, np.ndarray]:
    """(j, g) per segment of one phase (0 growth, 1 scoring; 1 also for a PPO episode): ceil(T / CRIP_SEG) segments,
    actuator j ~ U{0..N_ACT-1}, gear factor g ~ U{CRIP_G}, rng [ep_seed, CRIP_KEY, phase]. Fixed distribution."""
    n = max(-(-T // CRIP_SEG), 1)
    rng = np.random.default_rng([ep_seed, CRIP_KEY, phase])
    j = rng.integers(0, N_ACT, n)
    g = np.asarray(CRIP_G, dtype=np.float64)[rng.integers(0, len(CRIP_G), n)]
    return j, g


def cmd_reward(vx: float, vstar: float, u: np.ndarray) -> float:
    """Commanded-velocity reward (shared by the genome game and the PPO baseline)."""
    return CMD_BASE - abs(vx - vstar) - CTRL_COST * float(np.dot(u, u))


class Body:
    """Each Body owns its MjModel copies: m0 (standard, never written) and mr (randomized copy).
    The shared global model is never written."""

    def __init__(self):
        self.m0 = copy.deepcopy(model())
        self.d0 = mujoco.MjData(self.m0)
        self.mr, self.dr_ = None, None
        self.nominal = nominal_params(self.m0)
        fresh = nominal_params(mujoco.MjModel.from_xml_path(_model_path()))   # standard model straight from the XML
        for f in DR_FIELDS:
            assert np.array_equal(self.nominal[f], fresh[f]), f
        self.m, self.d = self.m0, self.d0
        self.dt = self.m.opt.timestep * FRAME_SKIP
        self.scale = obs_scale()
        self.torso = mujoco.mj_name2id(self.m0, mujoco.mjtObj.mjOBJ_BODY, "torso")
        self.sim_wall = 0.0                                                # wall time of dr/push simulator-side work

    def set_params(self, ep_seed: int, D: float, copy_: bool = False) -> int:
        """Choose the episode's body: D = 0 -> the standard model (bit-identical to nominal, asserted);
        D > 0 -> the randomized copy, factors keyed on the episode seed. Never seen by the policy or net.
        copy_ (cripple): D = 0 uses the copy mr reset to nominal, so per-segment gear writes never touch m0.
        Returns the count of parameter draws + writes (logged by the caller as rule_fl)."""
        t0 = time.time()
        if D <= 0 and copy_:
            if self.mr is None:
                self.mr = copy.deepcopy(self.m0)
                self.dr_ = mujoco.MjData(self.mr)
            for f in DR_FIELDS:
                getattr(self.mr, f)[:] = self.nominal[f]
            mujoco.mj_setConst(self.mr, self.dr_)
            self.m, self.d = self.mr, self.dr_
            self.gear_ep = self.mr.actuator_gear[:, 0].copy()
            self.sim_wall += time.time() - t0
            return self.mr.nu
        if D <= 0:
            self.m, self.d = self.m0, self.d0
            for f in DR_FIELDS:
                assert np.array_equal(getattr(self.m0, f), self.nominal[f]), f
            self.sim_wall += time.time() - t0
            return 0
        if self.mr is None:
            self.mr = copy.deepcopy(self.m0)
            self.dr_ = mujoco.MjData(self.mr)
        rng = np.random.default_rng([ep_seed, DR_KEY])
        m, nom, n = self.mr, self.nominal, 0

        def fac(name, k):
            lo, hi = DR_RANGE[name]
            return np.exp(rng.uniform(np.log(lo), np.log(hi), k) * D / DR_REF)

        g = fac("body_mass", m.nbody)
        m.body_mass[:] = nom["body_mass"] * g
        m.body_inertia[:] = nom["body_inertia"] * g[:, None]
        g = fac("geom_friction", m.ngeom)
        m.geom_friction[:] = nom["geom_friction"] * g[:, None]
        m.dof_damping[:] = nom["dof_damping"] * fac("dof_damping", m.nv)
        m.actuator_gear[:] = nom["actuator_gear"]
        m.actuator_gear[:, 0] = nom["actuator_gear"][:, 0] * fac("actuator_gear", m.nu)
        n = 3 * (m.nbody + m.ngeom + m.nv + m.nu) + 3 * m.nbody + 3 * m.ngeom   # draw, exp, write (+ inertia/friction cols)
        mujoco.mj_setConst(m, self.dr_)
        self.m, self.d = self.mr, self.dr_
        self.gear_ep = m.actuator_gear[:, 0].copy()                        # the episode's gear (cripple scales on top)
        self.sim_wall += time.time() - t0
        return n

    def set_cripple(self, j: int, g: float) -> int:
        """Segment gear: actuator j at g x the episode's gear, the others at the episode's gear (copy mr only)."""
        assert self.m is self.mr and self.mr is not self.m0
        t0 = time.time()
        gear = self.mr.actuator_gear
        gear[:, 0] = self.gear_ep
        gear[j, 0] = self.gear_ep[j] * g
        self.sim_wall += time.time() - t0
        return CRIP_OPS

    def set_push(self, f) -> None:
        """xfrc on the torso for the next step (5 frames); None zeroes it."""
        t0 = time.time()
        if f is None:
            self.d.xfrc_applied[:] = 0.0
        else:
            self.d.xfrc_applied[self.torso] = f
        self.sim_wall += time.time() - t0

    def reset(self, rng: np.random.Generator):
        m, d = self.m, self.d
        mujoco.mj_resetData(m, d)                                          # also zeroes xfrc_applied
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

    def step_cmd(self, u: np.ndarray, vstar: float) -> float:
        """Same physics step as step(); reward cmd_reward(v_x, v*, u)."""
        d = self.d
        x0 = d.qpos[0]
        d.ctrl[:] = u
        mujoco.mj_step(self.m, d, FRAME_SKIP)
        return cmd_reward((d.qpos[0] - x0) / self.dt, vstar, u)
