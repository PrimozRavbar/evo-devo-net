"""Forward / backward locomotion as closed-loop tasks (registered in tasks2/closedloop.py). MuJoCo bodies of gymnasium 1.4.
Input: the body's sensors clipped to +/-5, plus ONE last channel = the wanted direction, +1 or -1. Action = the motor HNs' mean states
clipped to [-1, 1] x the actuator range (no trained head). Reward per step = x speed x direction: no alive bonus, no control cost.
Episodes come in pairs with the same start state, one forward and one backward (which comes first is drawn per pair, so the order
says nothing): a net that stands still or cannot see its input moves the same way in both, and the pair sums to exactly 0. The same
sequence is played in development, so dopamine depends on whether the body moves in the wanted direction. Episode length =
--loco-len; Walker, Hopper and Ant episodes also end when the body falls.
  cheetah_fb          HalfCheetah, 17 sensors
  cheetah_fb_pos      HalfCheetah, the 8 positions only (speeds must be inferred over time)
  cheetah_fb_body     cheetah_fb with total mass and leg length redrawn per ES evaluation seed: x 0.75 .. 1.25 each
  walker_fb           Walker2d
Held out, never in an ES score: cheetah_fb_newbody (mass and leg length x 0.5 .. 0.7 or 1.3 .. 1.5), ant_fb, hopper_fb."""
import os
import tempfile
import xml.etree.ElementTree as ET

import numpy as np

CLIP = 5.0
_ALIVE = dict(healthy_reward=0.0)
BODIES = {                                                 # task -> (gymnasium env, sensors used, actuators, extra env arguments)
    "cheetah_fb": ("HalfCheetah-v5", 17, 6, {}),
    "cheetah_fb_pos": ("HalfCheetah-v5", 8, 6, {}),
    "cheetah_fb_body": ("HalfCheetah-v5", 17, 6, {}),
    "walker_fb": ("Walker2d-v5", 17, 6, _ALIVE),
    "cheetah_fb_newbody": ("HalfCheetah-v5", 17, 6, {}),
    "ant_fb": ("Ant-v5", 27, 8, dict(include_cfrc_ext_in_observation=False, **_ALIVE)),
    "hopper_fb": ("Hopper-v5", 11, 3, _ALIVE),
}
HELD_OUT = ("cheetah_fb_newbody", "ant_fb", "hopper_fb")
RANGES = {"cheetah_fb_body": ((0.75, 1.25),), "cheetah_fb_newbody": ((0.5, 0.7), (1.3, 1.5))}
TASKS = {t: dict(din=n + 1, n_out=u, discrete=False) for t, (_, n, u, _) in BODIES.items()}
LEGS = ("bthigh", "bshin", "bfoot", "fthigh", "fshin", "ffoot")
BODY_STREAM, DIR_STREAM = 83_000_009, 83_000_023


def _quiet():
    """MuJoCo prints a deprecation note for the cheetah's own settotalmass attribute at every build; every other warning stays."""
    import mujoco
    mujoco.set_mju_user_warning(lambda m: None if "settotalmass" in str(m) else print("MuJoCo warning:", m, flush=True))


def draw_body(task, seed):
    """(mass factor, leg length factor) for this evaluation; None: the standard body."""
    if task not in RANGES:
        return None
    rng = np.random.default_rng([BODY_STREAM, int(seed) & ((1 << 62) - 1)])
    return tuple(float(rng.uniform(*RANGES[task][rng.integers(len(RANGES[task]))])) for _ in range(2))


def _lowest(m):
    """Lowest point of the capsules at the start pose."""
    import mujoco
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    g = [i for i in range(m.ngeom) if m.geom_type[i] == mujoco.mjtGeom.mjGEOM_CAPSULE]
    return min(d.geom_xpos[i, 2] - abs(d.geom_xmat[i, 8]) * m.geom_size[i, 1] - m.geom_size[i, 0] for i in g)


def cheetah_xml(mass, leg):
    """half_cheetah.xml with total mass x mass and every leg segment x leg; the torso starts at the height that leaves the feet where
    the standard body has them."""
    import gymnasium
    import mujoco
    path = os.path.join(os.path.dirname(gymnasium.__file__), "envs", "mujoco", "assets", "half_cheetah.xml")
    low0 = _lowest(mujoco.MjModel.from_xml_path(path))
    root = ET.parse(path).getroot()
    c = root.find("compiler")
    c.set("settotalmass", repr(float(c.get("settotalmass")) * mass))

    def scale(e, key, f, only=None):
        v = [float(x) for x in e.get(key).split()]
        e.set(key, " ".join(repr(x * f if only is None or i == only else x) for i, x in enumerate(v)))
    for b in root.iter("body"):
        if b.get("name") in LEGS:
            if not b.get("name").endswith("thigh"):         # hips stay where they are on the torso
                scale(b, "pos", leg)
            scale(b.find("geom"), "pos", leg)
            scale(b.find("geom"), "size", leg, only=1)
    torso = next(b for b in root.iter("body") if b.get("name") == "torso")
    x, y, z = map(float, torso.get("pos").split())
    torso.set("pos", f"{x!r} {y!r} {float(z + low0 - _lowest(mujoco.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))))!r}")
    return ET.tostring(root, encoding="unicode")


FAST = True                                                # tests switch it off to compare


class LocoEnv:
    """FAST: HalfCheetah and Walker2d are stepped on the MuJoCo model directly, without gymnasium's wrappers, reward terms and force
    outputs, which are not used here: exactly the same states, rewards and episode ends."""
    def __init__(self, task, seed, body=None, ep_len=300):
        import gymnasium as gym
        from mujoco import mj_step
        self.mj_step = mj_step
        _quiet()
        name, self.n, self.nu, kw = BODIES[task]
        assert (body is not None) == (task in RANGES), f"{task}: body values {'missing' if body is None else 'not allowed'}"
        kw, f = dict(kw), None
        if body is not None:
            f = tempfile.NamedTemporaryFile("w", suffix=".xml", delete=False)
            f.write(cheetah_xml(*body))
            f.close()
            kw["xml_file"] = f.name
        self.env = gym.make(name, max_episode_steps=ep_len, disable_env_checker=True, **kw)
        if f is not None:
            os.unlink(f.name)
        self.hi = self.env.action_space.high
        self.seed, self.k, self.dir = int(seed), 0, 1.0
        u = self.env.unwrapped
        self.fast, self.falls = FAST and name in ("HalfCheetah-v5", "Walker2d-v5"), name == "Walker2d-v5"
        self.m, self.d, self.skip, self.dt, self.ep_len, self.i = u.model, u.data, u.frame_skip, u.dt, ep_len, 0
        self.nq = self.m.nq - 1

    def _obs(self, o):
        return np.append(np.clip(np.asarray(o[:self.n], np.float64), -CLIP, CLIP), self.dir)

    def reset(self):
        pair, second = divmod(self.k, 2)
        first = 1.0 if np.random.default_rng([DIR_STREAM, self.seed & ((1 << 62) - 1), pair]).random() < 0.5 else -1.0
        self.dir = -first if second else first
        self.k += 1
        self.i = 0
        return self._obs(self.env.reset(seed=self.seed * 1000 + pair)[0])

    def _fast(self, y):
        d = self.d
        x0 = d.qpos[0]
        d.ctrl[:] = np.minimum(np.maximum(np.asarray(y, np.float64), -1), 1) * self.hi
        self.mj_step(self.m, d, nstep=self.skip)
        q = d.qpos
        v = (q[0] - x0) / self.dt
        o = np.empty(self.n + 1)
        o[:self.nq] = q[1:]
        if self.n > self.nq:
            o[self.nq:-1] = d.qvel
        np.minimum(np.maximum(o, -CLIP, out=o), CLIP, out=o)
        o[-1] = self.dir
        self.i += 1
        fell = self.falls and not self.env.unwrapped.is_healthy
        return o, float(v) * self.dir, bool(fell or self.i >= self.ep_len)

    def step(self, y):
        if self.fast:
            return self._fast(y)
        o, _, te, tr, info = self.env.step(np.clip(np.asarray(y, np.float64), -1, 1) * self.hi)
        return self._obs(o), float(info["x_velocity"]) * self.dir, bool(te or tr)
