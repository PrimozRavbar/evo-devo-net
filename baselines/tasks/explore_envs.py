"""Standard exploration benchmarks (CONTROL gap check only; not wired into the game).
Batched wrappers, B envs stepped in a Python loop, auto-reset, uniform interface:
  env = make(name, B, seed); o = env.reset() -> (B, d) float32
  o, r, done = env.step(a)   (a: (B,) int for discrete, (B, k) float for continuous)
  env.obs_dim, env.n_act (discrete) or env.act_dim (continuous), env.discrete
Tasks:
  waterworld: PettingZoo SISL waterworld_v4, 1 pursuer, n_coop 1 (food/poison range sensors, 242 obs,
    2-d continuous thrust, 500 cycles, default rewards: food +10, poison -1, thrust penalty -0.5|a|).
    pettingzoo 1.24.3 (removed from >= 1.26) + pymunk 6; numpy-2 scalar fix patched in below.
  fourrooms / doorkey8 / memory13: MiniGrid-FourRooms-v0, DoorKey-8x8-v0, MemoryS13Random-v0; partial
    7x7 egocentric view, one-hot encoded (object 11 + colour 6 + state 3 per cell = 980) + direction
    one-hot 4 = 984 obs; 7 discrete actions; default reward 1 - 0.9 t/max_steps on success.
  crafter: pip crafter (Hafner 2021), 64x64x3 pixels 2x2 average-pooled to 32x32x3 /255 = 3072 obs,
    17 actions, default reward, length 10000. Score = exp(mean_i ln(1 + 100 s_i)) - 1 over the 22
    achievement success rates s_i (fraction of episodes that unlock it), as in the paper.
"""
from __future__ import annotations

import numpy as np

MG = {"fourrooms": "MiniGrid-FourRooms-v0", "doorkey8": "MiniGrid-DoorKey-8x8-v0",
      "memory13": "MiniGrid-MemoryS13Random-v0"}


def _patch_waterworld():
    from pettingzoo.sisl.waterworld import waterworld_base as Bm
    from pettingzoo.sisl.waterworld import waterworld_models as M
    if getattr(M, "_np2_patched", False):
        return

    def sc(v):
        return float(np.ravel(v)[0])

    def wrap(cls):
        class C(cls):
            def __init__(self, x, y, vx, vy, *a, **k):
                super().__init__(sc(x), sc(y), sc(vx), sc(vy), *a, **k)
        return C
    Bm.Evaders = wrap(M.Evaders)
    Bm.Poisons = wrap(M.Poisons)
    orig = M.MovingObject.reset_velocity
    M.MovingObject.reset_velocity = lambda s, vx, vy: orig(s, sc(vx), sc(vy))
    M._np2_patched = True


class WaterWorldB:
    discrete = False
    act_dim = 2
    obs_dim = 242

    def __init__(self, B, seed):
        _patch_waterworld()
        from pettingzoo.sisl import waterworld_v4
        self.B = B
        self.envs = [waterworld_v4.parallel_env(n_pursuers=1, n_coop=1) for _ in range(B)]
        self.seed = seed

    def reset(self):
        return np.stack([e.reset(seed=self.seed * 1000 + i)[0]["pursuer_0"] for i, e in enumerate(self.envs)]).astype(np.float32)

    def step(self, a):
        a = np.clip(np.asarray(a, np.float32), -1, 1)
        O, R, D = [], np.zeros(self.B), np.zeros(self.B, bool)
        for i, e in enumerate(self.envs):
            o, r, te, tr, _ = e.step({"pursuer_0": a[i]})
            R[i] = r["pursuer_0"]
            if te["pursuer_0"] or tr["pursuer_0"]:
                D[i] = True
                o, _ = e.reset()
            O.append(o["pursuer_0"])
        return np.stack(O).astype(np.float32), R, D


def _enc(o):
    img = o["image"]
    x = np.zeros((7, 7, 20), np.float32)
    ii, jj = np.indices((7, 7))
    x[ii, jj, img[..., 0]] = 1
    x[ii, jj, 11 + img[..., 1]] = 1
    x[ii, jj, 17 + np.minimum(img[..., 2], 2)] = 1
    d = np.zeros(4, np.float32)
    d[o["direction"]] = 1
    return np.concatenate([x.ravel(), d])


class MiniGridB:
    discrete = True
    n_act = 7
    obs_dim = 984

    def __init__(self, name, B, seed):
        import gymnasium as gym
        import minigrid  # noqa: F401
        self.B = B
        self.envs = [gym.make(MG[name]) for _ in range(B)]
        self.seed = seed

    def reset(self):
        return np.stack([_enc(e.reset(seed=self.seed * 1000 + i)[0]) for i, e in enumerate(self.envs)])

    def step(self, a):
        O, R, D = [], np.zeros(self.B), np.zeros(self.B, bool)
        for i, e in enumerate(self.envs):
            o, r, te, tr, _ = e.step(int(a[i]))
            R[i] = r
            if te or tr:
                D[i] = True
                o, _ = e.reset()
            O.append(_enc(o))
        return np.stack(O), R, D


class CrafterB:
    discrete = True
    n_act = 17
    obs_dim = 3072

    def __init__(self, B, seed):
        import crafter
        self.B = B
        self.envs = [crafter.Env(seed=seed * 1000 + i) for i in range(B)]
        self.ach = []  # per finished episode: dict achievement -> unlocked (bool)

    @staticmethod
    def _enc(o):
        return (o.reshape(32, 2, 32, 2, 3).mean((1, 3)) / 255.0).astype(np.float32).ravel()

    def reset(self):
        return np.stack([self._enc(e.reset()) for e in self.envs])

    def step(self, a):
        O, R, D = [], np.zeros(self.B), np.zeros(self.B, bool)
        for i, e in enumerate(self.envs):
            o, r, d, info = e.step(int(a[i]))
            R[i] = r
            if d:
                D[i] = True
                self.ach.append({k: v > 0 for k, v in info["achievements"].items()})
                o = e.reset()
            O.append(self._enc(o))
        return np.stack(O), R, D


def crafter_score(ach):
    if not ach:
        return float("nan"), {}
    keys = sorted(ach[0])
    rates = {k: float(np.mean([a[k] for a in ach])) for k in keys}
    return float(np.exp(np.mean([np.log(1 + 100 * rates[k]) for k in keys])) - 1), rates


def make(name, B, seed):
    if name == "crafter":
        return CrafterB(B, seed)
    return WaterWorldB(B, seed) if name == "waterworld" else MiniGridB(name, B, seed)
