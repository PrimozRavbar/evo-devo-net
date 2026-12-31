"""The compiled environments against gymnasium / minigrid: same start state, same actions -> same rewards, ends and views."""
import numpy as np
import pytest
from evo_devo_net.answer import envs as V


def ours(name):
    e, D, A, L, _ = V.ENVS[name]
    return e, D, A, L, np.zeros(8), np.zeros((19, 19), np.int64)


@pytest.mark.parametrize("name,gid", [("cartpole", "CartPole-v1"), ("mountaincar", "MountainCar-v0"), ("acrobot", "Acrobot-v1"), ("taxi", "Taxi-v4"), ("cliff", "CliffWalking-v1")])
def test_gym(name, gid):
    gym = pytest.importorskip("gymnasium")
    env, r = gym.make(gid).unwrapped, np.random.default_rng(0)
    e, D, A, L, s, g = ours(name)
    assert env.action_space.n == A
    for ep in range(20):
        env.reset(seed=ep)
        s[:] = 0
        if name == "taxi":
            s[1:5] = list(env.decode(env.s))
        elif name == "cliff":
            s[1] = env.s
        else:
            s[1:1 + len(env.state)] = env.state
        for _ in range(200):
            a = int(r.integers(A))
            _, rew, end, _, _ = env.step(a)
            q, stop = V.step(e, s, g, a, 10 ** 9)
            assert abs(q - rew) < 1e-9 and bool(stop) == bool(end)
            if name in ("cartpole", "mountaincar", "acrobot"):
                assert np.allclose(s[1:1 + len(env.state)], env.state, atol=1e-5)
            if end:
                break


@pytest.mark.parametrize("name,gid", [("empty8", "MiniGrid-Empty-8x8-v0"), ("fourrooms", "MiniGrid-FourRooms-v0"), ("doorkey6", "MiniGrid-DoorKey-6x6-v0")])
def test_minigrid(name, gid):
    gym = pytest.importorskip("gymnasium")
    pytest.importorskip("minigrid")
    env, r = gym.make(gid).unwrapped, np.random.default_rng(0)
    e, D, A, L, s, g = ours(name)
    assert env.max_steps == L
    code = dict(wall=1, key=2, goal=3)
    for ep in range(15):
        o, _ = env.reset(seed=ep)
        s[:] = 0
        s[1], s[2], s[3], s[5], s[6] = *env.agent_pos, env.agent_dir, env.width, env.see_through_walls
        g[:] = 1
        for x in range(env.width):
            for y in range(env.height):
                c = env.grid.get(x, y)
                g[x, y] = 0 if c is None else 4 if c.type == "door" else code[c.type]
        for _ in range(150):
            u = np.zeros(D)
            V.observe(e, s, g, u)
            w = np.zeros(D)
            for i in range(7):
                for j in range(7):
                    k, _, st = o["image"][i, j]
                    if (i, j) != (3, 6) and k in (2, 4, 5, 8):
                        w[(j * 7 + i) * 5 + {2: 0, 5: 1, 8: 2}.get(int(k), 3 if st else 4)] = 1
            u[(6 * 7 + 3) * 5:(6 * 7 + 3) * 5 + 5] = 0
            assert np.array_equal(u[:245], w[:245])
            a = int(r.integers(A))
            o, rew, end, _, _ = env.step([0, 1, 2, 3, 5][a])
            q, stop = V.step(e, s, g, a, L)
            assert abs(q - rew) < 1e-9 and bool(stop == 1) == bool(end)
            if end or stop:
                break
