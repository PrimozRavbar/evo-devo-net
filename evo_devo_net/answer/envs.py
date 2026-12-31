"""Moving-agent tasks, compiled so that a life of thousands of steps takes a second. Rules as in the public versions (gymnasium FrozenLake-v1, CliffWalking-v1, Taxi-v4,
CartPole-v1, MountainCar-v0, Acrobot-v1; MiniGrid Empty-8x8, FourRooms, DoorKey-6x6; T-maze of Bakker 2002; DarkRoom; grid foraging). Rewards are divided by a fixed number per
task (SCALE) so that they lie about in [-1, 1]. tests/test_envs.py compares them with gymnasium / minigrid where installed."""
import numpy as np
from numba import njit

#        name: (id, channels, actions, longest episode, reward divisor)
ENVS = dict(lake=(0, 16, 4, 100, 1.0), cliff=(1, 48, 4, 200, 100.0), taxi=(2, 34, 6, 200, 20.0), cartpole=(3, 4, 2, 500, 20.0), mountaincar=(4, 2, 3, 200, 100.0),
            acrobot=(5, 6, 3, 500, 100.0), empty8=(6, 246, 3, 256, 1.0), fourrooms=(7, 246, 3, 100, 1.0), doorkey6=(8, 246, 5, 360, 1.0), tmaze=(9, 4, 4, 40, 4.0),
            darkroom=(10, 81, 5, 50, 1.0), forage=(11, 50, 4, 200, 1.0),
            catch=(12, 50, 3, 10, 1.0), deepsea=(13, 64, 2, 8, 1.0), bandit=(14, 6, 4, 50, 10.0), repeat=(15, 4, 4, 30, 10.0))     # bsuite Catch and DeepSea, arms with hidden odds, POPGym RepeatPrevious
WORST = dict(lake=0.0, cliff=-20000.0, taxi=-2000.0, cartpole=0.0, mountaincar=-200.0, acrobot=-500.0, empty8=0.0, fourrooms=0.0, doorkey6=0.0, tmaze=-4.0, darkroom=0.0, forage=-200.0, catch=-1.0, deepsea=-0.08, bandit=0.0, repeat=-28.0)
LAKE = np.array([0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 1, 0, 0, 2])                                # 1 hole, 2 goal
TAXI = np.array([[0, 0], [0, 4], [4, 0], [4, 3]])
DX, DY = np.array([1, 0, -1, 0]), np.array([0, 1, 0, -1])                                       # minigrid directions: right, down, left, up
WALL, KEY, GOAL, LOCKED, CLOSED, OPEN = 1, 2, 3, 4, 5, 6


@njit(cache=True)
def _angle(x):
    return (x + np.pi) % (2 * np.pi) - np.pi


@njit(cache=True)
def _acro(y, tq):
    t1, t2, d1_, d2_ = y
    d1 = 0.25 + (1 + 0.25 + np.cos(t2)) + 2.0
    d2 = 0.25 + 0.5 * np.cos(t2) + 1.0
    p2 = 0.5 * 9.8 * np.cos(t1 + t2 - np.pi / 2)
    p1 = -0.5 * d2_ ** 2 * np.sin(t2) - d2_ * d1_ * np.sin(t2) + 1.5 * 9.8 * np.cos(t1 - np.pi / 2) + p2
    a2 = (tq + d2 / d1 * p1 - 0.5 * d1_ ** 2 * np.sin(t2) - p2) / (0.25 + 1.0 - d2 ** 2 / d1)
    return np.array([d1_, d2_, -(d2 * a2 + p1) / d1, a2])


@njit(cache=True)
def reset(e, s, g, life):
    """s: numbers of the episode (s[0] = steps so far), g: 19 x 19 grid. life: fixed numbers of this life (hidden goal of darkroom)."""
    s[:] = 0
    r = np.random.random
    if e == 1:
        s[1] = 36
    elif e == 2:
        s[1], s[2] = np.random.randint(5), np.random.randint(5)
        s[3], s[4] = np.random.randint(4), np.random.randint(4)
        while s[4] == s[3]:
            s[4] = np.random.randint(4)
    elif e == 3:
        for i in range(1, 5):
            s[i] = r() * 0.1 - 0.05
    elif e == 4:
        s[1] = -0.6 + 0.2 * r()
    elif e == 5:
        for i in range(1, 5):
            s[i] = r() * 0.2 - 0.1
    elif e in (6, 7, 8):                                      # s: 1 x, 2 y, 3 direction, 4 carrying the key
        n = 8 if e == 6 else 19 if e == 7 else 6
        s[5] = n
        g[:] = WALL
        g[1:n - 1, 1:n - 1] = 0
        if e == 6:
            s[1], s[2], s[3], s[6] = 1, 1, 0, 1
            g[n - 2, n - 2] = GOAL
        elif e == 7:
            g[9, :], g[:, 9] = WALL, WALL
            g[9, np.random.randint(1, 9)] = 0; g[9, np.random.randint(10, 18)] = 0     # noqa: E702
            g[np.random.randint(1, 9), 9] = 0; g[np.random.randint(10, 18), 9] = 0     # noqa: E702
            for q in range(2):
                while True:
                    x, y = np.random.randint(1, 18), np.random.randint(1, 18)
                    if g[x, y] == 0 and not (q == 1 and x == s[1] and y == s[2]):
                        break
                if q == 0:
                    s[1], s[2], s[3] = x, y, np.random.randint(4)
                else:
                    g[x, y] = GOAL
        else:
            g[n - 2, n - 2] = GOAL
            w = np.random.randint(2, n - 2)
            g[w, :] = WALL
            s[1], s[2], s[3] = np.random.randint(1, w), np.random.randint(1, n - 1), np.random.randint(4)
            g[w, np.random.randint(1, n - 2)] = LOCKED
            while True:
                x, y = np.random.randint(1, w), np.random.randint(1, n - 1)
                if not (x == s[1] and y == s[2]):
                    break
            g[x, y] = KEY
    elif e == 9:
        s[1], s[2] = 0, np.random.randint(2)
    elif e == 10:
        s[1], s[2] = np.random.randint(9), np.random.randint(9)
        s[3], s[4] = int(life[0] * 9), int(life[1] * 9)
    elif e == 12:                                            # 10 rows x 5 columns: the ball falls, the paddle moves along the lowest row
        s[1], s[2], s[3] = 0, np.random.randint(5), 2
    elif e == 14:                                            # 4 arms, each pays with its own chance, new every episode
        for i in range(1, 5):
            s[i] = np.random.random()
        s[5], s[6] = -1, 0
    elif e == 15:                                            # one of 4 symbols each step; right: the symbol shown 2 steps ago
        s[1], s[2], s[3] = np.random.randint(4), -1, -1
    elif e == 11:                                            # 15 x 15 torus, 20 food (2), 20 poison (3), 5 x 5 view
        g[:] = 0
        s[1], s[2] = 7, 7
        for q in range(40):
            while True:
                x, y = np.random.randint(15), np.random.randint(15)
                if g[x, y] == 0 and (x != 7 or y != 7):
                    break
            g[x, y] = 2 if q < 20 else 3


@njit(cache=True)
def _view(s, g, u):
    """MiniGrid's 7 x 7 egocentric view (agent at the bottom middle, no sight through walls and closed doors), 5 channels per cell: wall, key, goal, shut door, open door; + key carried."""
    d, n = int(s[3]), int(s[5])
    k = np.ones((7, 7), np.int64)
    for i in range(7):                                       # i: to the right of the agent (-3..3), j: 0 far .. 6 at the agent
        for j in range(7):
            f, rr = 6 - j, i - 3
            x = int(s[1]) + DX[d] * f - DY[d] * rr
            y = int(s[2]) + DY[d] * f + DX[d] * rr
            k[i, j] = g[x, y] if 0 <= x < n and 0 <= y < n else WALL
    m = np.zeros((7, 7), np.bool_)
    m[:] = s[6] > 0                                          # Empty: sight through walls, as in MiniGrid
    m[3, 6] = True
    for j in range(6, -1, -1):
        for i in range(6):
            if m[i, j] and k[i, j] not in (WALL, LOCKED, CLOSED):
                m[i + 1, j] = True
                if j > 0:
                    m[i + 1, j - 1] = True
                    m[i, j - 1] = True
        for i in range(6, 0, -1):
            if m[i, j] and k[i, j] not in (WALL, LOCKED, CLOSED):
                m[i - 1, j] = True
                if j > 0:
                    m[i - 1, j - 1] = True
                    m[i, j - 1] = True
    for i in range(7):
        for j in range(7):
            if m[i, j] and k[i, j]:
                c = 3 if k[i, j] in (LOCKED, CLOSED) else 4 if k[i, j] == OPEN else k[i, j] - 1
                u[(j * 7 + i) * 5 + c] = 1
    u[245] = s[4]


@njit(cache=True)
def observe(e, s, g, u):
    u[:] = 0
    if e in (0, 1):
        u[int(s[1])] = 1
    elif e == 2:
        u[int(s[1] * 5 + s[2])] = 1; u[25 + int(s[3])] = 1; u[30 + int(s[4])] = 1               # noqa: E702
    elif e == 3:
        u[0], u[1], u[2], u[3] = s[1] / 1.2, s[2], s[3] * 10, s[4]
    elif e == 4:
        u[0], u[1] = (s[1] + 0.3) * 2, s[2] * 30
    elif e == 5:
        u[0], u[1], u[2], u[3], u[4], u[5] = np.cos(s[1]), np.sin(s[1]), np.cos(s[2]), np.sin(s[2]), s[3] / 3, s[4] / 5
    elif e in (6, 7, 8):
        _view(s, g, u)
    elif e == 9:                                             # cue only in the first cell; corridor; junction
        if s[1] == 0:
            u[int(s[2])] = 1
        elif s[1] == 8:
            u[3] = 1
        else:
            u[2] = 1
    elif e == 10:
        u[int(s[1] * 9 + s[2])] = 1
    elif e == 12:
        u[int(s[1] * 5 + s[2])] = 1; u[int(45 + s[3])] = 1                                       # noqa: E702
    elif e == 13:
        u[int(s[1] * 8 + s[2])] = 1
    elif e == 14:
        if s[5] >= 0:
            u[int(s[5])] = 1
        u[4], u[5] = s[6], 1.0
    elif e == 15:
        u[int(s[1])] = 1
    elif e == 11:
        for i in range(5):
            for j in range(5):
                v = g[(int(s[1]) + i - 2) % 15, (int(s[2]) + j - 2) % 15]
                if v:
                    u[(i * 5 + j) * 2 + v - 2] = 1


@njit(cache=True)
def step(e, s, g, a, limit):
    """-> reward (undivided), 0 goes on / 1 ended / 2 out of time."""
    s[0] += 1
    rew, end = 0.0, 0
    if e == 0:                                               # actions left, down, right, up; slips to either side with 1/3 each
        a = (a + np.random.randint(3) - 1) % 4
        x, y = int(s[1]) % 4, int(s[1]) // 4
        x, y = (max(x - 1, 0), y) if a == 0 else (x, min(y + 1, 3)) if a == 1 else (min(x + 1, 3), y) if a == 2 else (x, max(y - 1, 0))
        s[1] = y * 4 + x
        if LAKE[y * 4 + x]:
            rew, end = (1.0 if LAKE[y * 4 + x] == 2 else 0.0), 1
    elif e == 1:                                             # up, right, down, left
        x, y = int(s[1]) % 12, int(s[1]) // 12
        x, y = (x, max(y - 1, 0)) if a == 0 else (min(x + 1, 11), y) if a == 1 else (x, min(y + 1, 3)) if a == 2 else (max(x - 1, 0), y)
        rew = -1.0
        if y == 3 and 0 < x < 11:
            rew, x = -100.0, 0
        s[1] = y * 12 + x
        end = int(s[1] == 47)
    elif e == 2:                                             # south, north, east, west, pick up, drop
        r, c, p, d = int(s[1]), int(s[2]), int(s[3]), int(s[4])
        rew = -1.0
        if a == 0:
            r = min(r + 1, 4)
        elif a == 1:
            r = max(r - 1, 0)
        elif a == 2 and c < 4 and not ((r < 2 and c == 1) or (r > 2 and c in (0, 2))):
            c += 1
        elif a == 3 and c > 0 and not ((r < 2 and c == 2) or (r > 2 and c in (1, 3))):
            c -= 1
        elif a == 4:
            if p < 4 and TAXI[p, 0] == r and TAXI[p, 1] == c:
                p = 4
            else:
                rew = -10.0
        elif a == 5:
            q = -1
            for i in range(4):
                if TAXI[i, 0] == r and TAXI[i, 1] == c:
                    q = i
            if p == 4 and q == d:
                rew, end, p = 20.0, 1, d
            elif p == 4 and q >= 0:
                p = q
            else:
                rew = -10.0
        s[1], s[2], s[3] = r, c, p
    elif e == 3:
        f = 10.0 if a == 1 else -10.0
        x, v, t, w = s[1], s[2], s[3], s[4]
        q = (f + 0.05 * w * w * np.sin(t)) / 1.1
        ta = (9.8 * np.sin(t) - np.cos(t) * q) / (0.5 * (4 / 3 - 0.1 * np.cos(t) ** 2 / 1.1))
        xa = q - 0.05 * ta * np.cos(t) / 1.1
        s[1], s[2], s[3], s[4] = x + 0.02 * v, v + 0.02 * xa, t + 0.02 * w, w + 0.02 * ta
        rew, end = 1.0, int(abs(s[1]) > 2.4 or abs(s[3]) > 12 * 2 * np.pi / 360)
    elif e == 4:
        v = min(max(s[2] + (a - 1) * 0.001 - 0.0025 * np.cos(3 * s[1]), -0.07), 0.07)
        x = min(max(s[1] + v, -1.2), 0.6)
        if x == -1.2 and v < 0:
            v = 0.0
        s[1], s[2] = x, v
        rew, end = -1.0, int(x >= 0.5)
    elif e == 5:
        y, h, tq = np.array([s[1], s[2], s[3], s[4]]), 0.2, a - 1.0
        k1 = _acro(y, tq); k2 = _acro(y + h / 2 * k1, tq); k3 = _acro(y + h / 2 * k2, tq); k4 = _acro(y + h * k3, tq)     # noqa: E702
        y = y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        s[1], s[2] = _angle(y[0]), _angle(y[1])
        s[3], s[4] = min(max(y[2], -4 * np.pi), 4 * np.pi), min(max(y[3], -9 * np.pi), 9 * np.pi)
        end = int(-np.cos(s[1]) - np.cos(s[2] + s[1]) > 1.0)
        rew = -1.0 + end
    elif e in (6, 7, 8):                                     # left, right, forward, pick up, open (toggle)
        d = int(s[3])
        x, y = int(s[1]) + DX[d], int(s[2]) + DY[d]
        if a == 0:
            s[3] = (d - 1) % 4
        elif a == 1:
            s[3] = (d + 1) % 4
        elif a == 2:
            if g[x, y] in (0, GOAL, OPEN):
                s[1], s[2] = x, y
            if g[x, y] == GOAL:
                rew, end = 1 - 0.9 * s[0] / limit, 1
        elif a == 3:
            if g[x, y] == KEY and s[4] == 0:
                s[4], g[x, y] = 1, 0
        else:
            if g[x, y] == LOCKED and s[4] == 1 or g[x, y] == CLOSED:
                g[x, y] = OPEN
            elif g[x, y] == OPEN:
                g[x, y] = CLOSED
    elif e == 9:                                             # east, west, north, south; the right turn at the junction pays 4, everything that does not move costs 0.1
        if s[1] == 8 and a >= 2:
            rew, end = 4.0 if a - 2 == s[2] else -0.1, 1
        elif a == 0 and s[1] < 8:
            s[1] += 1
        elif a == 1 and s[1] > 0:
            s[1] -= 1
        else:
            rew = -0.1
    elif e == 10:                                            # stay, 4 moves; pays 1 for every step on the hidden goal
        x, y = int(s[1]), int(s[2])
        s[1], s[2] = min(max(x + (a == 1) - (a == 2), 0), 8), min(max(y + (a == 3) - (a == 4), 0), 8)
        rew = 1.0 if s[1] == s[3] and s[2] == s[4] else 0.0
    elif e == 12:
        s[1], s[3] = s[1] + 1, min(max(s[3] + a - 1, 0), 4)
        if s[1] == 9:
            rew, end = 1.0 if s[2] == s[3] else -1.0, 1
    elif e == 13:                                            # only going right in every one of the 8 rows pays 1; each step right costs 0.01 / 8
        s[2] = min(s[2] + 1, 7) if a == 1 else max(s[2] - 1, 0)
        s[4] += a
        rew = -0.00125 * a
        s[1] += 1
        if s[1] == 8:
            rew, end, s[1] = rew + (1.0 if s[4] == 8 else 0.0), 1, 7
    elif e == 14:
        s[5], s[6] = a, 1.0 if np.random.random() < s[1 + a] else 0.0
        rew = s[6]
    elif e == 15:
        if s[3] >= 0:
            rew = 1.0 if a == s[3] else -1.0
        s[3], s[2], s[1] = s[2], s[1], np.random.randint(4)
    elif e == 11:
        x, y = (int(s[1]) + (a == 0) - (a == 1)) % 15, (int(s[2]) + (a == 2) - (a == 3)) % 15
        s[1], s[2] = x, y
        if g[x, y]:
            v = g[x, y]
            rew = 1.0 if v == 2 else -1.0
            g[x, y] = 0
            while True:
                i, j = np.random.randint(15), np.random.randint(15)
                if g[i, j] == 0 and (i != x or j != y):
                    g[i, j] = v
                    break
    if not end and s[0] >= limit:
        end = 2
    return rew, end


@njit(cache=True)
def random_return(e, D, A, limit, steps, seed):
    """Mean undivided return per episode of random actions."""
    np.random.seed(seed)
    s, g, life = np.zeros(8), np.zeros((19, 19), np.int64), np.random.random(4)
    reset(e, s, g, life)
    tot, n = 0.0, 0
    for _ in range(steps):
        r, end = step(e, s, g, np.random.randint(A), limit)
        tot += r
        if end:
            n += 1
            reset(e, s, g, life)
    return tot / max(n, 1), n


@njit(cache=True)
def life_numbers(seed):
    """The fixed numbers of a life as game.live draws them from its seed."""
    np.random.seed(seed)
    return np.random.random(4)


@njit(cache=True)
def start_all(e, S, G, U, life, seed):
    np.random.seed(seed)
    for k in range(len(S)):
        reset(e, S[k], G[k], life)
        observe(e, S[k], G[k], U[k])


@njit(cache=True)
def step_all(e, S, G, U, act, limit, life, rew, end):
    """One step of every environment; those that end start anew."""
    for k in range(len(S)):
        rew[k], end[k] = step(e, S[k], G[k], act[k], limit)
        if end[k]:
            reset(e, S[k], G[k], life)
        observe(e, S[k], G[k], U[k])
