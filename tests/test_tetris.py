import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from baselines.tasks.tetris import (HARD, LEFT, LINE_REWARD, NOOP, RIGHT, ROT, SHAPES, Environment,  # noqa: E402
                                    Greedy, make_env)


def play(env, acts):
    out = []
    for a in acts:
        out.append(env.act(a))
        out[-1] = (out[-1][0], out[-1][1], env.state().copy())
        if out[-1][1]:
            break
    return out


def test_determinism_by_seed():
    acts = np.random.default_rng(3).integers(6, size=800)
    runs = []
    for _ in range(2):
        e = make_env("tetris", 0.1)
        e.seed(7)
        e.reset()
        runs.append(play(e, acts))
    assert len(runs[0]) == len(runs[1])
    for a, b in zip(*runs):
        assert a[0] == b[0] and a[1] == b[1] and np.array_equal(a[2], b[2])
    e1, e2 = Environment(), Environment()
    e1.reset_episode(1)
    e2.reset_episode(2)
    assert not np.array_equal(e1.seq[:70], e2.seq[:70])


def test_seven_bag():
    e = Environment()
    e.reset_episode(5)
    for b in range(100):
        assert sorted(e.seq[7 * b:7 * b + 7].tolist()) == list(range(7))


def test_line_clears_and_bonus():
    for n in (1, 2, 3, 4):
        e = Environment()
        e.reset_episode(0)
        e.board[:] = 0
        e.board[20 - n:, :] = 1
        e.board[20 - n:, 0] = 0                                            # hole column 0, n rows deep
        e.board[19 - n, 5] = 1                                             # marker above the cleared rows
        e.st[:4] = (0, 1, 0, -2)                                           # vertical I in column 0
        r, d = e.act(HARD)
        assert r == LINE_REWARD[n], (n, r)
        assert not d
        assert e.board[19, 5] == 1 and e.board.sum() == 1 + 4 - n        # marker shifted down n rows


def test_topout():
    e = Environment()
    e.reset_episode(0)
    e.board[1:, :] = 1
    e.board[1:, 9] = 0                                                     # no full rows
    e.board[0, :] = 0
    r, d = e.act(HARD)                                                     # locks at top; next spawn overlaps
    assert d and r == 0.0
    e2 = Environment()
    e2.reset_episode(0)
    n = 0
    while True:
        _, d = e2.act(HARD)
        n += 1
        if d:
            break
    assert 5 <= n <= 60                                                    # dumping pieces in the middle tops out


def test_rotation_at_walls():
    e = Environment()
    e.reset_episode(0)
    e.st[:4] = (0, 1, 5, -2)                                               # vertical I in column 0 (left wall)
    e.act(ROT)                                                             # horizontal needs a kick right
    cells = e.piece_cells()
    assert cells[:, 1].min() >= 0 and len(set(cells[:, 0])) == 1
    e.st[:4] = (0, 1, 5, 7)                                                # vertical I in column 9 (right wall)
    e.act(ROT)
    cells = e.piece_cells()
    assert cells[:, 1].max() <= 9 and len(set(cells[:, 0])) == 1
    e.st[:4] = (2, 0, 5, 3)                                                # T: slide to wall then rotate 4x
    for _ in range(6):
        e.act(LEFT)
    for _ in range(4):
        e.act(ROT)
        c = e.piece_cells()
        assert c[:, 1].min() >= 0 and c[:, 1].max() <= 9
    for _ in range(8):
        e.act(RIGHT)
    for _ in range(4):
        e.act(ROT)
        c = e.piece_cells()
        assert c[:, 1].min() >= 0 and c[:, 1].max() <= 9


def test_rotation_blocked():
    e = Environment()
    e.reset_episode(0)
    e.board[8:, :] = 1
    e.board[8:, 4] = 0                                                     # 1-wide well, column 4
    e.st[:4] = (0, 1, 10, 2)                                               # vertical I deep in the well
    e.act(ROT)
    assert e.st[1] == 1 and e.st[3] == 2                                   # every kick collides: no rotation
    e.act(NOOP)
    assert e.st[1] == 1


def test_obs_layout():
    e = Environment()
    e.reset_episode(0)
    s = e.state()
    assert s.shape == e.state_shape() == (21, 10, 2)
    assert s[:20, :, 1].sum() == 4 and s[20, :, 0].sum() == 1 and s[20, e.next_piece, 0]
    assert s[20, 7:, 0].sum() == 0 and s[20, :, 1].sum() == 0
    assert e.obs_flat().shape == (407,)
    assert SHAPES.shape == (7, 4, 4, 2)


def test_greedy_clears_lines():
    e = Environment()
    e.reset_episode(1)
    g = Greedy()
    for _ in range(1500):
        _, d = e.act(g(e))
        if d:
            break
    assert e.lines >= 50
