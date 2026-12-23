"""Tetris from the raw board (candidate task; all runs on it are CONTROL until a genome game is built).
SPEC FROZEN 2026-12-23 before any learning run.

Interface = minatar.Environment (so --game tetris works where the MinAtar wrappers are used):
  Environment("tetris", sticky_action_prob=p): seed(s), reset(), act(a) -> (reward, terminal), state() -> (21, 10, 2)
  bool, state_shape() -> (21, 10, 2), num_actions() -> 6, attribute last_action. make_env(game, sticky) dispatches
  between this task and MinAtar.
- Board 10 wide x 20 high (row 0 top). Standard 7 tetrominoes I O T S Z J L (index 0..6), defined in their n x n box
  (n = 4 for I/O, 3 otherwise); rotation = clockwise turn inside the box ((r, c) -> (c, n-1-r)), O never changes.
  Rotation tries horizontal kicks dx = 0, -1, +1, -2, +2 in that order (no vertical kicks); blocked -> no rotation.
- Spawn: box top-left at (row 0, col 3), rotation 0. Spawn overlapping the stack = top-out (terminal).
- 7-bag randomizer: piece sequence = concatenated random permutations of 0..6.
- Actions (6): 0 noop, 1 left, 2 right, 3 rotate cw, 4 soft-drop (down 1; blocked -> lock), 5 hard-drop (to the
  bottom, lock). Sticky actions: TETRIS_STICKY = 0.0 fixed for this task (make_env ignores the MinAtar --sticky
  value): a sticky repeat of hard-drop dumps the next piece at spawn, which made scripted greedy play collapse
  (13 vs 218 lines, seed 1). The env class still implements the MinAtar rule for a given p (previous action repeats).
- Step order: sticky draw; apply action; if the piece did not lock, gravity: on steps t with (t + 1) % GRAVITY_K == 0
  the piece moves down 1 row, blocked -> lock (no lock delay). GRAVITY_K = 3 (t counts steps from reset).
- Lock: cells written to the board, full rows cleared (rows above shift down), reward LINE_REWARD[lines] =
  0/1/3/5/8 for 0/1/2/3/4 lines; then the next piece spawns.
- Terminal on top-out. Step cap CAP = 5000 (truncation, enforced by the caller scripts, not here).
- Observation state() (21, 10, 2) bool: channel 0 rows 0-19 = locked board cells; channel 1 rows 0-19 = current
  piece cells; channel 0 row 20 cols 0-6 = one-hot of the next piece. The other 13 cells (ch0 row 20 cols 7-9, ch1
  row 20) are always 0. obs_flat() = the 407 informative inputs (200 board, 200 piece, 7 next).
- Randomness: seed(s) sets a stream rng = default_rng(s); each reset() draws an episode seed from it and then
  everything (bag sequence of N_BAGS bags, used cyclically; CAP + 1 sticky uniforms, used modulo CAP + 1) comes from
  default_rng(episode seed). reset_episode(ep_seed) starts that episode directly. An episode is a function of
  (episode seed, action sequence).
"""
from __future__ import annotations

import numpy as np

try:
    from numba import njit
except ImportError:                                                        # pure numpy fallback
    def njit(*a, **k):
        return a[0] if a and callable(a[0]) else (lambda f: f)

ROWS, COLS = 20, 10
N_ACT = 6
GRAVITY_K = 3
TETRIS_STICKY = 0.0
CAP = 5000
LINE_REWARD = np.array([0.0, 1.0, 3.0, 5.0, 8.0])
N_BAGS = CAP // 7 + 2                                                      # >= CAP + 2 pieces (one lock per step at most)
KICKS = np.array([0, -1, 1, -2, 2], np.int64)
SPAWN_X = 3
NOOP, LEFT, RIGHT, ROT, SOFT, HARD = range(6)

_BASE = [  # (cells, box size)
    ([(1, 0), (1, 1), (1, 2), (1, 3)], 4),  # I
    ([(0, 1), (0, 2), (1, 1), (1, 2)], 4),  # O
    ([(0, 1), (1, 0), (1, 1), (1, 2)], 3),  # T
    ([(0, 1), (0, 2), (1, 0), (1, 1)], 3),  # S
    ([(0, 0), (0, 1), (1, 1), (1, 2)], 3),  # Z
    ([(0, 0), (1, 0), (1, 1), (1, 2)], 3),  # J
    ([(0, 2), (1, 0), (1, 1), (1, 2)], 3),  # L
]


def _shapes():
    S = np.zeros((7, 4, 4, 2), np.int64)                                   # piece, rot, cell, (r, c)
    for p, (cells, n) in enumerate(_BASE):
        cur = list(cells)
        for r in range(4):
            S[p, r] = np.array(sorted(cur))
            if p != 1:
                cur = [(c, n - 1 - rr) for rr, c in cur]
    return S


SHAPES = _shapes()


@njit(cache=True)
def collides(board, shapes, p, rot, y, x):
    for i in range(4):
        r = y + shapes[p, rot, i, 0]
        c = x + shapes[p, rot, i, 1]
        if r < 0 or r >= 20 or c < 0 or c >= 10 or board[r, c]:
            return True
    return False


@njit(cache=True)
def drop_y(board, shapes, p, rot, y, x):
    while not collides(board, shapes, p, rot, y + 1, x):
        y += 1
    return y


@njit(cache=True)
def lock(board, shapes, p, rot, y, x):
    """Write the piece, clear full rows in place; returns lines cleared."""
    for i in range(4):
        board[y + shapes[p, rot, i, 0], x + shapes[p, rot, i, 1]] = 1
    n = 0
    dst = 19
    for src in range(19, -1, -1):
        full = True
        for c in range(10):
            if board[src, c] == 0:
                full = False
                break
        if full:
            n += 1
        else:
            if dst != src:
                for c in range(10):
                    board[dst, c] = board[src, c]
            dst -= 1
    for r in range(dst, -1, -1):
        for c in range(10):
            board[r, c] = 0
    return n


@njit(cache=True)
def step_core(board, st, seq, shapes, kicks, a, k):
    """st = [piece, rot, y, x, t, seq_idx]. Returns (lines, locked, topout)."""
    p, rot, y, x = st[0], st[1], st[2], st[3]
    locked = False
    if a == 1:
        if not collides(board, shapes, p, rot, y, x - 1):
            x -= 1
    elif a == 2:
        if not collides(board, shapes, p, rot, y, x + 1):
            x += 1
    elif a == 3:
        nr = (rot + 1) % 4
        for j in range(kicks.shape[0]):
            if not collides(board, shapes, p, nr, y, x + kicks[j]):
                rot = nr
                x += kicks[j]
                break
    elif a == 4:
        if collides(board, shapes, p, rot, y + 1, x):
            locked = True
        else:
            y += 1
    elif a == 5:
        y = drop_y(board, shapes, p, rot, y, x)
        locked = True
    if not locked and (st[4] + 1) % k == 0:
        if collides(board, shapes, p, rot, y + 1, x):
            locked = True
        else:
            y += 1
    st[4] += 1
    lines = 0
    topout = False
    if locked:
        lines = lock(board, shapes, p, rot, y, x)
        st[5] += 1
        p = seq[st[5] % seq.shape[0]]
        rot, y, x = 0, 0, 3
        topout = collides(board, shapes, p, rot, y, x)
    st[0], st[1], st[2], st[3] = p, rot, y, x
    return lines, locked, topout


class Environment:
    """minatar.Environment-like Tetris."""

    def __init__(self, game: str = "tetris", sticky_action_prob: float = TETRIS_STICKY, gravity_k: int = GRAVITY_K):
        assert game == "tetris"
        self.sticky = float(sticky_action_prob)
        self.k = int(gravity_k)
        self.rng = np.random.default_rng(0)
        self.last_action = 0
        self.board = np.zeros((ROWS, COLS), np.int8)
        self.st = np.zeros(6, np.int64)
        self.reset()

    def seed(self, s: int) -> None:
        self.rng = np.random.default_rng(int(s))

    def reset(self) -> None:
        self.reset_episode(int(self.rng.integers(2 ** 63)))

    def reset_episode(self, ep_seed: int) -> None:
        er = np.random.default_rng(int(ep_seed))
        self.seq = np.argsort(er.random((N_BAGS, 7)), 1).ravel().astype(np.int64)
        self.u = er.random(CAP + 1)
        self.board[:] = 0
        self.st[:] = (self.seq[0], 0, 0, SPAWN_X, 0, 0)
        self.last_action = 0
        self.lines = 0
        self.pieces = 0
        self.terminal = False

    def act(self, a: int) -> tuple[float, bool]:
        a = int(a)
        if self.u[self.st[4] % (CAP + 1)] < self.sticky:
            a = self.last_action
        self.last_action = a
        n, locked, top = step_core(self.board, self.st, self.seq, SHAPES, KICKS, a, self.k)
        self.lines += n
        self.pieces += int(locked)
        self.terminal = bool(top)
        return float(LINE_REWARD[n]), self.terminal

    def piece_cells(self) -> np.ndarray:
        p, rot, y, x = self.st[:4]
        return SHAPES[p, rot] + np.array([y, x])

    @property
    def next_piece(self) -> int:
        return int(self.seq[(self.st[5] + 1) % len(self.seq)])

    def state(self) -> np.ndarray:
        s = np.zeros((ROWS + 1, COLS, 2), bool)
        s[:ROWS, :, 0] = self.board
        pc = self.piece_cells()
        s[pc[:, 0], pc[:, 1], 1] = True
        s[ROWS, self.next_piece, 0] = True
        return s

    def obs_flat(self) -> np.ndarray:
        s = self.state()
        return np.concatenate([s[:ROWS, :, 0].ravel(), s[:ROWS, :, 1].ravel(), s[ROWS, :7, 0]]).astype(np.float32)

    def state_shape(self) -> tuple[int, int, int]:
        return (ROWS + 1, COLS, 2)

    def num_actions(self) -> int:
        return N_ACT


def make_env(game: str, sticky_action_prob: float = 0.1):
    if game == "tetris":
        return Environment(game, sticky_action_prob=TETRIS_STICKY)
    from minatar import Environment as MEnv
    return MEnv(game, sticky_action_prob=sticky_action_prob)


def default_cap(game: str, cap: int | None) -> int:
    return cap if cap else (CAP if game == "tetris" else 1000)


# ---------------- scripted greedy placement (CONTROL reference, not a learner) ----------------
@njit(cache=True)
def _features(board):
    h = np.zeros(10, np.int64)
    holes = 0
    for c in range(10):
        top = 20
        for r in range(20):
            if board[r, c]:
                top = r
                break
        h[c] = 20 - top
        for r in range(top + 1, 20):
            if board[r, c] == 0:
                holes += 1
    bump = 0
    for c in range(9):
        bump += abs(h[c] - h[c + 1])
    return h.sum(), holes, bump


@njit(cache=True)
def best_placement(board, shapes, kicks, p):
    """Greedy over (rot, x) reachable from spawn by rotating then sliding: maximise
    -0.51 agg_height + 0.76 lines - 0.36 holes - 0.18 bumpiness (Yiyuan Lee weights)."""
    best, br, bx = -1e18, 0, 3
    tmp = np.zeros((20, 10), np.int8)
    for rot in range(4):
        # reach rotation at spawn with kicks
        r0, x0, ok = 0, 3, True
        for _ in range(rot):
            nr = (r0 + 1) % 4
            moved = False
            for j in range(kicks.shape[0]):
                if not collides(board, shapes, p, nr, 0, x0 + kicks[j]):
                    r0, x0, moved = nr, x0 + kicks[j], True
                    break
            if not moved:
                ok = False
                break
        if not ok:
            continue
        for d in (-1, 1):
            x = x0 if d == -1 else x0 + 1
            while True:
                if collides(board, shapes, p, rot, 0, x):
                    break
                y = drop_y(board, shapes, p, rot, 0, x)
                tmp[:, :] = board
                n = lock(tmp, shapes, p, rot, y, x)
                agg, holes, bump = _features(tmp)
                sc = -0.51 * agg + 0.76 * n - 0.36 * holes - 0.18 * bump
                if sc > best:
                    best, br, bx = sc, rot, x
                x += d
    return br, bx


class Greedy:
    """Closed-loop per-piece placement controller: rotate to target, slide, hard-drop."""

    def __init__(self):
        self.key = -1

    def __call__(self, env: Environment) -> int:
        if env.st[5] != self.key:
            self.key = int(env.st[5])
            self.tr, self.tx = best_placement(env.board, SHAPES, KICKS, int(env.st[0]))
            self.n = 0
        self.n += 1
        rot, x = int(env.st[1]), int(env.st[3])
        if self.n > 20:
            return HARD
        if rot != self.tr:
            return ROT
        if x < self.tx:
            return RIGHT
        if x > self.tx:
            return LEFT
        return HARD
