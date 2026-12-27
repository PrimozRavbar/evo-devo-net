import numpy as np

from evo_devo_net.tasks2 import waterworld as WW


def test_encode_shape_and_ranges():
    env = WW.Batch(2, 3)
    u = env.reset()
    assert u.shape == (2, WW.DIN)
    u, r, done = env.step(np.zeros((2, 2)))
    assert u.shape == (2, WW.DIN) and r.shape == (2,) and not done
    assert u[:, :120].min() >= 0 and u[:, :120].max() <= 1.5


def test_deterministic_and_full_length():
    a = WW.reference("random", 2, 5)
    b = WW.reference("random", 2, 5)
    assert np.array_equal(a, b)
    env = WW.Batch(1, 0)
    env.reset()
    n, done = 0, False
    while not done:
        _, _, done = env.step(np.zeros((1, 2)))
        n += 1
    assert n == WW.T_EP
