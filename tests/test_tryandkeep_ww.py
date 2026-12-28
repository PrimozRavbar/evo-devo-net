"""--offer-tk on --task waterworld runs through the normal episode; the diagnostic's helpers."""
import dataclasses
import os
import sys

import numpy as np
import pytest

pytest.importorskip("pettingzoo.sisl")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
import tryandkeep_ww_info as W  # noqa: E402
from evo_devo_net.devnet import closed as C  # noqa: E402
from evo_devo_net.devnet import game as G  # noqa: E402

CFG = dataclasses.replace(W.CFG, T_d=600, K=100, n_val=1)


def test_episode_runs_and_is_deterministic():
    sp = G.spec_for(CFG)
    th = sp.init(0)
    a, b = (C.episode_closed(th, sp, CFG, 5) for _ in range(2))
    assert a["score"] == b["score"] and a["learn"] == b["learn"] and a["N"] == b["N"]
    assert a["n_motor"] >= 7 and 0 < a["learn"] < 4 * a["fwd_dev"] and a["dev_eps"] == 1


def test_all_motor_groups_seeded_and_reached():
    net = G.Net(CFG, 0)
    m, g = C.motor_groups(net, 2)
    assert set(g) == {0, 1} and W.reached(net)[0] == len(m) == 7
    net.src[:], net.w[:] = net.cap, 0.0
    assert W.reached(net) == (7, 0)
    i, h = int(np.flatnonzero(net.pos[:, 1] * net.alive == 0)[0]), int(np.flatnonzero(net.alive & (net.pos[:, 1] == CFG.in_cols))[0])
    net.wu[:] = 0.0
    net.wu[i, net._in_mask(i)[0]] = 1.0
    net.src[h, 0], net.src[m[0], 0] = i, h                   # input HN -> hidden -> one motor
    assert W.reached(net) == (7, 1)
