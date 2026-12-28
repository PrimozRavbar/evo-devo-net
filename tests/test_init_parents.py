"""train_devnet.py --init-parents and tryandkeep_ww.py select --export-top."""
import os
import sys

import numpy as np
import pytest

from evo_devo_net.devnet import closed as C
from evo_devo_net.devnet import game as G

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts"), os.path.dirname(os.path.abspath(__file__))]
from test_trykeep import cfg_, theta  # noqa: E402

GOLDEN = (11, "1423acdac8d86ded", "9c633bd1207cae47")            # code of 6bb12ab, before --init-parents


@pytest.fixture
def train(tmp_path, monkeypatch):
    """Toy Breakout ES through train_devnet.main (its fixed TEST seed replaced). Returns (log text, evaluated thetas)."""
    import train_devnet as D
    monkeypatch.setattr(C, "N_TEST", 1)
    monkeypatch.setattr(C, "CLOSED_TEST_SEED", 11)
    seen, ep = [], C.episode_closed

    def spy(th, sp, c, seed, test=False):
        seen.append((np.array(th), seed, test))
        return ep(th, sp, c, seed, test)
    monkeypatch.setattr(C, "episode_closed", spy)

    def go(name, **kw):
        seen.clear()
        c = cfg_(T_d=300, K=30, n_val=1)
        fl = {k: v for k, v in c.dict().items() if v != getattr(G.Cfg(), k)}
        fl.update(dict(iters=2, pairs=2, ga_mu=2, eval_seeds=1, workers=1, seed=0, save_parents=1, log=str(tmp_path / f"{name}.log")), **kw)
        monkeypatch.setattr(sys, "argv", ["x"] + [z for k, v in fl.items() for z in ("--" + k.replace("_", "-"), str(v))])
        D.main()
        return open(tmp_path / f"{name}.log").read(), [x for x in seen if not x[2]]
    return go


def _strip(t):
    """Log lines without times and without the config line."""
    import re
    return [re.sub(r"\| (total )?\d+s$", "", x) for x in t.splitlines() if not x.startswith("config ")]


def test_iteration_0_uses_exactly_the_given_parents_and_resume(train, tmp_path):
    sp = G.spec_for(cfg_())
    P = np.array([theta(sp, s) for s in (1, 2)])
    np.savez(tmp_path / "p.npz", parents=P)
    t, seen = train("a", init_parents=str(tmp_path / "p.npz"))
    th = [x[0] for x in seen]
    assert len(th) == 2 * (2 + 4) and np.array_equal(th[0], P[0]) and np.array_equal(th[1], P[1])
    assert all(np.allclose(th[2 + 2 * j] + th[3 + 2 * j], 2 * P[j]) for j in range(2))     # one antithetic pair per parent
    assert "init-parents: iteration 0 uses the 2 parents" in t
    # resume: 1 iteration, checkpoint, then the second one = the uninterrupted run
    z = np.load(tmp_path / "a_ckpt.npz")
    assert int(z["it"]) == 0
    end = np.load(tmp_path / "a_parents/it1.npy")
    t2, seen2 = train("a", init_parents=str(tmp_path / "p.npz"))
    assert "resume from" in t2 and len(seen2) == 6 and all(np.array_equal(a[0], b) for a, b in zip(seen2, th[6:]))
    assert np.array_equal(np.load(tmp_path / "a_parents/it1.npy"), end)


@pytest.mark.parametrize("how", ["mu", "P", "both"])
def test_wrong_shape_or_two_starts_are_refused(train, tmp_path, how):
    P = np.array([theta(G.spec_for(cfg_()), s) for s in (1, 2)])
    np.savez(tmp_path / "p.npz", parents=dict(mu=P[:1], P=P[:, :-1], both=P)[how])
    np.save(tmp_path / "i_theta.npy", P[0])
    with pytest.raises(AssertionError):
        train("b", init_parents=str(tmp_path / "p.npz"), **(dict(init_theta=str(tmp_path / "i_theta.npy")) if how == "both" else {}))


def test_init_theta_run_is_unchanged(train, tmp_path):
    """--init-theta without the new flag: parents, log and final genome as on commit 6bb12ab."""
    import hashlib
    np.save(tmp_path / "i_theta.npy", theta(G.spec_for(cfg_())))
    t, seen = train("c", init_theta=str(tmp_path / "i_theta.npy"))
    h = hashlib.sha256()
    for x, s, _ in seen:
        h.update(x.tobytes() + str(s).encode())
    lines = [x for x in _strip(t) if x.startswith(("it ", "TEST"))]
    assert (len(seen), h.hexdigest()[:16], hashlib.sha256("\n".join(lines).encode()).hexdigest()[:16]) == GOLDEN


def test_export_top_uses_the_return_only(tmp_path, monkeypatch):
    pytest.importorskip("pettingzoo.sisl")
    import tryandkeep_ww as V
    ret, reached = [1.0, 5.0, 2.0, 5.0], [9, 0, 9, 9]                     # 1 is blind and unreached, 1 and 3 tie
    monkeypatch.setattr(V, "N_POL", 4)
    ths = [V.theta(p) for p in range(4)]

    def unit(th, sds, n, blind=True):
        p = [np.array_equal(th, t) for t in ths].index(True)
        return dict(ret=[[ret[p]]], zeroed=[[ret[p] if p == 1 else -9.0]], N=[9], E=[9], E_in=[9], learn_fwd_dev=[1.0],
                    reached=[reached[p]], motors=[9], ch_per_motor=[0])
    monkeypatch.setattr(V, "unit", unit)
    monkeypatch.setattr(sys, "argv", ["x", "--steps", "select", "--log", str(tmp_path / "s.log"), "--export-top", "3"])
    V.main()
    z = np.load(tmp_path / "s_top3.npz")
    assert z["policies"].tolist() == [1, 3, 2] and z["ret"].tolist() == [5.0, 5.0, 2.0]
    assert np.array_equal(z["parents"], np.array([ths[p] for p in (1, 3, 2)]))
