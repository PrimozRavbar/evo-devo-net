"""GSC word groups as seqcls tasks (tasks2/gsc_groups.py)."""
import dataclasses

import numpy as np
import pytest

from evo_devo_net.devnet import game as G
from evo_devo_net.tasks2 import gsc as GS
from evo_devo_net.tasks2 import gsc_groups as GG
from evo_devo_net.tasks2 import seqcls as SQ

data = pytest.mark.skipif(not GS.WORDS, reason="no GSC data")


def test_split_is_the_seeded_permutation():
    assert len(GG.ALL_WORDS) == len(set(GG.ALL_WORDS)) == 35
    p = np.random.default_rng(20261229).permutation(35)
    for i, g in enumerate(GG.GROUPS.values()):
        assert g == sorted(GG.ALL_WORDS[j] for j in p[7 * i:7 * i + 7])


@data
def test_pools_and_labels_are_gsc_restricted_to_the_words():
    X, y, _, Xt, yt = GS.data5()
    assert GS.WORDS == GG.ALL_WORDS
    f, v = GS.pools()
    got = [[], [], 0]
    for name, words in GG.GROUPS.items():
        M = SQ.module(name)
        x, yy, _, xt, yyt = M.data5()
        a, b = M.pools()
        assert M.NCLS == 7 and set(a) <= set(f) and set(b) <= set(v)
        for idx in (a[:200], b[-200:]):
            assert [words[k] for k in yy[idx]] == [GS.WORDS[k] for k in y[idx]]
        k = np.arange(0, len(yyt), 97)
        assert np.array_equal(xt[k], Xt[xt.idx[k]]) and [words[j] for j in yyt[k]] == [GS.WORDS[j] for j in yt[xt.idx[k]]]
        assert set(np.unique(yyt)) == set(range(7)) and M.dev_stream(250, 3).shape == (250, 40)
        got[0] += a.tolist()
        got[1] += b.tolist()
        got[2] += len(yyt)
    assert sorted(got[0]) == f.tolist() and sorted(got[1]) == v.tolist() and got[2] == len(yt)          # a partition


@data
def test_dev_stream_uses_own_fit_clips():
    M = SQ.module("gsc_g2")
    ii = np.sort(np.random.default_rng(5).choice(M.pools()[0], 3, replace=False))
    assert np.array_equal(M.dev_stream(2 * M.T_BINS + 7, 5), np.asarray(GS.data5()[0][ii], float).reshape(-1, 40)[:2 * M.T_BINS + 7])


def test_held_out_group_is_refused_in_an_es_score(monkeypatch, tmp_path):
    import sys
    import train_devnet as D
    monkeypatch.setattr(SQ, "REFS", {**SQ.REFS, **{g: (0.5, 0.9) for g in GG.GROUPS}})
    assert SQ.check_es("shd,gsc_g1,gsc_g4") == ["shd", "gsc_g1", "gsc_g4"] and SQ.check_es("shd,gsc") == ["shd", "gsc"]
    for t in ("shd,gsc_g5", "gsc_g5", "gsc,gsc_g1"):
        with pytest.raises(AssertionError):
            SQ.check_es(t)
    monkeypatch.setattr(sys, "argv", ["x", "--task", "seqcls", "--tasks", "gsc_g1,gsc_g5", "--sq-fit", "600", "--sq-val", "300",
                                      "--log", str(tmp_path / "a.log")])
    with pytest.raises(AssertionError, match="held out"):
        D.main()


@data
def test_episode_on_two_groups(monkeypatch):
    from evo_devo_net.devnet import gamegene as GN
    monkeypatch.setattr(SQ, "REFS", {**SQ.REFS, **{g: (0.5, 0.9) for g in GG.GROUPS}})
    import test_gamegene_tk as T
    b = dataclasses.replace(T.speech(look=1, offer_range=1), tasks="gsc_g1,gsc_g5")
    gs = GN.GeneSpace(b)
    th, c, sp = gs.resolve(T.genome(gs), b)
    r = G.episode_seqcls(th, sp, c, 3)
    assert set(r["learn_by_task"]) == {"gsc_g1", "gsc_g5"} and r["learn"] == pytest.approx(sum(v[0] for v in r["learn_by_task"].values()))
    assert r["clip_fwd"] > 0 and r["score"] == pytest.approx(np.mean([(r[f"acc_val_{t}"] - 0.5) / 0.4 for t in ("gsc_g1", "gsc_g5")]))


def test_refs_are_the_logged_control_numbers():
    import re
    from os.path import dirname, join
    for g in GG.GROUPS:
        e, u = (open(join(dirname(__file__), "..", "runs", "gsc_groups", f"{g}_{m}.log")).read() for m in ("esn256", "gru128_fm"))
        best = re.search(r"RESULT.* acc_test ([\d.]+) acc_val [\d.]+ (\(rho \S+ in \S+ leak \S+\))", e)
        sub = [x for x in e.splitlines() if "SUBSET" in x and best[2][1:-1] in x][0]
        val = float(re.search(r"mean ([\d.]+)", sub)[1]), float(re.search(r"frozen-gru .* mean ([\d.]+)", u)[1])
        assert SQ.REFS[g] == val and SQ.REFS_TEST[g] == (float(best[1]), float(re.search(r"best-by-val .* acc_test ([\d.]+)", u)[1]))
