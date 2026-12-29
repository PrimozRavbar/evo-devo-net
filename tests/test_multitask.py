"""--xt-rank and scripts/multitask_score.py."""
import dataclasses
import json
import os
import re
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
import multitask_score as MS  # noqa: E402
import tryandkeep_speech as S  # noqa: E402
from evo_devo_net.devnet import closed as C  # noqa: E402
from evo_devo_net.devnet import game as G  # noqa: E402
from evo_devo_net.devnet import gamegene as GG  # noqa: E402
from evo_devo_net.devnet import xtask as XE  # noqa: E402
from evo_devo_net.tasks2 import gsc as GS  # noqa: E402
from evo_devo_net.tasks2 import seqcls as SQ  # noqa: E402
from evo_devo_net.tasks2 import xtask as XT  # noqa: E402

XS = "cheetah_fb,gsc_g1"


def test_rank_score_on_a_toy_population():
    def pop(A, B):                                          # A, B: candidates x seeds
        return [dict(members=["a", "b"], raw_a=float(A[j][k]), raw_b=float(B[j][k])) for j in range(len(A)) for k in range(2)]
    A = [[0, 5], [0, 1], [7, 1], [9, 1]]
    B = [[.1, .4], [.2, .3], [.3, .2], [.4, .1]]
    a0, a1 = np.array([.5, .5, 2, 3]) / 3 - .5, np.array([3, 1, 1, 1]) / 3 - .5
    b0, b1 = np.arange(4) / 3 - .5, np.arange(4)[::-1] / 3 - .5
    want = (a0 + a1 + b0 + b1) / 4
    got = XE.rank_scores(pop(A, B), 4)
    assert np.allclose(got, want) and abs(got.sum()) < 1e-12
    assert np.allclose(XE.rank_scores(pop(np.exp(np.array(A)) * 1e3 - 5, B), 4), want)          # only the order inside a member counts
    s = GG.eligible_scores(got, [1, 1, 1, 2.5], 2.0)
    assert np.argmin(s) == 3 and np.array_equal(s[:3], got[:3])


def test_dead_band_and_unequal_seeds():
    """2 candidates' worth of jitter counts as standing still, on locomotion only; each member counts once whatever its seeds."""
    def r(ms, **raw):
        return dict(members=list(ms), **{f"raw_{k}": v for k, v in raw.items()})
    A, B = "cheetah_fb", "gsc_g1"
    run = [[0.05, 3, 3, 3], [-0.1, 2, 2, 2], [0.11, 1, 1, 1]]                                    # locomotion, 4 evaluations
    sp = [[.50, .1], [.55, .2], [.45, .3]]                                                       # speech, 2
    res = [r((A, B), cheetah_fb=run[j][k], gsc_g1=sp[j][k]) if k < 2 else r((A,), cheetah_fb=run[j][k]) for j in range(3) for k in range(4)]
    loco = np.mean([[-.25, -.25, .5]] + [[.5, 0, -.5]] * 3, 0)                                   # 0.05 and -0.1 tie at 0, 0.11 does not
    speech = np.mean([[0, .5, -.5], [-.5, 0, .5]], 0)
    assert np.allclose(XE.rank_scores(res, 3, 0.1), (loco + speech) / 2)
    loco0 = np.mean([[0, -.5, .5]] + [[.5, 0, -.5]] * 3, 0)
    assert np.allclose(XE.rank_scores(res, 3), (loco0 + speech) / 2) and res[0]["raw_cheetah_fb"] == 0.05
    same = [r((B,), gsc_g1=x) for x in (0.01, 0.02)]
    assert XE.rank_scores(same, 2, 0.1).tolist() == [-.5, .5]                                    # no dead band on speech
    assert XE.plan("cheetah_fb,gsc_g1,walker_fb", 2, 4) == [("cheetah_fb", "gsc_g1", "walker_fb")] * 2 + [("cheetah_fb", "walker_fb")] * 2
    by = [dict(learn_by_task=dict(a=(1, 1), b=(1, 4))), dict(learn_by_task=dict(a=(3, 1)))]
    assert GG.worst_ratio(by) == 2.0 and GG.worst_ratio(by[::-1]) == 2.0


def test_unset_refs_are_fine_with_ranks_but_held_out_tasks_are_not(monkeypatch, tmp_path):
    import train_devnet as D
    assert XT.check_es(XS, 1) == XS.split(",")
    for t in XT.HELD_OUT:
        with pytest.raises(AssertionError, match="held out"):
            XT.check_es("cheetah_fb," + t, 1)
        monkeypatch.setattr(sys, "argv", ["x", "--task", "xtask", "--xtasks", "cheetah_fb," + t, "--xt-rank", "1", "--log", str(tmp_path / "a.log")])
        with pytest.raises(AssertionError, match="held out"):
            D.main()
    monkeypatch.setattr(sys, "argv", ["x", "--task", "cheetah_fb", "--xt-rank", "1", "--log", str(tmp_path / "a.log")])
    with pytest.raises(AssertionError, match="xt-rank"):
        D.main()


def small(monkeypatch):
    monkeypatch.setattr(C, "N_TEST", 2)
    for g in ("gsc_g1", "gsc_g5"):
        monkeypatch.setattr(SQ.module(g), "N_TEST", 60)


def es(tmp_path, monkeypatch, name, start, **kw):
    import train_devnet as D
    b = dataclasses.replace(S.CFG, task="xtask", xtasks=XS, xt_rank=1, look=1, offer_range=1, T_d=800, loco_len=40, sq_fit=600, sq_val=300)
    fl = {k: v for k, v in b.dict().items() if v != getattr(G.Cfg(), k)}
    fl.update(dict(iters=3, pairs=2, ga_mu=2, eval_seeds=1, xt_loco_seeds=2, xt_dead=0.1, workers=1, seed=0, rs_init=0, init_theta=start, log=str(tmp_path / f"{name}.log")), **kw)
    monkeypatch.setattr(sys, "argv", ["x"] + [z for k, v in fl.items() for z in ("--" + k.replace("_", "-"), str(v))])
    D.main()
    return b, open(tmp_path / f"{name}.log").read()


@pytest.mark.skipif(not GS.WORDS, reason="no GSC data")
def test_es_resume(monkeypatch, tmp_path):
    small(monkeypatch)
    b0 = dataclasses.replace(S.CFG, look=1, offer_range=1)
    start = str(tmp_path / "start.npy")
    np.save(start, 3 * G.spec_for(b0).init(1))
    _, t = es(tmp_path, monkeypatch, "G", start, game_gene=1, gg_sigma=0.05)
    assert "evaluations per candidate and iteration: cheetah_fb,gsc_g1 | cheetah_fb" in t
    its = [x for x in t.splitlines() if x.startswith("it ")]
    assert len(its) == 3 and all("rank_score" in x and "raw per candidate" in x and "cum ES flops" in x and " s nan" not in x for x in its)
    # the top parent of an iteration is the first candidate: its raw scores are logged twice
    raw = re.search(r"raw per candidate cheetah_fb \[(\S+)", its[1])[1]
    assert float(re.search(r"top cheetah_fb raw (\S+)", its[1])[1]) == pytest.approx(float(raw), abs=1e-3)
    # resume: 2 iterations, then on to 3 = the uninterrupted run
    es(tmp_path, monkeypatch, "H", start, game_gene=1, gg_sigma=0.05, iters=2)
    _, r = es(tmp_path, monkeypatch, "H", start, game_gene=1, gg_sigma=0.05, resume=1)
    assert "resume from" in r and np.array_equal(np.load(tmp_path / "G_theta.npy"), np.load(tmp_path / "H_theta.npy"))
    cut = lambda x: re.sub(r"\| \d+s", "", x)  # noqa: E731
    assert cut(its[2]) == cut([x for x in r.splitlines() if x.startswith("it 2 ")][-1])


def flags(monkeypatch, start_cfg, **run):
    """The scorer's expectations set to the toy runs."""
    monkeypatch.setattr(MS, "GAME", start_cfg)
    monkeypatch.setattr(MS, "RUN", {**MS.RUN, **run})
    for k, v in dict(DEV=2, EPS=2, ELIG=1, HELD=("gsc_g5", "ant_fb")).items():
        monkeypatch.setattr(MS, k, v)


@pytest.mark.skipif(not GS.WORDS, reason="no GSC data")
def test_scorer_smoke_on_toy_runs(monkeypatch, tmp_path):
    small(monkeypatch)
    monkeypatch.setattr(MS, "SEEDS", (0, 1))
    start = str(tmp_path / "start.npy")
    np.save(start, 3 * G.spec_for(dataclasses.replace(S.CFG, look=1, offer_range=1)).init(1))
    toy = dict(iters=2, pairs=1, ga_mu=2, eval_seeds=1, xt_loco_seeds=2)
    for arm in "GF":
        for s in (0, 1):
            base, _ = es(tmp_path, monkeypatch, f"{arm}{s}", start, seed=s, save_parents=1, max_learn=2.0, **toy,
                         **(dict(game_gene=1, gg_sigma=0.2) if arm == "G" else {}))
    flags(monkeypatch, base, **toy)
    log = tmp_path / "score.log"

    def go(runs, *more, to=log):
        monkeypatch.setattr(sys, "argv", ["x", "--runs", ",".join(f"{tmp_path}/{r}.log" for r in runs), "--log", str(to), *more])
        MS.main()
    al = ["F1", "G0", "F0", "G1"]
    with pytest.raises(AssertionError, match="not fixed"):
        go(al, "--heldout")
    assert not log.exists() or "ant_fb" not in open(log).read()
    go(["G0"])
    with pytest.raises(AssertionError, match="needs all"):
        go(["G0"], "--heldout")
    with pytest.raises(AssertionError, match="not fixed"):                                      # 1 of 4 finals fixed
        go(al, "--heldout")
    go(al)
    t = open(log).read()
    data = lambda t: [json.loads(x[5:]) for x in t.splitlines() if x.startswith("DATA ")]  # noqa: E731
    u = {d["key"]: d for d in data(t)}
    assert not any(h in k for k in u for h in ("gsc_g5", "ant_fb")) and "VERDICT TRANSFERS" not in t and "VERDICT GAME" not in t
    assert all(u[f"final_{r}"]["source"] == [1, 0] for r in al if u[f"elig_{r}_it1_p0"]["eligible"])
    assert t.count("VERDICT LEARNED G: ") == t.count("VERDICT LEARNED F: ") == 1 and "VERDICT WIRING F: " in t
    assert "share of running raw values outside +/-0.1 per iteration: " in t and "top parent raw cheetah_fb: " in t
    # seeds: shared by G, F and the start inside an ES seed, different between ES seeds; grown = the ES episode with that seed
    monkeypatch.setitem(XT.NVAL, "cheetah_fb", 2)
    th, sp = np.load(start), G.spec_for(base)
    for s in (0, 1):
        raw, _, o, _, _ = XE.member_episode(th, sp, base, "cheetah_fb", MS.ep_seed(MS.STREAM, s, 1))
        x = u[f"start_s{s}_cheetah_fb_k1"]
        assert (x["grown"], x["N"], x["E"]) == (raw, o["N"], o["E"]) and x["learn_fwd_dev"] == pytest.approx(o["learn"] / o["fwd_dev"])
        assert "CONTROL_sparse" not in x and "CONTROL_sparse" in u[f"F{s}_cheetah_fb_k1"]
    assert u["start_s0_gsc_g1_k0"]["grown"] != u["start_s1_gsc_g1_k0"]["grown"]
    # held out: once, in this log only
    go(al, "--heldout")
    t = open(log).read()
    assert t.count("VERDICT TRANSFERS G ") == t.count("VERDICT TRANSFERS F ") == 2 and t.count("VERDICT GAME HELPS") == 1
    n = len(data(t))
    monkeypatch.setattr(MS, "unit", None)                                                       # nothing is measured again
    go(al, "--heldout")
    assert len(data(open(log).read())) == n
    other = tmp_path / "other.log"
    other.write_text("".join(x + "\n" for x in t.splitlines() if '"final_' in x))
    with pytest.raises(AssertionError, match="already scored"):
        go(al, "--heldout", to=other)
    # a logged failed run counts as fixed: its arm and GAME HELPS are undecided, the other arm is judged
    fail = tmp_path / "fail.log"
    fail.write_text("".join(("DATA " + json.dumps(dict(key="final_G1", source=None, theta="", ratio={})) if '"final_G1"' in x else x) + "\n"
                            for x in t.splitlines() if '"key"' in x))
    (tmp_path / "HELDOUT_SCORED_IN").unlink()
    go(al, "--heldout", to=fail)
    t = open(fail).read().split("multitask_score HELD OUT runs")[-1]
    assert "FINAL G1 (arm G, seed 1): RUN FAILED" in t and "VERDICT arm G: undecided, 1 of 2 finals, failed: G1" in t
    assert "VERDICT TRANSFERS G " not in t and t.count("VERDICT TRANSFERS F ") == 2 and "VERDICT GAME HELPS: undecided, a run failed" in t
    # a run that is not the launch command is refused
    monkeypatch.setattr(MS, "RUN", {**MS.RUN, "sigma": 0.1})
    with pytest.raises(AssertionError, match="launch command"):
        go(al)


def test_final_falls_back_to_the_last_eligible_parent(monkeypatch, tmp_path):
    b = dataclasses.replace(S.CFG, task="xtask", xtasks=XS, xt_rank=1, look=1, offer_range=1, sq_fit=600, sq_val=300)
    P = G.spec_for(b).P
    os.makedirs(tmp_path / "R_parents")
    cost = {3: 2.5, 2: 2.0, 1: 1.9, 0: 0.5, 7: 3.0}                                             # genome -> worst learn/fwd_dev
    for it, ps in enumerate(([0, 1], [1, 7], [3, 2])):
        np.save(tmp_path / "R_parents" / f"it{it}.npy", np.array([np.full(P, float(x)) for x in ps]))
    run = dict(name="R", path=str(tmp_path / "R.log"), base=b, gs=None, seed=0, iters=3)
    monkeypatch.setattr(MS.XE, "episode_xtask", lambda th, sp, c, sd: dict(learn_by_task=dict(cheetah_fb=(cost[int(th[0])], 1.0), gsc_g1=(0.1, 1.0))))
    f = MS.fix_final(MS.Log(str(tmp_path / "a.log")), run)
    assert f["source"] == [1, 0] and MS.load_final(run, f)[0] == 1.0                            # exactly 2.0 is not under 2.0
    monkeypatch.setattr(MS, "LIMIT", 0.4)
    assert MS.fix_final(MS.Log(str(tmp_path / "b.log")), run)["source"] is None
    np.save(tmp_path / "R_parents" / "it1.npy", np.zeros((2, P)))
    with pytest.raises(AssertionError, match="changed after"):
        MS.load_final(run, f)


@pytest.mark.skipif(not GS.WORDS, reason="no GSC data")
def test_sparse_draw_differs_per_es_seed(monkeypatch):
    small(monkeypatch)
    b = dataclasses.replace(S.CFG, task="xtask", xtasks=XS, xt_rank=1, look=1, offer_range=1, T_d=800, sq_fit=600, sq_val=300)
    draws, real = [], MS.R.randomise
    monkeypatch.setattr(MS.R, "randomise", lambda net, z, d, **k: (draws.append(d), real(net, z, d, **k))[1])
    for s in MS.SEEDS:
        for k in (0, 9):
            MS.unit(MS.play(3 * G.spec_for(b).init(1), b, None), "gsc_g1", s, k, 600)
    assert draws[::3] == [300, 309, 400, 409, 500, 509, 600, 609]


def test_cost_note():
    u = lambda r, w=None, f=1.0: dict(learn_fwd_dev=r, dev_ops=f * (1 + r), lifelong=w is not None, **({} if w is None else dict(learn_fwd_dev_with_scoring=w)))  # noqa: E731
    assert MS.total_ratio([u(3.0, f=1.0), u(1.0, f=3.0)]) == 1.5                                # sums, not a mean of ratios
    assert MS.cost_note(dict(a=[u(1.9), u(1.9)])) == ""
    assert "OVER THE HARD LIMIT (2.0): b 2.00" in MS.cost_note(dict(a=[u(1.0)], b=[u(1.5), u(2.5)]))
    n = MS.cost_note(dict(a=[u(1.0, 2.5)], b=[u(0.5)]))
    assert "with the calls while scored: a 2.50 | with them OVER THE HARD LIMIT (2.0): a 2.50" in n and n.count("OVER") == 1


def test_expected_settings_are_the_written_launch_command():
    doc = open(os.path.join(os.path.dirname(__file__), "..", "docs", "multitask_es.md")).read()
    tok = doc[doc.index("python train_devnet.py --task xtask"):].split("- RUNS:")[0].split()
    got = {a[2:].replace("-", "_"): b for a, b in zip(tok, tok[1:]) if a.startswith("--")}
    cfg = {**MS.GAME.dict(), **MS.RUN, "gg_sigma": 0.2}
    free = {"game_gene", "init_theta", "workers", "seed", "log"}
    assert free <= set(got) and all(type(cfg[k])(v) == cfg[k] for k, v in got.items() if k not in free)
    flagged = {k for k, v in MS.GAME.dict().items() if v != getattr(G.Cfg(), k)} | set(MS.RUN)
    assert flagged <= set(got)                                                                   # nothing is expected that the command does not set


def test_rule_on_made_up_numbers():
    assert MS.W([0.05, 3, -0.1, 1], [-0.1, 1, 0.0, 2], "walker_fb") == (0.5 + 1 + 0.5 + 0) / 4        # jitter ties at 0
    assert MS.W([0.05, 3], [-0.1, 1], "gsc_g1") == 1.0
    assert MS.holm([0.012, 0.016, 0.02, 0.9]) == [True, True, True, False] and MS.holm([0.013, 0.001, 0.001, 0.001]) == [True] * 4
    assert MS.holm([0.02, 0.02, 0.02, 0.02]) == [False] * 4
    ts = MS.MEMBERS.split(",")
    hi, no = [.9, .8, .85, .95], [.5, .6, .4, .5]
    v = lambda run, sp, **k: MS.mean_verdict("X", {t: run if t in MS.LO.TASKS else sp for t in ts}, ts, "yes", "yes across", **k).split("-> ")[1]  # noqa: E731
    assert v(hi, hi) == "yes across" and v(no, hi) == "yes" and v(no, no) == "undecided" and v([.1] * 4, [.2] * 4) == "undecided"
    assert v(hi, hi, block="no claim") == "no claim"
    A = lambda x: {t: x for t in MS.HELD}  # noqa: E731
    end = lambda z: [x.split("-> ")[1] for x in z]  # noqa: E731
    assert end(MS.transfers("G", MS.HELD, A(hi), A(hi), False)) == ["transfers"] * 4
    assert end(MS.transfers("G", MS.HELD, A(hi), A(no), False)) == ["undecided"] * 4                    # sparse random nets are as good
    assert end(MS.transfers("G", MS.HELD, A(hi), A(hi), True)) == ["transfers"] + ["not like for like (lifelong = 1), no claim"] * 3
    assert [MS.game_helps(w).split("-> ")[1] for w in (hi, no, [.1, .2, .15, .05])] == ["helps", "undecided", "worse"]


@pytest.mark.skipif(not GS.WORDS, reason="no GSC data")
@pytest.mark.parametrize("vals", [dict(lifelong=1), dict(tk=0, model="plain")])
def test_other_decoded_games(monkeypatch, vals):
    small(monkeypatch)
    monkeypatch.setattr(MS, "EPS", 2)
    b = dataclasses.replace(S.CFG, task="xtask", xtasks=XS, xt_rank=1, look=1, offer_range=1, T_d=800, loco_len=40, sq_fit=600, sq_val=300)
    gs = GG.GeneSpace(b)
    g = gs.lift(3 * G.spec_for(b).init(1), GG.encode({**GG.base_values(b), **vals}))
    p = MS.play(g, b, gs)
    for t in ("cheetah_fb", "gsc_g1"):
        u = MS.unit(p, t, 0, 0, 600)
        assert np.isfinite([u["grown"], u["CONTROL_sparse"]]).all() and ("CONTROL_yoked" in u) == ("tk" not in vals)
        assert u["lifelong"] == ("lifelong" in vals and t == "cheetah_fb")
        if u["lifelong"]:
            assert u["learn_fwd_dev_with_scoring"] > u["learn_fwd_dev"]


def test_sparse_control_keeps_the_input_layout():
    b = dataclasses.replace(S.CFG, look=1, offer_range=1, T_d=800, task="gsc")
    sp = G.spec_for(b)
    net = MS.grow(3 * sp.init(1), sp, b, "gsc_g1", 5)[0]
    A = np.flatnonzero(net.alive)
    k, fan = (net.wu != 0).sum(1), (net.src < net.cap).sum(1)
    r = MS.R.randomise(net, MS.R.CFGS[0], 1, own_mask=True)
    assert np.array_equal((r.wu != 0).sum(1), k) and np.array_equal((r.src < r.cap).sum(1), fan) and k.any()
    assert all(set(np.flatnonzero(r.wu[i])) <= set(r._in_mask(i)) for i in A)
