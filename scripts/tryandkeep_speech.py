"""PRE-CHECK of game TRY-AND-KEEP on speech (--task shd | gsc; docs/game_try_and_keep.md; no learning). The dev net's readout
is the usual ridge on [final, mean] state (tasks2/shd.evaluate_ds). Same policies as scripts/tryandkeep_check.py.
  info    informativeness and cost for 5 random policies (3 at scale 1, 2 at scale 3; not the policies of step 1): share of
          shown candidates / held synapses whose correlations are exactly 0, spread of the non-zero ones, learn/fwd_dev.
  step 1  24 random policies (12 at init scale 1, 12 at scale 3) grow a net; selection by val accuracy on SEL_FIT / SEL_VAL
          clips drawn from the fit / val pool; the best one is scored ONCE on TEST with the task's full fit, and once more
          on TEST with every input zeroed (readout refitted: constant features, so this is the constant-class score).
  step 2  CONTROL yoked twins (devnet/trykeep.yoked): 19 draws x 24 policies, each draw with the same best-of-24 selection on
          the same clips; the selected twin of a draw is scored once on TEST the same way.
  step 3  PASS = grown > EVERY selected twin (rank test, p <= 0.05 with 19 draws) AND grown > the task's random net + trained
          head (SHD 0.697, GSC 0.736). Absolute refs printed: GRU BPTT SHD 0.8057, GSC 0.8871.
TEST is computed only in *_test units, after the selection of that arm is fixed in the log; it is never read by a selection.
Resumable like tryandkeep_check.py (one "DATA {json}" line per unit; recorded developments cached next to the log).
Order (coordinator 2026-12-28): GSC first; SHD second and only if cheap: random nets with the right population statistics
reach 0.82-0.85 there (above the GRU), so SHD cannot show that individual connections matter.
Usage: OMP_NUM_THREADS=1 python scripts/tryandkeep_speech.py --task gsc --steps 1,2,3 --log runs/trykeep/speech_gsc.log"""
import argparse
import dataclasses
import json
import os
import pickle
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tryandkeep_check as K  # noqa: E402
from evo_devo_net.devnet import game as G  # noqa: E402
from evo_devo_net.devnet import trykeep as TK  # noqa: E402
from evo_devo_net.devnet.policy import OFFER_ACC_B0  # noqa: E402
from evo_devo_net.tasks2 import seqcls as SQ  # noqa: E402
from evo_devo_net.tasks2 import shd as SH  # noqa: E402

DEV_SEED, SEL_SEED = 61021, 61022                         # neither is a TEST / ES seed
N_POL, SEL_FIT, SEL_VAL = 24, 600, 300                    # selection clips: the protocol of the seqcls ES fitness
BAR = {"shd": 0.697, "gsc": 0.736}
GRU = {"shd": 0.8057, "gsc": 0.8871}
CFG = G.Cfg(task="shd", H=16, W=16, T_d=4000, K=250, hidden=8, syn_head=1, in_vec=1, in_layout="group", in_C=5, in_cols=8,
            protect_io=1, offer=8, offer_tk=32, tk_every=32)


def cfg_of(task):
    return dataclasses.replace(CFG, task=task)


def theta(p, seed=4848, n1=None):
    """As tryandkeep_check.theta: weights N(0,1)/sqrt(fan_in) x scale (1 for p < n1, else 3), accept bias at its init."""
    sp, sc = G.spec_for(CFG), 1.0 if p < (N_POL // 2 if n1 is None else n1) else 3.0
    rng = np.random.default_rng([seed, p])
    th = np.concatenate([sc * rng.standard_normal(s).ravel() / np.sqrt(s[0]) if len(s) == 2 else np.zeros(s)
                         for s in sp.shapes])
    th[-2] = OFFER_ACC_B0
    return th, sp, sc


def grow(task, p, **kw):
    th, sp, _ = theta(p, **kw)
    c, M = cfg_of(task), SQ.module(task)
    net = G.Net(c, p)
    net.rec = []
    net.develop(th, sp, M.dev_stream(c.T_d, DEV_SEED), starts=TK.clip_starts(net, M))
    return net


def cost(net):
    k = net.cnt
    return dict(N=net.N, E=net.edges(), E_in=int((net.wu != 0).sum()), calls=k["calls"],
                learn_fwd_dev=(k["obs"] + k["pol"]) / k["fwd"], obs_fwd=k["obs"] / k["fwd"], pol_fwd=k["pol"] / k["fwd"],
                acc=k.get("offer_acc", 0), syn_ops=k["syn_ops"].tolist())


def score(net, task, test=False, blind=False):
    net.frozen_flag = True                                  # any write asserts
    M = SQ.module(task)
    q, _ = G.shd_query(net)
    f = (lambda U: q(U * 0.0)) if blind else q
    with np.errstate(divide="ignore", invalid="ignore"):    # blind: all features constant
        if test:
            e = SH.evaluate_ds(M, f, getattr(M, "GSC_SEED", SH.SHD_SEED), True)
            return dict(acc_test=e["acc_test"], acc_val_full=e["acc_val"])
        return dict(acc_val=SH.evaluate_ds(M, f, SEL_SEED, False, n_fit=SEL_FIT, n_val=SEL_VAL)["acc_val"])


# ------------------------------------------------------------------ informativeness
def info(log, task):
    rows = {}
    orig = TK.features, TK.offer_feats
    held = [True]

    def feats(net, i, ids, w, is_u):
        f, fl = orig[0](net, i, ids, w, is_u)
        n = int(TK._own_n(net, i))
        rows.setdefault(("held" if held[0] else "cand") + ("_in" if is_u else "_rec"), []).append(
            np.c_[f[:, 1:4], np.full(len(f), n)])
        return f, fl

    def offer(net, i, cands):
        held[0] = False
        r = orig[1](net, i, cands)
        held[0] = True
        return r
    TK.features, TK.offer_feats = feats, offer
    tot = {}
    try:
        for p in range(5):
            rows.clear()
            t0 = time.time()
            net = grow(task, p, seed=4242, n1=3)
            log.say(f"info {task} pol {p} scale {1 if p < 3 else 3} " + json.dumps(cost(net)) + f" {time.time() - t0:.1f}s")
            for k, v in sorted(rows.items()):
                tot.setdefault(k, []).append(np.vstack(v))
    finally:
        TK.features, TK.offer_feats = orig
    for k, v in sorted(tot.items()):
        for name, x in [(f"pol {p}", y) for p, y in enumerate(v)] + [("ALL", np.vstack(v))]:
            c, z = x[:, :3], x[:, :3] == 0
            nz = [c[~z[:, j], j] for j in range(3)]
            log.say(f"info {task} {k} {name}: n {len(x)} | all 3 exactly 0: {z.all(1).mean():.3f} (fewer than 2 own pairs yet: "
                    f"{(x[:, 3] < 2).mean():.3f}) | zero share per corr {' '.join(f'{q:.3f}' for q in z.mean(0))} | non-zero sd "
                    f"{' '.join(f'{q.std():.3f}' for q in nz)} median |c| {' '.join(f'{np.median(np.abs(q)):.3f}' for q in nz)} "
                    f"| 10/90% {' '.join(f'{np.quantile(q, .1):+.2f}/{np.quantile(q, .9):+.2f}' for q in nz)}")


# ------------------------------------------------------------------ steps 1-3
def rec_path(log, p):
    return f"{os.path.splitext(log.path)[0]}_rec{p}.pkl"


def pol_unit(log, task, p):
    net = grow(task, p)
    with open(rec_path(log, p) + ".tmp", "wb") as f:
        pickle.dump((net.cfg, net.rec), f)
    os.replace(rec_path(log, p) + ".tmp", rec_path(log, p))
    return dict(scale=theta(p)[2], **cost(net), **score(net, task))


def load_rec(log, task, p):
    if os.path.exists(rec_path(log, p)):
        with open(rec_path(log, p), "rb") as f:
            cfg, rec = pickle.load(f)
        if cfg == cfg_of(task):
            return rec
    return grow(task, p).rec


def best(s):
    return int(np.argmax([x["acc_val"] for x in s]))         # selection: val accuracy only


def step1(log, task):
    s = [log.unit(f"pol{p}", lambda: pol_unit(log, task, p)) for p in range(N_POL)]
    b = best(s)
    g = log.unit("grown_test", lambda: dict(p=b, **score(grow(task, b), task, True)))
    log.unit("grown_test_zeroed", lambda: dict(p=b, **score(grow(task, b), task, True, True)))
    q = [x["learn_fwd_dev"] for x in s]
    log.say(f"step1 {task} best policy {b} val {s[b]['acc_val']:.4f} TEST {g['acc_test']:.4f} | val each "
            f"{' '.join('%.3f' % x['acc_val'] for x in s)} | N {' '.join(str(x['N']) for x in s)} | learn/fwd_dev mean "
            f"{np.mean(q):.2f} max {max(q):.2f}")


def step2(log, task, draws):
    recs = {}

    def twin(d, p):
        if p not in recs:
            recs[p] = load_rec(log, task, p)
        return TK.yoked(cfg_of(task), p, recs[p], d)

    for d in range(draws):
        def one(p):
            net = twin(d, p)
            return dict(N=net.N, E=net.edges(), **net.yk, **score(net, task))
        s = [log.unit(f"CONTROL_twin_d{d}_p{p}", lambda: one(p)) for p in range(N_POL)]
        b = best(s)
        log.unit(f"CONTROL_twin_d{d}_test", lambda: dict(p=b, **score(twin(d, b), task, True)))


def step3(log, task, draws):
    need = ["grown_test", "grown_test_zeroed"] + [f"CONTROL_twin_d{d}_test" for d in range(draws)]
    assert all(k in log.d for k in need), "step 3 needs steps 1 and 2 finished"
    g, z, *t = [log.d[k]["acc_test"] for k in need]
    ok = (g > max(t), g > BAR[task])
    log.say(f"RESULT TRY-AND-KEEP {task} pre-check (random policies): grown TEST {g:.4f} | {draws} selected yoked twins mean "
            f"{np.mean(t):.4f} max {max(t):.4f} (above all: {ok[0]}) each {' '.join(f'{x:.4f}' for x in t)} | random net + trained "
            f"head {BAR[task]} (above: {ok[1]}) | zeroed input {z:.4f} | GRU BPTT {GRU[task]} -> "
            f"{'PASS' if all(ok) else 'FAIL'}" + ("" if draws >= 19 else f" (only {draws} draws: p <= {1 / (draws + 1):.2f})"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=TK.SPEECH)
    ap.add_argument("--steps", default="1,2,3", help="info,1,2,3")
    ap.add_argument("--draws", type=int, default=19, help="yoked draws (19 -> p <= 0.05; fewer must be declared)")
    ap.add_argument("--log", required=True)
    a = ap.parse_args()
    log, st = K.Log(a.log), a.steps.split(",")
    cfg = {k: v for k, v in cfg_of(a.task).dict().items() if v != getattr(G.Cfg(), k)}
    tag = json.dumps(dict(cfg, sel=[N_POL, SEL_FIT, SEL_VAL, DEV_SEED, SEL_SEED]))
    old = [x for x in open(a.log) if x.startswith("tryandkeep_speech")]
    assert not old or old[0].split(" cfg ")[1].strip() == tag, "log of another config"
    log.say(f"tryandkeep_speech steps {a.steps} draws {a.draws} P {G.spec_for(CFG).P} cfg {tag}")
    if "info" in st:
        info(log, a.task)
    if "1" in st:
        step1(log, a.task)
    if "2" in st:
        step2(log, a.task, a.draws)
    if "3" in st:
        step3(log, a.task, a.draws)


if __name__ == "__main__":
    main()
