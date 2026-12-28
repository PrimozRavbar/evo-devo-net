"""PRE-CHECK v2 of game TRY-AND-KEEP (docs/game_try_and_keep.md; no learning, does not gate the game).
  step 0  CONTROL calibration: a hand-wired ball tracker through the same scoring; it must PASS, its yoked twins must FAIL.
  step 1  24 random policies (12 at init scale 1, 12 at scale 3) grow a net (T_d 4000), 10 selection episodes each; the
          best one is re-scored on 60 fresh episodes, and again with the input zeroed.
  step 2  CONTROL yoked twins (devnet/trykeep.yoked): 10 draws x 24 policies, each draw with the same best-of-24
          selection on the same 10 episodes and the same 60 fresh episodes.
  step 3  PASS = grown >= 1.5 AND grown - mean(selected twins) > 2 se AND zeroed input <= grown / 2, with
          se = sqrt(var(grown episodes) / 60 + var(selected-twin means) / draws). The design does not define se; this
          is the se of the difference of means. It ignores that ONE net was selected: in step 0 (2026-12-28) 2 of 10 twins
          passed it when judged against the other 9 (0 of 10 with 2 sd of the twins; printed as a diagnostic).
Nets are frozen while scored (any write asserts). An episode is cut at EP_CAP steps (counted in the log).
Resumable: every finished unit is one "DATA {json}" line of the log; a rerun skips it. Recorded developments (needed by
the twins) are cached next to the log and regrown if missing (development is deterministic).
Usage: OMP_NUM_THREADS=1 python scripts/tryandkeep_check.py --steps 0,1,2,3 --log runs/tryandkeep/check_v2.log"""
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
from evo_devo_net.devnet import closed as C  # noqa: E402
from evo_devo_net.devnet import game as G  # noqa: E402
from evo_devo_net.devnet import trykeep as TK  # noqa: E402
from evo_devo_net.devnet.policy import OFFER_ACC_B0  # noqa: E402
from evo_devo_net.tasks2 import closedloop as CLP  # noqa: E402

DEV_SEED, SEL_SEED, FRESH_SEED = 61001, 61002, 61003     # env seeds; none is a TEST or ES seed
N_POL, N_SEL, N_FRESH, N_OUT, EP_CAP = 24, 10, 60, 6, 5000
BAR = 1.5
# hand-wired tracker (CONTROL): ball / trail weight of the input HNs of pixel rows 3-8, dead band. Started from the
# extrapolation formula in tracker(), then these 13 numbers were tuned by random search on env seed 77 (used nowhere else)
BALL = (3.15, 1.74, 4.24, 4.16, -2.48, -1.58)
TRAIL = (-4.91, -3.13, -2.59, -0.51, 1.70, -3.64)
DEAD = 0.0006
CFG = G.Cfg(task="breakout", H=16, W=16, T_d=4000, K=250, hidden=8, syn_head=1, in_vec=1, in_layout="group", in_C=4,
            in_cols=7, n_seed_out=6, protect_io=1, offer=8, offer_tk=32, tk_every=32)   # 16 x 7 cells >= 100 pixels


class Env:
    """Breakout with an optional zeroed input and the episode cap."""
    def __init__(self, seed, blind=False):
        self.e, self.blind, self.cut = CLP.make("breakout", seed), blind, 0

    def reset(self):
        self.k = 0
        return self.e.reset() * (not self.blind)

    def step(self, y):
        u, r, d = self.e.step(y)
        self.k += 1
        if self.k >= EP_CAP and not d:
            d, self.cut = True, self.cut + 1
        return u * (not self.blind), r, d


def score(net, seed, n, blind=False):
    net.frozen_flag = True
    env = Env(seed, blind)
    r, steps, _, _ = C.live(net, env, 0, n, N_OUT)
    return dict(ret=float(np.mean(r)), var=float(np.var(r, ddof=1)), n=n, steps=steps, cut=env.cut)


def theta(p):
    """Random policy p: every weight (offer head included) N(0,1)/sqrt(fan_in) x scale, biases 0, accept bias at its
    declared init OFFER_ACC_B0 (Spec.init would give all policies the same offer head)."""
    sp, sc = G.spec_for(CFG), 1.0 if p < N_POL // 2 else 3.0
    rng = np.random.default_rng([4848, p])
    th = np.concatenate([sc * rng.standard_normal(s).ravel() / np.sqrt(s[0]) if len(s) == 2 else np.zeros(s)
                         for s in sp.shapes])
    th[-2] = OFFER_ACC_B0
    return th, sp, sc


def grow(p):
    th, sp, _ = theta(p)
    net = G.Net(CFG, p)
    net.rec = []
    C.live(net, CLP.make("breakout", DEV_SEED), CFG.T_d, None, N_OUT, th, sp)
    return net


# ------------------------------------------------------------------ step 0: hand-wired ball tracker (CONTROL)
def tracker(yoke=None):
    """CONTROL, hand-wired, no policy; only HNs the game allows (same neuron, 16 in-slots, I/O layout): a full input region
    (7 x 16 HNs, one pixel each), 4 relay HNs, 16 motor HNs. A ball at col c with its trail at c - d is at (1 + h) c -
    h (c - d) in h steps: linear in ball / trail pixels, so an input HN of row r carries BALL[r] ball + TRAIL[r] trail,
    relays sum (col - 4) x input over rows 3-8, motor 'right' = relays - paddle col, 'left' = -that, 'noop' = a small
    bias (dead band). Weights are small so every tanh is ~linear. Written as one virtual offer call per HN whose
    candidates are all other HNs / its own mask channels. yoke = draw: that call's (accept, weight) pairs permuted
    over the same candidates (biases kept)."""
    c = dataclasses.replace(CFG, n_seed_hid=0)
    net = G.Net(c, 0)
    for y in range(c.H):
        for x in [*range(c.in_cols), c.W - 1]:
            if net.occ[y, x] < 0:
                net._new(y, x, 0)
    relay = [net._new(y, 11, 0) for y in (4, 6, 8, 10)]
    net.a[net.alive], net.wu[:] = 1.0, 0.0
    rng = np.random.default_rng([555, yoke or 0])
    A, px = np.flatnonzero(net.alive), {}
    for i in A[net.pos[A, 1] < c.in_cols]:
        px.setdefault(int(net._in_mask(i)[0]) // 4, int(i))   # pixel -> its first reader
    want = {}
    cells = [(r, x) for r in range(3, 9) for x in range(10) if x != 4]
    for q, (r, x) in enumerate(cells):
        want.setdefault(relay[q // 16], []).append((px[r * 10 + x], 0.3 * (x - 4)))
    for g, sgn in ((1, -1), (3, 1)):                          # actions 1 = left, 3 = right
        i = [j for j in A if net.pos[j, 1] == c.W - 1 and net.pos[j, 0] % N_OUT == g][0]
        want[i] = [(h, float(sgn)) for h in relay] + [(px[90 + x], -sgn * 0.3 * (x - 4)) for x in range(10) if x != 4]
    for i in A:
        w = np.zeros(net.cap)
        for j, v in want.get(i, []):
            w[j] = v
        js = A[A != i]
        ch = net._in_mask(i)
        r = ch[0] // 40 if len(ch) else 0                     # pixel row; channels paddle, ball, trail, brick
        wr = w[js]
        ball, trail = (BALL[r - 3], TRAIL[r - 3]) if 3 <= r <= 8 else (0.0, 0.0)
        wi = 0.01 * np.array([float(r == 9), ball, trail, 0.0])[:len(ch)]
        if yoke is not None:
            wr, wi = rng.permutation(wr), rng.permutation(wi)
        w0 = np.r_[wr, wi]
        off = (np.r_[np.zeros(len(js), int), np.ones(len(ch), int)], np.r_[js, ch], w0 != 0, w0)
        net.apply_op(int(i), 0, 0, 0.0, 0.0, 1, offer=off)
    noop = A[(net.pos[A, 1] == c.W - 1) & (net.pos[A, 0] % N_OUT == 0)]
    net.b[noop] = DEAD
    return net


# ------------------------------------------------------------------ log, steps, verdict
class Log:
    def __init__(self, path):
        self.path, self.d = path, {}
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        if os.path.exists(path):
            for x in open(path):
                if x.startswith("DATA ") and x.endswith("}\n"):
                    v = json.loads(x[5:])
                    self.d[v["key"]] = v
        self.fh = open(path, "a")

    def say(self, s):
        print(s, flush=True)
        self.fh.write(s + "\n")
        self.fh.flush()

    def unit(self, key, fn):
        if key not in self.d:
            t0 = time.time()
            v = fn()
            self.d[key] = dict(key=key, **v, sec=round(time.time() - t0, 2))
            self.say("DATA " + json.dumps(self.d[key]))
        return self.d[key]


def verdict(log, name, g, z, tw):
    t = np.array([x["ret"] for x in tw])
    se = float(np.sqrt(g["var"] / g["n"] + t.var(ddof=1) / len(t)))
    ok = (g["ret"] >= BAR, g["ret"] - t.mean() > 2 * se, z["ret"] <= g["ret"] / 2)
    log.say(f"RESULT {name}: grown {g['ret']:.3f} (>= {BAR}: {ok[0]}) | selected twins mean {t.mean():.3f} each "
            f"{' '.join(f'{x:.2f}' for x in t)}, diff {g['ret'] - t.mean():.3f} vs 2 se {2 * se:.3f}: {ok[1]} | zeroed input "
            f"{z['ret']:.3f} (<= half: {ok[2]}) | episodes cut {g['cut']} -> {'PASS' if all(ok) else 'FAIL'}"
            f" | diagnostic, not the rule: diff vs 2 sd of the selected twins {2 * t.std(ddof=1):.3f}, above their max "
            f"{g['ret'] > t.max()}")
    return all(ok)


def step0(log, draws):
    net = tracker()
    g = log.unit("CONTROL_cal_grown", lambda: score(net, FRESH_SEED, N_FRESH))
    z = log.unit("CONTROL_cal_zeroed", lambda: score(net, FRESH_SEED, N_FRESH, True))
    fr, zr = [], []
    for d in range(draws):
        s = [log.unit(f"CONTROL_cal_twin_d{d}_p{p}", lambda: score(tracker(1000 * d + p), SEL_SEED, N_SEL))["ret"]
             for p in range(N_POL)]
        b = int(np.argmax(s))
        fr.append(log.unit(f"CONTROL_cal_twin_d{d}_best", lambda: dict(p=b, **score(tracker(1000 * d + b), FRESH_SEED, N_FRESH))))
        zr.append(log.unit(f"CONTROL_cal_twin_d{d}_best_zeroed",
                           lambda: score(tracker(1000 * d + b), FRESH_SEED, N_FRESH, True)))
    a = verdict(log, "CONTROL calibration tracker", g, z, fr)
    k = 0                                                   # each selected twin judged as if it were the grown net
    for d in range(draws):
        k += verdict(log, f"CONTROL calibration twin {d} as grown", fr[d], zr[d], fr[:d] + fr[d + 1:])
    log.say(f"RESULT CONTROL calibration: tracker {'PASS' if a else 'FAIL'}, twins passing {k}/{draws} -> "
            f"{'OK' if a and not k else 'failed'}")


def rec_path(log, p):
    return f"{os.path.splitext(log.path)[0]}_rec{p}.pkl"


def pol_unit(log, p):
    net = grow(p)
    k = net.cnt
    with open(rec_path(log, p) + ".tmp", "wb") as f:
        pickle.dump((CFG, net.rec), f)
    os.replace(rec_path(log, p) + ".tmp", rec_path(log, p))
    out = dict(scale=theta(p)[2], N=net.N, E=net.edges(), E_in=int((net.wu != 0).sum()),
               n_motor=len(C.motor_groups(net, N_OUT)[0]), calls=k["calls"], learn_fwd_dev=(k["obs"] + k["pol"]) / k["fwd"],
               obs_fwd=k["obs"] / k["fwd"], pol_fwd=k["pol"] / k["fwd"], cands=k["offer_cands"], acc=k["offer_acc"],
               syn_ops=k["syn_ops"].tolist())
    return dict(**out, **score(net, SEL_SEED, N_SEL))


def load_rec(log, p):
    if os.path.exists(rec_path(log, p)):
        with open(rec_path(log, p), "rb") as f:
            cfg, rec = pickle.load(f)
        if cfg == CFG:
            return rec
    return grow(p).rec


def step1(log):
    s = [log.unit(f"pol{p}", lambda: pol_unit(log, p)) for p in range(N_POL)]
    b = int(np.argmax([x["ret"] for x in s]))
    g = log.unit("grown_best", lambda: dict(p=b, **score(grow(b), FRESH_SEED, N_FRESH)))
    log.unit("grown_best_zeroed", lambda: dict(p=b, **score(grow(b), FRESH_SEED, N_FRESH, True)))
    q = [x["learn_fwd_dev"] for x in s]
    log.say(f"step1 best policy {b} sel {s[b]['ret']:.2f} fresh {g['ret']:.3f} | N {' '.join(str(x['N']) for x in s)} | "
            f"learn/fwd_dev mean {np.mean(q):.2f} max {max(q):.2f}")


def step2(log, draws):
    recs = {}

    def twin(d, p):
        if p not in recs:
            recs[p] = load_rec(log, p)
        return TK.yoked(CFG, p, recs[p], d)

    for d in range(draws):
        def one(p):
            net = twin(d, p)
            return dict(N=net.N, E=net.edges(), **net.yk, **score(net, SEL_SEED, N_SEL))
        s = [log.unit(f"CONTROL_twin_d{d}_p{p}", lambda: one(p))["ret"] for p in range(N_POL)]
        b = int(np.argmax(s))
        log.unit(f"CONTROL_twin_d{d}_best", lambda: dict(p=b, **score(twin(d, b), FRESH_SEED, N_FRESH)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", default="0,1,2,3")
    ap.add_argument("--draws", type=int, default=10, help="yoked draws (spec: 10; fewer must be declared)")
    ap.add_argument("--log", required=True)
    a = ap.parse_args()
    log, st = Log(a.log), a.steps.split(",")
    cfg = {k: v for k, v in CFG.dict().items() if v != getattr(G.Cfg(), k)}
    head = f"tryandkeep_check v2 steps {a.steps} draws {a.draws} P {G.spec_for(CFG).P} cfg {json.dumps(cfg)}"
    old = [x for x in open(a.log) if x.startswith("tryandkeep_check")]
    assert not old or old[0].split(" cfg ")[1].strip() == json.dumps(cfg), "log of another config"
    log.say(head)
    if "0" in st:
        step0(log, a.draws)
    if "1" in st:
        step1(log)
    if "2" in st:
        step2(log, a.draws)
    if "3" in st:
        need = ["grown_best", "grown_best_zeroed"] + [f"CONTROL_twin_d{d}_best" for d in range(a.draws)]
        assert all(k in log.d for k in need), "step 3 needs steps 1 and 2 finished"
        verdict(log, f"TRY-AND-KEEP pre-check (random policies, {a.draws} yoked draws)", log.d[need[0]], log.d[need[1]],
                [log.d[k] for k in need[2:]])


if __name__ == "__main__":
    main()
