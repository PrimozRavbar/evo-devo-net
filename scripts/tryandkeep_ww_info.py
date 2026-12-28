"""Informativeness diagnostic of game TRY-AND-KEEP on Waterworld (closed loop; motor HNs are the only output). No learning,
no TEST, no verdict. 5 random policies (3 at init scale 1, 2 at scale 3; same generator as scripts/tryandkeep_speech.py info).
Per policy: size, cost, development episodes, motors reached from the input, frozen return with normal / zeroed input.
Then, for candidates and held synapses: share whose 3 correlations are all exactly 0 and why: 'silent source' = the channel /
source HN was constant over the pairs used, 'constant HN' = the source varied but the reading HN did not.
Last, on the input streams alone: share of channels that never change within P pairs taken every S steps.
Usage: OMP_NUM_THREADS=1 python scripts/tryandkeep_ww_info.py --log PATH"""
import argparse
import dataclasses
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tryandkeep_speech as S  # noqa: E402
from evo_devo_net.devnet import closed as C  # noqa: E402
from evo_devo_net.devnet import game as G  # noqa: E402
from evo_devo_net.devnet import trykeep as TK  # noqa: E402
from evo_devo_net.tasks2 import closedloop as CLP  # noqa: E402

DEV_SEED, VAL_SEED = 61031, 61032                          # neither is a TEST or ES seed
CFG = G.Cfg(task="waterworld", H=16, W=16, T_d=4000, K=250, hidden=8, syn_head=1, in_vec=1, in_layout="group", in_C=13,
            in_cols=4, n_seed_out=7, protect_io=1, offer=8, offer_tk=32, tk_every=32)      # I/O layout of ww_gg_screen


class Env:
    """Waterworld that keeps its input stream; blind = zeroed input."""
    def __init__(self, seed, blind=False):
        self.e, self.blind, self.U = CLP.make("waterworld", seed), blind, []

    def f(self, u):
        self.U.append(u)
        return u * 0.0 if self.blind else u

    def reset(self):
        return self.f(self.e.reset())

    def step(self, y):
        u, r, d = self.e.step(y)
        return self.f(u), r, d


def reached(net):
    """(motor HNs, how many of them have a path from an input synapse)."""
    m = C.motor_groups(net, 2)[0]
    on = (net.wu != 0).any(1) & net.alive
    for _ in range(net.cap):
        new = on | (net.alive & (np.r_[on, False][net.src]).any(1))
        if (new == on).all():
            break
        on = new
    return len(m), int(on[m].sum())


def varied(net, i, ids, is_u):
    """Does each source change over the pairs used with HN i (either pre row)?"""
    ring, t0 = (net.tk_u, net.tk_c0) if is_u else (net.tk_x, net.tk_h0)
    ni = int(TK._own_n(net, i))
    out = np.zeros(len(ids), bool)
    for q, j in enumerate(np.asarray(ids, np.int64)):
        n = min(ni, net.tk_n - t0[j])
        if n >= 2:
            X = ring[j, :2][:, (net.tk_n - 1 - np.arange(n)) % net.cfg.offer_tk]
            out[q] = (X.var(1) > TK.VAR0).any()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", required=True)
    ap.add_argument("--offer-tk", dest="tk", type=int, default=CFG.offer_tk, help="pairs P (one every tk_every steps)")
    a = ap.parse_args()
    log, CFG_ = S.K.Log(a.log), dataclasses.replace(CFG, offer_tk=a.tk)
    S.CFG = CFG_
    log.say(f"info config pairs {CFG_.offer_tk} every {CFG_.tk_every} steps")
    orig, held, rows, streams = (TK.features, TK.offer_feats), [True], {}, []

    def feats(net, i, ids, w, is_u):
        f, fl = orig[0](net, i, ids, w, is_u)
        rows.setdefault(("held" if held[0] else "candidate") + (" input" if is_u else " recurrent"), []).append(
            np.c_[f[:, 1:4], varied(net, i, ids, is_u), np.full(len(f), p)])
        return f, fl

    def offer(net, i, cands):
        held[0] = False
        r = orig[1](net, i, cands)
        held[0] = True
        return r
    for p in range(5):
        th, sp, sc = S.theta(p, seed=4242, n1=3)
        net, env, t0 = G.Net(CFG_, p), Env(DEV_SEED), time.time()
        TK.features, TK.offer_feats = feats, offer
        try:
            r = C.live(net, env, CFG.T_d, None, 2, th, sp)[0]
        finally:
            TK.features, TK.offer_feats = orig
        streams.append(np.array(env.U))
        k, net.frozen_flag = S.cost(net), True
        v = [C.live(net, Env(VAL_SEED, b), 0, 2, 2)[0] for b in (False, True)]
        m, n = reached(net)
        log.say(f"info pol {p} scale {sc:g} N {k['N']} E {k['E']} E_in {k['E_in']} learn/fwd_dev {k['learn_fwd_dev']:.3f} (obs "
                f"{k['obs_fwd']:.3f} pol {k['pol_fwd']:.3f}) | dev episodes {len(r)} x {CFG.T_d // len(r)} steps, returns "
                f"{' '.join(f'{x:.0f}' for x in r)} | motors {m}, reached from input {n} | frozen ret 2 eps {np.mean(v[0]):.1f}, "
                f"input zeroed {np.mean(v[1]):.1f} | {time.time() - t0:.1f}s")
    for key in sorted(rows):
        x = np.vstack(rows[key])
        z = (x[:, :3] == 0).all(1)
        nz = x[~z][:, :3]
        log.say(f"info {key}: n {len(x)} | all 3 exactly 0: {z.mean():.3f} (per policy "
                f"{' '.join(f'{z[x[:, 4] == p].mean():.2f}' for p in range(5))}) = silent source {(z & (x[:, 3] == 0)).mean():.3f} + "
                f"constant HN {(z & (x[:, 3] == 1)).mean():.3f} | rest: sd {' '.join(f'{q:.2f}' for q in nz.std(0))} median |c| "
                f"{' '.join(f'{q:.2f}' for q in np.median(np.abs(nz), 0))}")
    U = np.array([u[:CFG.T_d] for u in streams])
    kinds = {k: (30 * i, min(30 * i + 30, 182)) for i, k in enumerate(       # order of waterworld.encode
        ("obstacle", "wall", "food", "poison", "food_vel", "poison_vel", "hit"))}
    log.say("info stream: share of steps a channel is non-zero " + " ".join(
        f"{k} {(U[:, :, s:e] != 0).mean():.4f}" for k, (s, e) in kinds.items()))
    for P, st in ((32, 32), (64, 32), (128, 16)):
        w = P * st
        q = [(u[s:s + w:st].std(0) ** 2 <= TK.VAR0).mean() for u in U for s in range(0, len(u) - w + 1, 500)]
        log.say(f"info stream: channels that never change over {P} samples every {st} steps ({w} steps): {np.mean(q):.3f}")


if __name__ == "__main__":
    main()
