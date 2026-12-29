"""Start genome for the multi-task ES: wide random search, no learning, TEST not read, held-out tasks not used.
Game: try-and-keep, look and range on, 16x16. --pols random policies (half init scale 1, half scale 3), each grown on SEL fresh seeds per task;
order = mean over tasks of the policy's rank by mean raw score (ties averaged), nothing else. The first 8 are grown again on NEW fresh
seeds; the start is the one with the best mean rank there. Reported, not used to choose: which of them MOVE on each running task (mean return
>= +1 over 300 steps and above 0 = standing still / input-blind; one-sided t over seeds, limit 0.05 / 24: 8 policies x 3 tasks), N,
learn/fwd_dev. A policy at learn/fwd_dev >= 2.0 on any fresh development cannot be the start. Before ranking, a mean return within +/-1 is 0.
Usage: --log D/search_0.log --shard 0/2 (and 1/2), then --log D/search.log --final D/search_0.log,D/search_1.log --export D/start_theta.npy"""
import argparse
import dataclasses
import json
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import task_check as T  # noqa: E402
import tryandkeep_speech as S  # noqa: E402
from evo_devo_net.genome.es import centred_ranks  # noqa: E402
from tryandkeep_score import ttest  # noqa: E402

TASKS = ("cheetah_fb", "cheetah_fb_pos", "walker_fb", "gsc_g1", "gsc_g2")
SEL, NEW, TOP, MIN_GAIN, STREAM = 2, 10, 8, 1.0, {"sel": 67_101, "new": 67_102}          # streams used nowhere else
LIM, MAX_LEARN = 0.05 / 24, 2.0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--log", required=True)
    p.add_argument("--pols", type=int, default=300)
    p.add_argument("--shard", default="0/1")
    p.add_argument("--final", default="")
    p.add_argument("--export", default="")
    p.add_argument("--new", type=int, default=NEW)
    a = p.parse_args()
    S.CFG, S.N_POL = dataclasses.replace(S.CFG, look=1, offer_range=1), a.pols
    log = S.K.Log(a.log)

    def unit(kind, q, n):
        T.STREAM = STREAM[kind]
        th = T.random_policy(q)
        return log.unit(f"{kind}_p{q}", lambda: {t: [{k: v for k, v in T.play(th, t, k_).items() if k in ("raw", "ratio", "N")}
                                                     for k_ in range(n)] for t in TASKS})
    def mean(u):
        """Mean raw score per task; on a running task a mean return within +/- MIN_GAIN counts as 0 (jitter is not movement)."""
        m = [float(np.mean([x["raw"] for x in u[t]])) for t in TASKS]
        return [0.0 if not t.startswith("gsc") and abs(v) < MIN_GAIN else v for t, v in zip(TASKS, m)]

    order = lambda M: np.mean([centred_ranks(c) for c in np.array(M).T], 0)  # noqa: E731
    if not a.final:
        i, n = map(int, a.shard.split("/"))
        for q in range(i, a.pols, n):
            unit("sel", q, SEL)
        return log.say(f"DONE shard {a.shard}")
    got = {}
    for f in a.final.split(","):
        for line in open(f):
            if line.startswith("DATA"):
                d = json.loads(line[5:])
                got[int(d["key"].split("_p")[1])] = d
    assert sorted(got) == list(range(a.pols)), f"{len(got)} of {a.pols} policies"
    M = np.array([mean(got[q]) for q in range(a.pols)])
    r = order(M)
    top = np.argsort(-r, kind="stable")[:TOP]
    for j, t in enumerate(TASKS):
        c = np.array([[x["raw"] for x in got[q][t]] for q in range(a.pols)])
        log.say(f"{t}: median {np.median(M[:, j]):+.4f} best {np.sort(M[:, j])[::-1][:3].round(3).tolist()} | exactly 0 {(c == 0).mean():.2f} | "
                f"repeat rank corr {T.rank(c):+.2f}")
    U = [unit("new", int(q), a.new) for q in top]
    rn = order([mean(u) for u in U])
    for q, u, s in zip(top, U, rn):
        tx = []
        for t in TASKS:
            x = np.array([v["raw"] for v in u[t]])
            b, pv = ttest(x, np.zeros(len(x)))
            tx.append(f"{t} {x.mean():+.3f}" + ("" if t.startswith("gsc") else f" (p {pv:.4f}, moves: {b >= MIN_GAIN and pv <= LIM})"))
        log.say(f"  policy {q} rank {s:+.3f} | {' | '.join(tx)} | N {np.mean([v['N'] for t in TASKS for v in u[t]]):.0f} learn/fwd_dev max "
                f"{max(v['ratio'] for t in TASKS for v in u[t]):.2f}")
    cost = np.array([max(v["ratio"] for t in TASKS for v in u[t]) for u in U])
    assert (cost < MAX_LEARN).any(), "no policy under the cost limit"
    b = int(top[int(np.argmax(np.where(cost < MAX_LEARN, rn, -9.0)))])
    if a.export:
        np.save(a.export, T.random_policy(b))
    log.say(f"DONE start_search: start = policy {b}")


if __name__ == "__main__":
    main()
