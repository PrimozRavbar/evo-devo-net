"""Scores one ES_C run by the RULE in docs/game_candidates_evolve.md. argv: <run path without .log> <workers>. Resumable: one JSON line per
development in <run>_score.jsonl; a finished job is never repeated.
1. choice: the 4 parents of the last iteration, CH fresh developments x every member, validation scores only -> best mean rank.
2. test: that parent and the start genome on 10 other fresh developments per member (same seeds for both), TEST scores.
DECLARED: in step 2 the development input stream is the fixed TEST one; the 10 developments differ in the game's random draws only, so
their sd leaves out stream variation. --partial (earlier parents) is for trying the script, never reported."""
import dataclasses, glob, json, os, re, sys
from concurrent.futures import ProcessPoolExecutor, as_completed
sys.path[:0] = ['.', 'tests']
import numpy as np
from evo_devo_net.devnet import game as G, gamegene as GG, reach as RG, xtask as XE
from evo_devo_net.genome.es import centred_ranks
from test_cands_evolve import BASE
RUN, W = sys.argv[1], int(sys.argv[2])
TS = "l96_40_8 l96_40_10 l96_20_8 gsc_g1 gsc_g2".split()
CH, TE = [7_300_001 + i for i in range(4)], [7_400_001 + i for i in range(10)]
START = "runs/l96/F_s0_mid_theta.npy"
base = dataclasses.replace(BASE, H=64, W=64, T_d=8000, in_cols=32, cell_k=1, sq_fit=600, sq_val=300, task="xtask", xtasks=",".join(TS), xt_rank=1)


def check_cfg():
    cf = json.loads(next(l for l in open(RUN + ".log") if l.startswith("config "))[7:])
    bad = {k: (v, cf[k]) for k, v in base.dict().items() if k in cf and not isinstance(cf[k], dict) and cf[k] != (list(v) if isinstance(v, tuple) else v)}
    assert not bad, bad


def work(j):
    who, th, t, s, test = j
    gs = GG.GeneSpace(base)
    p, c, sp = gs.resolve(th, base)
    raw, _, o, rt, s0 = XE.member_episode(p, sp, c, t, s, test)
    return dict(who=who, t=t, s=s, val=float(raw), test=None if rt is None else float(rt), step0=None if s0 is None else float(s0), N=int(o["N"]),
                E=int(o["E"]), ld=float(o["learn"] / o.get("fwd_plain", o["fwd_dev"])), fwd_dev=float(o["fwd_dev"]), learn=float(o["learn"]),
                readout=float(o["readout"]), scored=float(o.get("clip_fwd", o.get("fwd_score", 0))), fwd_plain=float(o.get("fwd_plain", o["fwd_dev"])),
                P=int(sp.P), P_all=gs.p_active(th)["total"], reach=o.get("reach"), game=GG.short(c))


def main():
    check_cfg()
    its = glob.glob(RUN + "_parents/it*.npy")
    last = max(its, key=lambda p: int(re.findall(r"it(\d+)", p)[0]))
    assert last.endswith("it39.npy") or "--partial" in sys.argv, last
    ps, out = np.load(last), RUN + "_score.jsonl"
    done = {(r["who"], r["t"], r["s"]): r for r in map(json.loads, open(out))} if os.path.exists(out) else {}

    def play(jobs):
        jobs = [j for j in jobs if (j[0], j[2], j[3]) not in done]
        with ProcessPoolExecutor(W) as ex, open(out, "a") as f:
            for x in as_completed([ex.submit(work, j) for j in jobs]):
                r = x.result()
                done[r["who"], r["t"], r["s"]] = r
                f.write(json.dumps(r) + "\n"); f.flush()
    play([(f"p{i}", p, t, s, False) for s in CH for t in TS for i, p in enumerate(ps)])
    rk = np.mean([centred_ranks(np.array([done[f"p{i}", t, s]["val"] for i in range(len(ps))])) for s in CH for t in TS], 0)
    b = int(np.argmax(rk))
    say = lambda *a: print(*a, flush=True)
    say(last, "mean rank of the parents", np.round(rk, 3), "final = parent", b)
    play([(w, th, t, s, True) for s in TE for t in TS for w, th in (("final", ps[b]), ("start", GG.load_genome(START, GG.GeneSpace(base))))])
    for t in TS:
        for w in ("final", "start"):
            R = [done[w, t, s] for s in TE]
            m = lambda k: np.mean([r[k] for r in R])
            say(f"{t} {w} TEST {m('test'):.3f} sd {np.std([r['test'] for r in R], ddof=1):.3f} step0 {m('step0'):.3f} | N {m('N'):.0f} E {m('E'):.0f} P {R[0]['P']} N/P {m('N') / R[0]['P']:.1f} "
                f"P+game genes {R[0]['P_all']} N/that {m('N') / R[0]['P_all']:.1f} learn/fwd_dev {m('ld'):.2f} max {max(r['ld'] for r in R):.2f} ops dev {m('fwd_dev') + m('learn'):.3g} scored forward {m('scored'):.3g} readout {m('readout'):.3g}"
                + (" OVER THE COST LIMIT" if max(r["ld"] for r in R) >= 2 else "") + (RG.log_str([r["reach"] for r in R]) if R[0]["reach"] else ""))
    for w in ("final", "start"):
        say(f"game {w}:", done[w, TS[0], TE[0]]["game"])
    say("ES cost of the run:", re.findall(r"cum ES flops [^|]*", open(RUN + ".log").read())[-1].strip())
    d = {t: np.mean([done["final", t, s]["test"] - done["start", t, s]["test"] for s in TE]) for t in TS}
    l, g = np.mean([d[t] for t in TS[:3]]), np.mean([d[t] for t in TS[3:]])
    say(f"RESULT final - start: L96 mean {l:+.3f} speech mean {g:+.4f} -> " + ("PASS (this seed)" if l > 0 and g >= 0 else "FAIL (this seed)"))


if __name__ == "__main__":
    main()
