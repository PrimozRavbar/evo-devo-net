"""Diagnosis, no learning, no score, no TEST: what one mutation does to the game (--game-gene 1 on the try-and-keep base) for several
--gg-sigma. 24 children (12 antithetic pairs) of one genome, made by the ES's own EliteGA.ask (idle numbers not perturbed, policy
sigma 0.05), each developed once on every task with the same seed. Logged per child: settings changed (categories and switches that
the game uses; the real-valued constants WMAX, DW, IN0 always move a little and are reported by their spread), learn/fwd_dev on the
worst task, ineligible = >= 2.0. The same noise directions are used for every sigma.
Usage: OMP_NUM_THREADS=1 python scripts/gene_mutation_check.py --log runs/trykeep/GENE_mutation.log"""
import argparse
import dataclasses
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tryandkeep_speech as S  # noqa: E402
from evo_devo_net.devnet import game as G  # noqa: E402
from evo_devo_net.devnet import gamegene as GG  # noqa: E402
from evo_devo_net.devnet import trykeep as TK  # noqa: E402
from evo_devo_net.genome.es import EliteGA, ep_seed  # noqa: E402
from evo_devo_net.tasks2 import seqcls as SQ  # noqa: E402

LIMIT, STREAM, PAIRS = 2.0, 66_000, 12


def child(gs, base, g, v0, seed):
    th, cfg, sp = gs.resolve(g, base)
    ratio, N = {}, {}
    for t in SQ.members(base.tasks):
        M, c = SQ.module(t), dataclasses.replace(cfg, task=t)
        net = G.Net(c, seed)
        net.develop(th, sp, M.dev_stream(c.T_d, G.data_seeds(seed)[0]), starts=TK.clip_starts(net, M))
        ratio[t], N[t] = S.cost(net)["learn_fwd_dev"], net.N
    v = GG.raw_decode(gs.q(g), gs.reg)
    u, u0 = GG._used(cfg, base), GG._used(GG.decode_vals(v0, base), base)
    ch = [x.name for x in gs.reg if x.kind in ("cat", "bin") and v[x.name] != v0[x.name]]
    ch = [n for n in ch if GG._used(GG.decode_vals({**v0, n: v[n]}, base), base) != u0]                    # used by the parent's game
    return dict(changed=ch, model=GG.model_of(cfg), ratio=ratio, N=N, game_changed=u != u0, reals={n: v[n] for n in ("WMAX", "DW", "IN0")})


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--log", required=True)
    p.add_argument("--start", default="runs/trykeep/gsc_best_theta.npy")
    p.add_argument("--tasks", default="shd,gsc")
    p.add_argument("--sigmas", default="0.05,0.1,0.2,0.3")
    a = p.parse_args()
    log = S.K.Log(a.log)
    log.say(f"gene_mutation_check start {a.start} tasks {a.tasks} sigmas {a.sigmas} children {2 * PAIRS} policy sigma 0.05 limit {LIMIT}")
    seed = ep_seed(STREAM, 0, 0)
    for on in (1, 0):
        base = dataclasses.replace(S.CFG, task="seqcls", tasks=a.tasks, sq_fit=S.SEL_FIT, sq_val=S.SEL_VAL, look=on, offer_range=on)
        gs = GG.GeneSpace(base)
        g0 = gs.lift(np.load(a.start))
        v0, name = GG.raw_decode(gs.q(g0), gs.reg), f"look {on} range {on}"
        r0 = log.unit(f"l{on}_start", lambda: child(gs, base, g0, v0, seed))
        log.say(f"START {name}: genome numbers {gs.P}, P of the start game {gs.p_active(g0)} | learn/fwd_dev {r0['ratio']} N {r0['N']}")
        for sg in map(float, a.sigmas.split(",")):
            kids = EliteGA(g0, gs.sigma_vec(0.05, sg), 1, 2 * PAIRS, STREAM, gs.active).ask(0)[1:]
            us = [log.unit(f"l{on}_s{sg:g}_c{j}", lambda: child(gs, base, g, v0, seed)) for j, g in enumerate(kids)]
            w = np.sort([max(u["ratio"].values()) for u in us])
            n = [len(u["changed"]) for u in us]
            cnt = {}
            for u in us:
                for x in u["changed"]:
                    cnt[x] = cnt.get(x, 0) + 1
            top = " ".join(f"{k}:{v}" for k, v in sorted(cnt.items(), key=lambda z: -z[1])[:8])
            log.say(f"RESULT {name} gg-sigma {sg:g}: settings changed per child mean {np.mean(n):.1f} min {min(n)} max {max(n)} | children with "
                    f"none {sum(x == 0 for x in n)}/{len(n)} | ineligible {sum(w >= LIMIT)}/{len(w)} | worst-task learn/fwd_dev min {w[0]:.2f} "
                    f"quartiles {np.quantile(w, .25):.2f} {np.median(w):.2f} {np.quantile(w, .75):.2f} max {w[-1]:.2f} | sd WMAX "
                    f"{np.std([u['reals']['WMAX'] for u in us]):.2f} DW {np.std([u['reals']['DW'] for u in us]):.3f} IN0 "
                    f"{np.std([u['reals']['IN0'] for u in us]):.3f} | most changed: {top or 'none'}")


if __name__ == "__main__":
    main()
