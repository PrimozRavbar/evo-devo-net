"""CONTROL (pre-check A, batch 7 item 1; not the system: no learning, a replay): the top parent
(es.parents[0]) of each given checkpoint, config from its log, scored on 4 fresh episode seeds
(8_100_000 + k, never used in training or held-out) with syn_fail = 0 and syn_fail = q.
Same genome, same seeds, same growth; only the scoring-phase gate differs.
Rule: drop = 1 - mean(q) / mean(0) per genome; < 20% inert (drop item), > 90% too harsh (note).

  python scripts/precheck_b7i1.py 0.3 runs/genome_full_b5i1rs_s1.log checkpoints/genome_full_b5i1rs_s1.npz.pkl \
                                      runs/genome_full_b5i1rs_s3.log checkpoints/genome_full_b5i1rs_s3.npz.pkl"""
import json, pickle, sys
from multiprocessing import Pool
import numpy as np
from evo_devo_net.genome.episode import GameConfig, run_episode

SEEDS = [8_100_000 + k for k in range(4)]


def work(job):
    cfg, th, s = job
    r = run_episode(th, cfg, s)
    return r["score"], r["ret"], r["N"], r["axons"], r["n_ax_fail"], r["rule_fl"] / r["steps"]


if __name__ == "__main__":
    q = float(sys.argv[1])
    pairs = list(zip(sys.argv[2::2], sys.argv[3::2]))
    fields = GameConfig().dict().keys()
    with Pool(4) as p:
        for log, ckpt in pairs:
            conf = json.JSONDecoder().raw_decode(open(log).readline().split("config ", 1)[1])[0]
            cfg = GameConfig(**{k: v for k, v in conf.items() if k in fields})
            th = pickle.load(open(ckpt, "rb"))["es"].parents[0]
            res = {}
            for qq in (0.0, q):
                c = GameConfig(**{**cfg.dict(), "syn_fail": qq})
                res[qq] = np.array(p.map(work, [(c, th, s) for s in SEEDS]))
            m0, mq = res[0.0][:, 0].mean(), res[q][:, 0].mean()
            drop = 1 - mq / m0 if m0 > 0 else float("nan")
            verdict = "INERT (<20%)" if drop < 0.2 else ("TOO HARSH (>90%)" if drop > 0.9 else "OK")
            print(f"CONTROL replay {ckpt} q0 scores {np.round(res[0.0][:, 0], 1).tolist()} mean {m0:.1f} | "
                  f"q{q} scores {np.round(res[q][:, 0], 1).tolist()} mean {mq:.1f} | drop {drop:.3f} {verdict} | "
                  f"N {res[0.0][:, 2].mean():.0f} axons {res[0.0][:, 3].mean():.0f} silenced {res[q][:, 4].mean():.1f} "
                  f"rule_fl/step {res[q][:, 5].mean():.1f}", flush=True)
