"""Held-out evaluation of a final checkpoint: the top parent (es.parents[0], declared before looking)
scored on 16 episode seeds never used in training (9_000_000 + k). Forward only, as in training episodes."""
import json, pickle, sys
from multiprocessing import Pool
import numpy as np
from evo_devo_net.genome.episode import GameConfig, run_episode

def work(job):
    cfg, th, s = job
    r = run_episode(th, cfg, s)
    return r["score"], r["ret"], r["N"], r["axons"]

if __name__ == "__main__":
    log, ckpt = sys.argv[1], sys.argv[2]
    conf = json.JSONDecoder().raw_decode(open(log).readline().split("config ", 1)[1])[0]
    fields = GameConfig().dict().keys()
    cfg = GameConfig(**{k: v for k, v in conf.items() if k in fields})
    es = pickle.load(open(ckpt, "rb"))["es"]
    seeds = [9_000_000 + k for k in range(16)]
    with Pool(4) as p:
        out = np.array(p.map(work, [(cfg, es.parents[0], s) for s in seeds]))
    print(f"{ckpt} heldout16 score mean {out[:,0].mean():.1f} sd {out[:,0].std():.1f} min {out[:,0].min():.1f} "
          f"max {out[:,0].max():.1f} ret mean {out[:,1].mean():.1f} N mean {out[:,2].mean():.1f} axons mean {out[:,3].mean():.1f}")
