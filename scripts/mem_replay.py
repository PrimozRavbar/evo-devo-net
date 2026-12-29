"""Replay the iteration an ES run died in, every (genome, member) in its own process with a memory limit: prints N, time, peak memory or
the place where the memory ran out. Usage: mem_replay.py <log without .log (else keep_alive.sh takes this for the run)> <limit GB> <workers>. Diagnosis only, writes nothing."""
import json, resource, sys, time, traceback  # noqa: E401
from multiprocessing import Pool

import numpy as np
sys.path.insert(0, ".")
import train_devnet as T  # noqa: E402
from evo_devo_net.devnet import game as G, gamegene as GGM, xtask as XTG  # noqa: E402

log, gb, nw = sys.argv[1] + ".log", float(sys.argv[2]), int(sys.argv[3])
raw = next(json.loads(x[7:]) for x in open(log) if x.startswith("config {"))
raw["offer"] = 8                                          # the log line overwrites the flag with a description
cfg = G.Cfg(**{k: tuple(v) if isinstance(v, list) else v for k, v in raw.items() if k in G.Cfg.__dataclass_fields__})


def one(j):
    c, t, th, s = j
    resource.setrlimit(resource.RLIMIT_AS, (int(gb * 2 ** 30),) * 2)
    t0 = time.time()
    try:
        o = T._work((th, s, False, 0, t))[0][2]
        msg = f"N {o['N']} E {o['E']}"
    except MemoryError as e:
        tb = [f"{f.filename.split('/')[-1]}:{f.lineno} {f.name}" for f in traceback.extract_tb(e.__traceback__)]
        msg = f"OUT OF MEMORY {e} | " + " < ".join(tb[::-1][:5])
    print(f"cand {c} {t} {msg} | {time.time() - t0:.0f}s peak {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20:.1f} GB", flush=True)


if __name__ == "__main__":
    z = np.load(log.replace(".log", "_ckpt.npz"))
    it, seed = int(z["it"]) + 1, int(log.split("_s")[-1][:-4])
    gg = GGM.GeneSpace(cfg)
    es = T.EliteGA(z["parents"][0], gg.sigma_vec(0.05, 0.2), 4, 8, seed, gg.active)
    es.parents = [x.copy() for x in z["parents"]]
    s = T.ep_seed(seed, it, 1000)
    jobs = [(c, t, th, s) for c, th in enumerate(es.ask(it)) for t in cfg.xtasks.split(",")]
    print("it", it, "jobs", len(jobs), flush=True)
    with Pool(nw, T._init, ([cfg], None, 1), maxtasksperchild=1) as p:
        p.map(one, jobs, chunksize=1)
