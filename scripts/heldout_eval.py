"""Held-out evaluation of a final checkpoint: the top parent (es.parents[0], declared before looking)
scored on 16 episode seeds never used in training (9_000_000 + k). Forward only, as in training episodes.
If the config has a training rule (syn_fail / hn_fail / dr / push), the rule-on and clean (rule off)
scores are printed side by side; --rule-off prints only the clean score.

The task (cmd) is taken from the config; each held-out seed has its own command schedule.
--cmd=N overrides it (CONTROL only, e.g. --cmd=2: replay a command-blind genome on the cmd task, 17 sensors).
The cripple task (cripple + dr) is taken from the config too: rule_on = cripple + dr on the 16 fresh seeds, clean =
standard cheetah (cripple 0, dr 0). --cripple=N / --dr=X override them (CONTROL replay of a genome trained without).

  python scripts/heldout_eval.py LOG CKPT.pkl [--rule-off] [--cmd=N] [--cripple=N] [--dr=X]"""
import json, pickle, sys
from multiprocessing import Pool
import numpy as np
from evo_devo_net.genome.episode import GameConfig, run_episode
MX = False

def work(job):
    cfg, th, s = job
    r = run_episode(th, cfg, s)
    return (r["score"], r["ret"], r["N"], r["axons"], r.get("n_hidden", 0), r.get("n_wired_s", 0), r.get("len_s", 0),
            r.get("n_policy", 0), r.get("act_Hemp", 0.0))

def line(tag, out):
    return (f"{tag} heldout16 score mean {out[:,0].mean():.1f} sd {out[:,0].std():.1f} min {out[:,0].min():.1f} "
            f"max {out[:,0].max():.1f} ret mean {out[:,1].mean():.1f} N mean {out[:,2].mean():.1f} axons mean {out[:,3].mean():.1f}"
            + (f" hidN mean {out[:,4].mean():.1f} N_policy mean {out[:,7].mean():.1f} wired_s mean {out[:,5].mean():.1f} "
               f"len mean {out[:,6].mean():.1f} actHemp mean {out[:,8].mean():.3f}" if MX else ""))

if __name__ == "__main__":
    args = [x for x in sys.argv[1:] if not x.startswith("--")]
    rule_off = "--rule-off" in sys.argv[1:]
    log, ckpt = args[0], args[1]
    conf = json.JSONDecoder().raw_decode(open(log).readline().split("config ", 1)[1])[0]
    fields = GameConfig().dict().keys()
    cfg = GameConfig(**{k: v for k, v in conf.items() if k in fields})
    MX = cfg.env == "minatar"                                              # minatar: same 16 fresh seeds, game from the config
    for key, typ in (("cmd", int), ("cripple", int), ("dr", float)):  # CONTROL overrides of the task
        over = [x for x in sys.argv[1:] if x.startswith(f"--{key}=")]
        if over:
            cfg = GameConfig(**{**cfg.dict(), key: typ(over[0].split("=")[1])})
            print(f"CONTROL: {key} overridden to {getattr(cfg, key)}")
    clean = GameConfig(**{**cfg.dict(), "syn_fail": 0.0, "hn_fail": 0.0, "dr": 0.0, "push": 0, "cripple": 0})
    has_rule = cfg.syn_fail > 0 or cfg.hn_fail > 0 or cfg.dr > 0 or cfg.push > 0 or cfg.cripple > 0
    es = pickle.load(open(ckpt, "rb"))["es"]
    seeds = [9_000_000 + k for k in range(16)]
    cfgs = ([] if rule_off or not has_rule else [("rule_on", cfg)]) + [("clean" if has_rule or rule_off else "", clean)]
    if MX and cfg.act_softmax > 0:                                         # same sampled-action rule as training, plus a greedy CONTROL
        cfgs.append(("CONTROL_greedy", GameConfig(**{**clean.dict(), "act_softmax": 0.0})))
    with Pool(4) as p:
        outs = [(tag, np.array(p.map(work, [(c, es.parents[0], s) for s in seeds]))) for tag, c in cfgs]
    task = (f" minatar {cfg.game}" if MX else "") + (f" cmd {cfg.cmd}" if cfg.cmd else "") + (f" cripple {cfg.cripple} dr {cfg.dr}" if cfg.cripple else "")
    print("  |  ".join(line(f"{ckpt}{task} {tag}".strip(), o) for tag, o in outs))
