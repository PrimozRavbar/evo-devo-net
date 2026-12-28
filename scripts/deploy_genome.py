"""Evolve small, deploy big: grow a saved genome (unchanged) on another grid and score it with the
standard reported TEST (same call as train_devnet.py's final TEST: full ridge fit with alpha
search + refit, standard test split). Game flags come from the source run's config line (its log);
only --H --W --in-cols (and --T-d, --K, --wire-lam, --task if given) are overridden. --task forage
runs the genome unchanged on another task (input dimension follows the task: --in-vec input vectors
are sized to the new din; the policy never sees din). --fit-alpha is ignored (TEST
always uses the full fit).
Example: python scripts/deploy_genome.py --log runs/devnet/X_s0.log --H 64 --W 64 --in-cols 8"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from evo_devo_net.devnet import game as G  # noqa: E402


def load_config(log):
    with open(log) as fh:
        for line in fh:
            if line.startswith("config "):
                return json.loads(line[len("config "):])
    raise ValueError(f"no config line in {log}")


def load_theta(log, theta=""):
    """theta file if given, else <log>_theta.npy, else parents[0] of <log>_ckpt.npz."""
    if theta:
        return (np.load(theta)["parents"][0] if theta.endswith(".npz") else np.load(theta)), theta
    for path in (log.replace(".log", "_theta.npy"), log.replace(".log", "_ckpt.npz")):
        if os.path.exists(path):
            return load_theta(log, path)
    raise FileNotFoundError(f"no _theta.npy or _ckpt.npz next to {log}")


def deploy(log, theta="", **over):
    """Returns (cfg, spec, result dict, theta path). over: Cfg overrides (None = keep)."""
    conf = load_config(log)
    keys = G.Cfg().dict()
    if isinstance(conf.get("offer"), dict):                 # --offer is logged as its constants
        conf = {**conf, "offer": conf["offer"]["M"]}
    kw = {k: type(keys[k])(conf[k]) for k in keys if k in conf}
    kw.update({k: v for k, v in over.items() if v is not None})
    kw["fit_alpha"] = 0.0
    cfg = G.Cfg(**kw)
    spec = G.spec_for(cfg)
    th, path = load_theta(log, theta)
    if conf.get("game_gene"):                       # --game-gene genome: decode the game on this grid
        from evo_devo_net.devnet import gamegene as GGM
        th, cfg, spec = GGM.GeneSpace(cfg).resolve(th, cfg)
    assert th.shape == (spec.P,), f"theta has {th.shape}, spec P {spec.P}"
    if cfg.task == "shd":
        return cfg, spec, G.episode_shd(th, spec, cfg, 0, test=True), path
    if cfg.task == "seqcls":
        return cfg, spec, G.episode_seqcls(th, spec, cfg, 0, test=True), path
    from evo_devo_net.tasks2 import closedloop as CLP
    if CLP.is_closed(cfg.task):
        from evo_devo_net.devnet import closed as CL_GAME
        return cfg, spec, CL_GAME.episode_closed(th, spec, cfg, 0, test=True), path
    if cfg.task == "iclreg":
        r = G.episode_icl(th, spec, cfg, 0, test=True)
    elif cfg.task == "dyck":
        r = G.episode_dyck(th, spec, cfg, 0, test=True)
    elif cfg.task == "forage":
        r = G.episode_forage(th, spec, cfg, 0, test=True)
    elif cfg.task.startswith("pop"):
        r = G.episode_pop(th, spec, cfg, 0, test=True)
    elif cfg.task == "mg":
        r = G.episode_mg(th, spec, cfg, 0, test=True)
    else:
        r = G.episode(th, spec, cfg, 0, test=True, mc=True)
    return cfg, spec, r, path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--log", required=True, help="source run log (config line)")
    p.add_argument("--theta", default="", help="*_theta.npy or *_ckpt.npz (default: next to log)")
    p.add_argument("--H", type=int, default=None)
    p.add_argument("--W", type=int, default=None)
    p.add_argument("--in-cols", dest="in_cols", type=int, default=None)
    p.add_argument("--T-d", dest="T_d", type=int, default=None)
    p.add_argument("--K", type=int, default=None)
    p.add_argument("--wire-lam", dest="wire_lam", type=float, default=None,
                   help="--sel-stab source length constant (default: source run's)")
    p.add_argument("--task", default=None, help="score on another task (genome unchanged)")
    p.add_argument("--forage-mode", dest="forage_mode", default=None, help="forage: multi | poison")
    a = p.parse_args()
    t0 = time.time()
    cfg, spec, r, path = deploy(a.log, a.theta, H=a.H, W=a.W, in_cols=a.in_cols, T_d=a.T_d, K=a.K,
                            wire_lam=a.wire_lam, task=a.task,
                            forage_mode=a.forage_mode)
    head = (f"DEPLOY theta {path} | H {cfg.H} W {cfg.W} in_cols {cfg.in_cols} T_d {cfg.T_d} "
            f"K {cfg.K} task {cfg.task}{' ' + cfg.forage_mode if cfg.task == 'forage' else ''} | N {r['N']} E {r['E']} P {spec.P} N/P {r['N'] / spec.P:.2f}"
            f" T_d_decoded {cfg.T_d} nm_k {cfg.nm_k}")
    if cfg.task == "iclreg":
        res = (f"nmse_val {r['nmse_val']:.4f} nmse_test {r['nmse_test']:.4f} alpha {r['alpha']:.0e} "
               f"step0 nmse_test {r['step0_nmse_test']:.4f}")
    elif cfg.task == "seqcls":
        from evo_devo_net.tasks2 import seqcls as SQ
        res = " ".join(f"{t}: acc_test {r['acc_test_' + t]:.4f} acc_val {r['acc_val_' + t]:.4f} step0 "
                       f"{r['step0_acc_test_' + t]:.4f} N {r['N_' + t]}" for t in SQ.members(cfg.tasks))
        res += f" | mean norm test {r['acc_test']:.4f} (dev net + ridge only)"
    elif cfg.task.startswith("pop") or cfg.task in ("dyck", "shd"):
        res = (f"acc_val {r['acc_val']:.4f} acc_test {r['acc_test']:.4f} alpha {r['alpha']:.0e} "
               f"step0 acc_test {r['step0_acc_test']:.4f}")
    elif cfg.task == "forage":
        res = (f"score_val {r['score_val']:+.4f} score_test {r['score_test']:+.4f} (sd {r['score_test_sd']:.3f}) "
               f"r2_val {r['r2_val']:.4f} r2_cl_test {r['r2_cl_test']:.4f} alpha {r['alpha']:.0e} teacher_test "
               f"{r['teacher_test']:+.4f} blind_test {r['blind_test']:+.4f} step0 score_test "
               f"{r['step0_score_test']:+.4f} step0 r2_val {r['step0_r2_val']:.4f}")
    elif "ret_test" in r:                           # closed-loop tasks (devnet/closed.py)
        res = (f"ret_test {r['ret_test']:+.4f} (sd {r['ret_test_sd']:.3f}) dev_ret {r['dev_ret']:+.4f} "
               f"step0 ret_test {r['step0_ret_test']:+.4f} n_motor {r['n_motor']} lifelong {cfg.lifelong}")
    elif cfg.task == "mg":
        res = f"vpt_inst_val {r['vpt_inst_val']:.1f} vpt_inst_test {r['vpt_inst_test']:.1f}"
    else:
        res = f"nrmse_val {r['nrmse_val']:.4f} nrmse_test {r['nrmse_test']:.4f}"
    print(f"{head} | {res} | learn/fwd_dev {r['learn'] / r['fwd_dev']:.3f} readout/fwd "
          f"{r['readout'] / r['fwd']:.2f} | {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
