"""Train hyper-neuron agents with MAPPO.

Example:
    python train.py --task xor --iterations 200 --alpha 0.5
"""
from __future__ import annotations

import argparse
import csv
import json
import os

import torch

from evo_devo_net import MAPPO, Config, get_device


def parse() -> Config:
    cfg = Config()
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default=cfg.env.task)
    ap.add_argument("--alpha", type=float, default=cfg.env.alpha)
    ap.add_argument("--iterations", type=int, default=cfg.ppo.iterations)
    ap.add_argument("--n-envs", type=int, default=cfg.ppo.n_envs)
    ap.add_argument("--growth-steps", type=int, default=cfg.env.growth_steps)
    ap.add_argument("--prop-steps", type=int, default=cfg.env.prop_steps)
    ap.add_argument("--wire-cost", type=float, default=cfg.env.wire_cost)
    ap.add_argument("--n-agents", type=int, default=cfg.env.n_agents)
    ap.add_argument("--role-placement", default=cfg.env.role_placement)
    ap.add_argument("--lr", type=float, default=cfg.ppo.lr)
    ap.add_argument("--entropy-coef", type=float, default=cfg.ppo.entropy_coef)
    ap.add_argument("--signal-dim", type=int, default=cfg.model.signal_dim)
    ap.add_argument("--signal-rounds", type=int, default=cfg.model.signal_rounds)
    ap.add_argument("--n-markers", type=int, default=cfg.env.n_markers)
    ap.add_argument("--learn-steps", type=int, default=cfg.env.learn_steps)
    ap.add_argument("--learn-lr", type=float, default=cfg.env.learn_lr)
    ap.add_argument("--w-max", type=float, default=cfg.env.w_max, help="largest |weight| and |bias|")
    ap.add_argument("--sensor-mode", default=cfg.env.sensor_mode, help="forage: local | weber | absolute")
    ap.add_argument("--local-phasic", type=int, default=cfg.env.local_phasic,
                    help="forage, local sensors: how many of the 5 adapt (report change)")
    ap.add_argument("--motor-frame", default=cfg.env.motor_frame, help="forage: ego | world")
    ap.add_argument("--forage-steps", type=int, default=cfg.env.forage_steps)
    ap.add_argument("--allow-move", action="store_true")
    ap.add_argument("--move-step", type=float, default=cfg.env.move_step)
    ap.add_argument("--sparse-D", action="store_true", help="exact learned D_i only at episode end (faster)")
    ap.add_argument("--agent-subsample", type=int, default=cfg.ppo.agent_subsample)
    ap.add_argument("--gru", action="store_true", help="2-layer MLP + GRU(512) trunk")
    ap.add_argument("--seed", type=int, default=cfg.seed)
    ap.add_argument("--cuda", action="store_true", help="use CUDA if available (default: CPU)")
    ap.add_argument("--threads", type=int, default=0, help="torch CPU threads (0 = default)")
    ap.add_argument("--log-every", type=int, default=cfg.log_every)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--init-from", default=None, help="model.pt to start from (works across agent counts)")
    a = ap.parse_args()
    cfg.env.task, cfg.env.alpha = a.task, a.alpha
    cfg.env.growth_steps, cfg.env.prop_steps = a.growth_steps, a.prop_steps
    cfg.env.wire_cost, cfg.env.n_agents, cfg.env.role_placement = a.wire_cost, a.n_agents, a.role_placement
    cfg.ppo.iterations, cfg.ppo.n_envs, cfg.ppo.lr = a.iterations, a.n_envs, a.lr
    cfg.ppo.entropy_coef = a.entropy_coef
    cfg.model.signal_dim, cfg.model.signal_rounds = a.signal_dim, a.signal_rounds
    cfg.env.n_markers = a.n_markers
    cfg.env.learn_steps, cfg.env.learn_lr = a.learn_steps, a.learn_lr
    cfg.env.w_max, cfg.env.sensor_mode, cfg.env.local_phasic = a.w_max, a.sensor_mode, a.local_phasic
    cfg.env.motor_frame, cfg.env.forage_steps = a.motor_frame, a.forage_steps
    cfg.env.allow_move, cfg.env.move_step = a.allow_move, a.move_step
    cfg.env.dense_D = not a.sparse_D
    cfg.ppo.agent_subsample = a.agent_subsample
    cfg.model.use_gru = a.gru
    cfg.seed, cfg.use_cuda, cfg.log_every = a.seed, a.cuda, a.log_every
    cfg.out_dir = a.out_dir or f"runs/{a.task}_a{a.alpha}_s{a.seed}"
    if a.threads:
        torch.set_num_threads(a.threads)
    cfg.init_from = a.init_from
    return cfg


def main():
    cfg = parse()
    torch.manual_seed(cfg.seed)
    device = get_device(cfg.use_cuda)
    os.makedirs(cfg.out_dir, exist_ok=True)
    with open(os.path.join(cfg.out_dir, "config.json"), "w") as f:
        json.dump(cfg.to_dict(), f, indent=2)
    print(f"device={device}  out={cfg.out_dir}")

    algo = MAPPO(cfg, device)
    if cfg.init_from:
        algo.model.load_state_dict(torch.load(cfg.init_from, map_location=device)["model"])
        print("loaded", cfg.init_from)
    log_path = os.path.join(cfg.out_dir, "log.csv")
    fields = None
    f = open(log_path, "w", newline="")

    recent, best = [], [float("-inf")]

    def cb(rec):
        nonlocal fields
        row = {k: v for k, v in rec.items() if k != "ops"}
        row["ops"] = "/".join(f"{x:.2f}" for x in rec["ops"])  # set_w/set_b/prune/noop/move
        if fields is None:
            fields = list(row)
            w = csv.DictWriter(f, fields)
            w.writeheader()
        csv.DictWriter(f, fields).writerow(row)
        f.flush()
        recent.append(rec["G"])
        if rec["iter"] % 50 == 0:                    # checkpoints: latest and best (mean G of last 20)
            ck = {"model": algo.model.state_dict(), "config": cfg.to_dict(), "iter": rec["iter"]}
            torch.save(ck, os.path.join(cfg.out_dir, "model.pt"))
            g = sum(recent[-20:]) / len(recent[-20:])
            if g > best[0]:
                best[0] = g
                torch.save(ck, os.path.join(cfg.out_dir, "model_best.pt"))
        if rec["iter"] % cfg.log_every == 0 or rec["iter"] == 1:
            print(f"it {rec['iter']:4d}  G {rec['G']:+.3f}  score {rec['score']:+.3f}  acc {rec['acc']:.3f}  "
                  f"solved {rec['solved']:.2f}  cost {rec['cost']:.3f}  conns {rec['conns']:5.1f}  "
                  f"ent {rec['entropy']:.2f}  ops {row['ops']}  "
                  f"t {rec['t_rollout']:.2f}+{rec['t_update']:.2f}s", flush=True)

    algo.train(callback=cb)
    f.close()
    torch.save({"model": algo.model.state_dict(), "config": cfg.to_dict()}, os.path.join(cfg.out_dir, "model.pt"))
    print("saved", cfg.out_dir)


if __name__ == "__main__":
    main()
