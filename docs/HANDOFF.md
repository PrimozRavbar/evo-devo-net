# HANDOFF — read fully before doing anything (written 2026-12-28)

Repo PrimozRavbar/evo-devo-net, work branch `dynamics-tasks` (push: `git push -q origin dynamics-tasks`).
Also read: `CLAUDE.md` (framework, non-negotiable), top of `docs/brief.md` (TASK SELECTION GATE), its tail (dated log).

## 1. The goal (USER, in plain words)
ES evolves ONE tiny shared policy (the genome, P ~ 300-1000 params) PLUS the rules of the game. Every hyper-neuron (HN)
runs that policy to grow a big net (N >> P) by division/death/wiring/synapse edits. The grown net must beat normal
training (backprop / PPO) ACROSS MANY STANDARD TASKS, or come close and then need only a very short, counted refinement,
while costing much less. "Dev is the key": minimize post-dev training (headline = dev net + linear/ridge readout or
fixed motor I/O, no backprop). "When large-N nets beat random and approach backprop while being much cheaper, that's
always a good lead." The best genome must produce great nets across tasks (fitness = mean over tasks).

## 2. USER directions you must follow (most recent wins)
- Standard benchmarks only. No niche/"hipster" tasks.
- TASK GATE: worth trying if PPO/backprop clearly learns it and/or our developed net clearly beats random nets.
  Drop if a random net already solves it. "If a random network beats backpropagation there's nothing to solve."
  CHECK THIS BEFORE BUILDING ANY TASK (cheap 10-15 min CONTROL gap check).
- Try MANY tasks; one genome across all of them. Include animal-exploration tasks (like the first food/poison task).
- EVOLVE THE GAME broadly: the game gene may change every rule inside the framework; create many preset options and let
  evolution pick. Don't talk about cost accounting as a game constraint. No built-in oscillator/multi-timescale presets
  ("a neuron can evolve oscillation, or a circuit can"). No super-sparse nets.
- Lifelong learning = a game-gene option (policy keeps editing during the task), chosen by evolution.
- Screens must be SHORT (~40 min, fixed kill points), parallel, small subsets.
- Work autonomously. NO questions to the user. Be brief, plain words, raw numbers with file paths.
  Never say something is running/checked unless you just verified it (uptime + pgrep + log tail).
- Show the exact command before launching a run. Say "failed" when it failed. Report every seed.
- Auditor (read-only agent) must PASS a game/flag change before its screen, and verify surprising results.

## 3. Infrastructure gotchas (these cost 15+ hours)
- The container RESTARTS without warning (several times; not OOM: peak 2.8 GB of 15 GB). All runs die.
  -> Every run must be resumable (`train_devnet.py` resumes from `<log>_ckpt.npz` by default; relaunch the SAME command).
  -> Keep a recurring check (e.g. hourly scheduled task into the session) that runs `uptime`, `pgrep -af train_devnet`,
     and relaunches dead runs. Don't rely on one-shot reminders.
- (2026-12-28) `bash scripts/keep_alive.sh` does all of this: restores packages/data, relaunches dead unfinished runs with
  the same command, commits + pushes logs/checkpoints, and repeats every 5 min while the container lives. EVERY new
  run must get a `job` line there (max 4 at once, the rest queue). An hourly scheduled task outside the container
  ("evo-devo-net hourly run check") wakes the session if the container died.
- 4 CPU cores, no GPU (never mention GPU). Use OMP_NUM_THREADS=1 per process; <= 4 processes total.
- `runs/` is gitignored: `git add -f` specific files only; never `git add -A -f runs/`; never stash/checkout under runs/.
- Proxy blocks many hosts (arxiv, CIFAR/UCI HAR/N-MNIST/DVS hosts). zenkelab.org (SHD) and storage.googleapis.com work.
- Commit trailers: `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>` and the session line. No PRs unless asked.

## 4. Code map
- `evo_devo_net/devnet/game.py` — the game (HN ops DIVIDE/WIRE/CUT/EDIT_SYN/SET_BIAS/SET_LEAK/DIE, gates, obs, cost counters `cnt`).
- `evo_devo_net/devnet/gamegene.py` — GAME GENE: genome = [policy | game genes], REGISTRY of ~92 genes (neuron model
  nm_k/activation, obs bank/projection, signals, birth placement, op enables, K/WIN/FI/R, model plain/mi/twocomp/offer,
  lifelong, protect_io, motor_temp ...). q0 must decode to the base game (assert).
- `evo_devo_net/devnet/closed.py`, `tasks2/closedloop.py`, `tasks2/waterworld.py` — closed-loop RL tasks (design C:
  motor HNs' states ARE the actions, reward -> global dopamine, no trained head).
- `evo_devo_net/tasks2/shd.py`, `gsc.py`, `seqcls.py` — sequence classification (dev net + ridge on [final, mean] states),
  multi-task `--task seqcls --tasks shd,gsc`, normalized fitness with REFS in seqcls.py.
- `train_devnet.py` — ES (EliteGA, antithetic pairs) driver; `scripts/deploy_genome.py` — redeploy a genome at larger N.
- CONTROL scripts: `scripts/shd_check.py`, `baselines/explore_gap.py`, `scripts/gapcheck_minatar.py`.

## 5. Tasks: gate results (CONTROL logs in runs/shd_ctl, runs/explore_gap, runs/gapcheck)
PASS (7): 
| task | random net | backprop/PPO | note |
|---|---|---|---|
| SHD (spiking digits, test acc) | ESN N256 0.617, N1024 0.697 | GRU H128 0.806 | |
| GSC v2 35 words (test acc) | ESN N256 0.601, N1024 0.736 | GRU H128 0.887 | |
| Waterworld (return) | random -148, zero-thrust +18.7, ESN+PPO head -25 | GRU PPO 60 min +145.6 | food/poison |
| MiniGrid FourRooms | random 0.040, ESN256+head 0.496 | GRU PPO 0.596 | sparse reward |
| MinAtar Breakout | random 0.40, ESN+head 5.4 | CNN PPO 8.76 | not wired yet |
| MinAtar Freeway | random 0.10, ESN+head 28.1 | CNN PPO 61.0 | not wired yet |
| Crafter (score %) | random 1.48, ESN+head 3.43 | GRU PPO 3.49 (15 min) | not wired yet |
FAIL: smnist/psmnist (random beats GRU), adding T200 (random solves), DoorKey-8x8 (PPO 0), MiniGrid Memory (PPO ~ random),
charlm (earlier, dev ~ random), ICL, POPGym, NARMA/MG/copy/parity, Cheetah/Humanoid (dropped by USER).

## 6. Results of the game-gene screens
- **SQGG_screen s0** (seqcls shd+gsc, warm start `runs/devnet/CLGRP_charlm_screen_s0_theta.npy`, 30 it):
  TEST (`runs/seqcls/SQGG_screen_s0.log`): SHD acc_test **0.8485** (N254, dev + ridge only; step0 0.584) > GRU 0.806 > ESN N1024 0.697.
  GSC 0.654 (weak). learn/fwd_dev 0.317. Auditor: COUNTS (no leakage; dev net has 4 state channels/HN -> compare to ESN N1024;
  recurrence ablation 0.79 -> 0.64). Evolved game picked twocomp + nm_k4. Genome: `runs/seqcls/SQGG_screen_s0_theta.npy`.
  ONE SEED ONLY — must be replicated (s1 + 4-seed full run).
- FourRooms game-gene screen: FAILED (TEST 0.00/0.02 vs random 0.049; sparse reward -> flat ES).
- Waterworld game-gene screen (`runs/closed/ww_gg_screen_s{0,1}.log`): in progress at handoff; best ~+25/+30 vs zero-thrust 18.7.

## 7. In flight at handoff (may be dead — check `uptime`, `pgrep -af train_devnet`; relaunch same command to resume)
- SQGG_screen_s1 (it 24/30). Command: see the `config` line / brief 2026-12-27 entries; same as s0 with `--seed 1`.
- ww_gg_screen s0 (it 39/40), s1 (it 21/40).
- deploy s0 at N1024: `OMP_NUM_THREADS=1 python scripts/deploy_genome.py --log runs/seqcls/SQGG_screen_s0.log --H 32 --W 32 --in-cols 32 --T-d 8000 >> runs/seqcls/SQGG_screen_s0_deploy1024.log`

Exact seqcls screen command (per seed s):
```
OMP_NUM_THREADS=1 nohup python train_devnet.py --task seqcls --tasks shd,gsc --sq-fit 600 --sq-val 300 --H 16 --W 16 --R 4 --FI 16 --K 100 --T-d 2000 --WIN 10 --in-cols 16 --IN0 0.5 --W-WIRE 1.0 --DW 0.5 --WMAX 2.0 --hidden 8 --syn-head 1 --syn-hidden 4 --gate 1 --gate-syn 1 --in-vec 1 --in-gate 1 --in-layout group --in-C 5 --game-gene 1 --init-theta runs/devnet/CLGRP_charlm_screen_s0_theta.npy --rs-init 0 --sigma 0.15 --pairs 4 --ga-mu 4 --eval-seeds 1 --iters 30 --workers 1 --seed $s --log runs/seqcls/SQGG_screen_s$s.log >> runs/seqcls/SQGG_screen_s$s.out 2>&1 &
```
Exact Waterworld screen command (per seed s):
```
OMP_NUM_THREADS=1 nohup python train_devnet.py --task waterworld --game-gene 1 --H 16 --W 16 --R 4 --FI 16 --in-cols 4 --IN0 0.5 --W-WIRE 1.0 --DW 0.5 --WMAX 2.0 --in-vec 1 --in-layout group --in-C 13 --syn-head 1 --syn-hidden 4 --gate 1 --gate-syn 1 --in-gate 1 --hidden 8 --K 100 --WIN 10 --n-seed-out 7 --T-d 2000 --n-val 2 --init-theta runs/devnet/CLGRP_charlm_screen_s0_theta.npy --rs-init 0 --pairs 4 --ga-mu 4 --sigma 0.05 --eval-seeds 2 --iters 40 --seed $s --workers 1 --log runs/closed/ww_gg_screen_s$s.log >> runs/closed/ww_gg_screen_s$s.out 2>&1 &
```

## 8. NEXT (in order)
1. Verify/relaunch in-flight runs; report SQGG s1 TEST and s0 N1024 deploy (raw lines + paths).
2. Build ONE cross-task fitness over all 7 passing tasks (mean normalized score (score-RAND)/(BP-RAND), refs fixed in
   a config from the CONTROL logs). Wire Breakout, Freeway, Crafter as closed-loop tasks like Waterworld.
   A half-built, UNREVIEWED attempt is in `docs/wip_xtask_unreviewed.patch` (not applied) — review or rebuild.
3. Audit -> short 2-seed screen starting from `runs/seqcls/SQGG_screen_s0_theta.npy` -> 4-seed full run if it passes.
4. Then a very short counted backprop/PPO refinement on top, reported separately from the dev-only headline.

## 9. Mistakes made before (don't repeat)
- Picked tasks without checking the gate (built smnist although psMNIST had already failed it).
- Misconfigured a backprop control (GRU head on final state only) and briefly called SHD a fail.
- Left runs unwatched across container restarts (15 h lost).
- Long jargon-heavy reports; asking the user questions; claims not backed by a fresh check.

## 10. New container: what is NOT carried over
- Running processes do not carry over. Relaunch from the committed checkpoints (`runs/seqcls/*_ckpt.npz`,
  `runs/closed/ww_gg_screen_s*_ckpt.npz`) with the commands in section 7; they resume.
- Genomes, checkpoints and logs are committed (force-added under runs/). `data/` is NOT (large, gitignored). Re-download:
  - SHD: `mkdir -p data/shd && cd data/shd && curl -LO https://zenkelab.org/datasets/shd_train.h5.gz && curl -LO https://zenkelab.org/datasets/shd_test.h5.gz` (md5 list was in data/shd/md5sums.txt; shd.py unzips on first use). zenkelab.org must be in the environment's allowed hosts (it was added to the Default environment).
  - GSC v2: download `https://storage.googleapis.com/download.tensorflow.org/data/speech_commands_v0.02.tar.gz` and extract to `data/gsc/raw`; `evo_devo_net/tasks2/gsc.py` builds the log-mel cache on first use.
  - charlm: data/charlm/tinyshakespeare.txt (from the karpathy char-rnn repo on raw.githubusercontent.com).
  - pip: minatar, crafter, pettingzoo[sisl], minigrid (used by the CONTROL scripts and closed-loop tasks).
