# evo-devo-net

Hyper-neuron agents grow a neural network together. Each of the 32 agents is one node of a
network that must solve a task. All agents share one actor-critic network and are trained with
**MAPPO** under a mixed cooperative/competitive reward:

    r_i = α·G + (1−α)·D_i
    G   = task score − c·Σ|w|·distance        (global objective, wiring economy)
    D_i = G − G(network without agent i)      (difference reward: agent i's own contribution)

Over 16 growth steps every agent can create or re-weight an axon to another agent, set its own
bias, prune an axon, or do nothing. Budgets on outgoing and incoming connections make agents
compete for targets. The grown network (cycles allowed) is then tested on a task: either a Boolean
function of 3 input bits, or **foraging**, where the network is the brain of an animal that has to
find food in a Gaussian concentration field. Its 5 sensor agents form a tiny local patch, so it has to infer
the gradient from its own movement. 9 motor agents stand for 8 directions relative to its heading plus
stay, and the score is food eaten. With **lifetime learning** turned on, its weights are fine-tuned by a few gradient steps
before scoring.

See **[DESIGN.md](DESIGN.md)** for the full design, everything added during tuning, and findings so far.

## Quick start

```bash
pip install -e .
pytest -q
```

Train xor with 8 agents and lifetime learning:

```bash
python train.py --task xor --n-agents 8 --learn-steps 20 --wire-cost 0.002 --alpha 0.5 --lr 1e-3 --iterations 200
```

Continue the same policy with 32 agents:

```bash
python train.py --task xor --n-agents 32 --learn-steps 20 --wire-cost 0.002 --alpha 0.5 --lr 1e-3 --iterations 80 --init-from runs/xor_a0.5_s0/model.pt --out-dir runs/xor32
```

Foraging with 16 agents (needs at least 5 + 9 = 14 agents):

```bash
python train.py --task forage --n-agents 16 --local-phasic 2 --w-max 10 --learn-steps 20 --learn-lr 0.5 --wire-cost 0 --alpha 0.5 --lr 1e-3 --sparse-D --agent-subsample 8 --iterations 450
```

With these settings, the agents grow a run-and-tumble forager: a phasic sensor (2 of the 5 patch sensors report
the *change* in concentration as the animal moves) excites the forward moves. The animal keeps going while
food increases and turns when it decreases. After 450 iterations (~3 h on one CPU thread): score 0.20, 38% of
trials end at the food, with 4–7 connections. The trained policy is `checkpoints/forage_phasic16.pt`,
and the notebook loads it by default.

![paths of the grown forager](docs/forage_paths.png)

Options: `--local-phasic 0` (all tonic: the animal must remember the last reading itself; not learned yet), `--gru` (MLP encoder → GRU(512)), `--signal-dim 8` (learned signaling between agents),
`--allow-move` (agents migrate, chemotaxis toward partners).

Each run writes `config.json`, `log.csv` and `model.pt` to its output folder. It always runs on
CPU; add `--cuda` to use a GPU when one is available.

## Colab

Open `notebooks/colab_demo.ipynb` in Colab. It always runs on CPU. To use a GPU, switch the
runtime to a GPU **and** set `USE_CUDA = True` in the device cell. It clones this repo, trains with an agent-count curriculum
(`TASK = "forage"` by default, or a Boolean task), plots the learning curves, draws grown networks,
and shows the animal's paths (forage) or the truth table (Boolean).

## Branches

- `claude/loving-shannon-g134h2`: main development line (migration has been merged into it).
