# evo-devo-net

Hyper-neuron agents grow a neural network together. Each of the 32 agents is one node of a
network that must solve a task. All agents share one actor-critic network and are trained with
**MAPPO** under a mixed cooperative/competitive reward:

    r_i = α·G + (1−α)·D_i
    G   = task score − c·Σ|w|·distance        (global objective, wiring economy)
    D_i = G − G(network without agent i)      (difference reward: agent i's own contribution)

Over 16 growth steps every agent can create or re-weight an axon to another agent, set its own
bias, prune an axon, or do nothing. Budgets on outgoing and incoming connections make agents
compete for targets. The grown network (cycles allowed) then computes a Boolean function of 3
input bits. With **lifetime learning** turned on, its weights are fine-tuned by a few gradient steps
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

Each run writes `config.json`, `log.csv` and `model.pt` to its output folder. It always runs on
CPU; add `--cuda` to use a GPU when one is available.

## Colab

Open `notebooks/colab_demo.ipynb` in Colab. It always runs on CPU. To use a GPU, switch the
runtime to a GPU **and** set `USE_CUDA = True` in the device cell. It clones this repo, trains with an 8 → 32 agent curriculum,
plots the learning curves, draws a grown network and prints its truth table.

## Branches

- `claude/loving-shannon-g134h2`: main development line.
- `claude/loving-shannon-g134h2-migration`: adds a "move" operation, so hidden agents can migrate
  toward other agents (chemotaxis).
