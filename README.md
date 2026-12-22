# evo-devo-net

A neural network that grows itself. Every neuron is a **hyper-neuron (HN)**: an agent that runs one
small **shared policy** (the "genome") to decide, from local information, how to change its part of
the network: edit a weight, wire to a neighbour, cut an axon, set its bias, divide, or die. The
network that emerges controls a MuJoCo HalfCheetah.

The shared policy is the only thing that learns. It is trained by **evolution strategies (ES)** on
the body's reward. There is no backprop anywhere in the grown network, and no credit assigned to
individual neurons, so learning cost does not grow with the network: the goal is a network much
larger than the policy that grows it (N >> P), learned at a cost far below backprop.

## How an episode works

1. **Seed:** 17 sensor HNs, 6 motor HNs and a few hidden HNs.
2. **Growth (not scored):** the growing network drives the body. Every few steps each HN runs the
   shared policy on its local observation (own activity, a few of its axons, its neighbourhood, the
   global dopamine signal) and acts. The network grows by division.
3. **Scoring:** the network is frozen and only runs forward. Score = return minus a small cost per axon.

ES perturbs the shared policy (+/- pairs), every HN of a body uses the same perturbed policy, and the
policy moves toward the perturbations that scored higher. The network is regrown every episode.

## Status

Branch `shared-genome` starts this design from scratch. The yardstick, from earlier backprop
baselines (`baselines/ppo_cheetah.py`, see DESIGN.md): the hypernet architecture trained end to end
with BPTT reaches +1081, a 64x64 MLP +1377, at 2.4M body steps. The target is >= +1081 with N >> P
and learning cost < 0.1x the forward pass.

Earlier work (per-neuron credit from dopamine, payments, economies, many game variants) lives on
branch `claude/loving-shannon-g134h2`, with its full record in `docs/game_queue.md` there. Its main
lesson: one global reward cannot assign credit to individual neurons at large N, so the learner must
be the shared policy.

## Setup

```bash
pip install -e .
pytest -q
```

CPU only. Rules for working on this repo: [CLAUDE.md](CLAUDE.md). Older design notes: [DESIGN.md](DESIGN.md).
