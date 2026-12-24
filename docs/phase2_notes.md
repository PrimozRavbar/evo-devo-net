# Phase 2 notes (evolution -> development -> PPO), literature scan 2026-12-23
Sources from abstracts only (arxiv blocked). Not started; phase 1 first.
- WANN (Gaier & Ha 2019): topology-only search, shared weight; 44-conn BipedalWalker. Cheap pre-filter idea.
- NDP (Najarro et al. 2023; Nisioti et al. 2024): shared per-neuron growth net; lateral inhibition keeps diversity.
- HyperNEAT init + backprop (1312.5355): evolved init speeds backprop; no parameter saving.
- Baldwin meta-learning (Fernando et al. 2018): evolve init/hypers, score after gradient learning.
- NAS for RL (Mazyavkina 2020), EMNAS-RL (2506.08533), EVOM (2606.26327): proxy fitness on reduced PPO budgets.
- Lottery tickets in deep RL (Vischer et al. 2022): the mask matters more than init weights.
- EPO (2504.12568): PPO inside evolution on Atari.
Design: fitness = held-out return after a fixed small PPO budget (+ AUC, - MACs); Baldwinian (no inheritance of
PPO weights); successive halving (16@100k -> 4@500k -> 1@5M); common random numbers; >= 2 PPO seeds per finalist;
freeze PPO hypers; count all steps; calibrate the short budget (rank corr >= 0.8 vs full budget, incl. cheetah h8 > 64x64).
Phase 2 uses backprop (PPO): never report it as phase-1 framework results.
