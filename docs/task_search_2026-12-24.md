# Task search (researcher, 2026-12-24)
Limits: only search snippets readable (arxiv etc. blocked); "(mem)" numbers unverified.

1. Reservoir (regime A, ridge readout): NARMA-10/30, Mackey-Glass, memory capacity, Lorenz. ESN N=100 NARMA-10 NRMSE ~0.2-0.4 (mem). Tuned hyperparameters often beat topology (2207.07976). Evolved ESN (Matzner 2017) not significant on NARMA. Cheapest by far (ms per eval).
2. POPGym memory RL (A, PPO head): GRU fails Autoencode, RepeatPrevious M/H, CountRecall H (mem). Frozen random LRU + PPO head ~= trained LRU (0.464 vs 0.458) -> bar is "beat frozen LRU".
3. SHD spiking (A, readout on spike counts): 700 in, 20 classes. Untrained LSM ensemble 77.8%, BPTT SRNN ~90%, learned delays 93-95% (saturated). Local rule EchoSpike 84.3%.
4. Meta-RL (B): Bernoulli bandits (RL2 ~ Gittins), Harlow, reward-switch T-maze. Trivial envs.
Prior art: DGCA grown reservoirs beat random ESN on NARMA (2508.08091, closest to A); NDP (Najarro/Risi); ER-MRL; evolved Hebbian (Najarro-Risi); Miconi evolved plasticity; VSML (shared tiny LSTM per synapse, closest to B).
Recommendation: A first: NARMA-10 + memory capacity vs tuned random ESN (CONTROL) at equal N and edges, success NRMSE <= 0.8x in every seed. B first: 2-armed bandit, 100 pulls, vs RL2 GRU-48 + Thompson, success regret <= 1.25x GRU.
