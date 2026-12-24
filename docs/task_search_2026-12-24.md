# Task search (researcher, 2026-12-24)
Limits: only search snippets readable (arxiv etc. blocked); "(mem)" numbers unverified.

1. Reservoir (regime A, ridge readout): NARMA-10/30, Mackey-Glass, memory capacity, Lorenz. ESN N=100 NARMA-10 NRMSE ~0.2-0.4 (mem). Tuned hyperparameters often beat topology (2207.07976). Evolved ESN (Matzner 2017) not significant on NARMA. Cheapest by far (ms per eval).
2. POPGym memory RL (A, PPO head): GRU fails Autoencode, RepeatPrevious M/H, CountRecall H (mem). Frozen random LRU + PPO head ~= trained LRU (0.464 vs 0.458) -> bar is "beat frozen LRU".
3. SHD spiking (A, readout on spike counts): 700 in, 20 classes. Untrained LSM ensemble 77.8%, BPTT SRNN ~90%, learned delays 93-95% (saturated). Local rule EchoSpike 84.3%.
4. Meta-RL (B): Bernoulli bandits (RL2 ~ Gittins), Harlow, reward-switch T-maze. Trivial envs.
Prior art: DGCA grown reservoirs beat random ESN on NARMA (2508.08091, closest to A); NDP (Najarro/Risi); ER-MRL; evolved Hebbian (Najarro-Risi); Miconi evolved plasticity; VSML (shared tiny LSTM per synapse, closest to B).
Recommendation: A first: NARMA-10 + memory capacity vs tuned random ESN (CONTROL) at equal N and edges, success NRMSE <= 0.8x in every seed. B first: 2-armed bandit, 100 pulls, vs RL2 GRU-48 + Thompson, success regret <= 1.25x GRU.

## Round 2 (non-POPGym), hard-for-backprop criterion
1. Long-delay memory (adding/copy/3-bit flip-flop, T>=1000): LSTM fails copy at lag 400; uRNN copy to T=500, IRNN adding to T=300. ESN calibration: adding T=50 NMSE 0.001; T>=200 not yet run.
2. Partially observed chaotic forecast/control (Lorenz-96, KS): BPTT gradients diverge on chaos (Mikhaeil 2022); reservoirs diverge on reduced-order data (Vlachas 2020).
3. Continual learning (permuted MNIST stream, NeuroGym sequence): loss of plasticity (Dohare 2024). neurogym installs; MNIST reachable.
4. Delayed-reward meta-RL (Harlow, water maze): LSTM baselines fail to use memory (FuN).
5. Spiking (SHD/SSC): zenkelab.org blocked.
Rejected: psMNIST (ESN 94.7% > LSTM 89.9%), Mackey-Glass.
POPGym checks (ours, CONTROL): RepeatPreviousEasy ESN 1.00, GRU 1.00 -> dropped. CountRecallEasy ESN N=500 0.256, GRU(128, 1000 steps) 0.29, majority 0.044.
