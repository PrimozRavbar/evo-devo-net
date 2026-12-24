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

## Round 3b (researcher, 2026-12-24): 8 more tasks, hard for BPTT-trained RNNs
Hosts verified today (curl): OK = raw.githubusercontent (Omniglot zip 206; LRA listops.py 200), storage.googleapis.com/download.tensorflow.org (Speech Commands v2 206), pypi (neurogym 2.3.1, popgym, tonic, mujoco, memory-gym, gymnax). BLOCKED = LRA release bucket (GCS AccessDenied), N-MNIST (data.mendeley.com), DVS Gesture (figshare), CIFAR (cs.toronto, huggingface). "(mem)" = from memory, unverified.
1. Associative recall (Ba 2016 key-value retrieval, self-generated): LSTM 25.6% at T=30, 20.5% at T=50; fast weights FW-LN 100% at T=30 but 20.8% at T=50 (RUM paper table). Random net + linear readout: expected fail (content-addressed binding of many key-value pairs needs fast multiplicative storage, not fading memory; reasoned, not cited). Regime B fits directly: in-episode synapse edits = fast weights. CPU: ms/episode.
2. ListOps-small (LRA generator listops.py from github; length 100-500 instead of 2k): plain LSTM 27.5% (xLSTM LRA table), Transformer 36.4%, chance 10%. Random reservoir: expected near chance (needs a stack over nested operators; reasoned). Regime A (readout on final state). CPU: cheap at length <= 500.
3. Trace patterning / trace conditioning (Rafiee et al. 2022, Adaptive Behavior, "eye-blinks to state construction"): online prediction of US after CS pattern + empty trace; T-BPTT is sensitive to truncation and all methods (LSTM/GRU, T-BPTT, RTRL) struggle on trace patterning at long ISI. Random readout: partial at short ISI, should fail at long ISI with configural patterns (reasoned). Regime B (online, no BPTT). CPU: trivial numpy.
4. Omniglot online few-shot (raw.githubusercontent, 206): within-episode classification of new characters. Miconi 2018: non-plastic recurrent nets fail 1000+ pixel pattern memorization, plastic nets beat LSTMs "by orders of magnitude". Random readout fails by construction (classes new each episode; readout cannot be pre-trained). Regime B. CPU: 28x28 downsample, cheap.
5. Store-recall / evidence accumulation (Bellec 2020 e-prop suite, self-generated, spiking): BPTT RSNN without adaptation learns much worse (red curve, Fig. 3); e-prop with truncated traces fails store-recall; delays ~2-4 s. Random readout: accumulation partly possible with leaky units, store-recall with distractors should fail (reasoned). Regime A/B; spiking game. CPU cheap.
6. Delayed-observation control (gymnasium Pendulum / Acrobot swing-up, obs delayed 5-20 steps): "Delays in RL" (2309.11096) reports performance drops quickly as delay grows on Pendulum; Wang ICLR 2024 / Karamzade 2024 need world models. Random readout fails (closed-loop prediction under delay; reasoned). Regime B. CPU: ~1e5 steps/s numpy.
7. NeuroGym timing + multitask (pypi neurogym 2.3.1): ReadySetGo with long intervals (full-FORCE only correct for intervals < 300 ms without hints), Yang 2019 20-task net needs a continual-learning technique when trained sequentially (Round 2 item 3 overlaps on continual). Random readout: fails interval reproduction > reservoir timescale (reasoned). Regime A. CPU cheap.
8. Speech Commands v2 (GCS, 2.3 GB; SSC is derived from it): spiking-audio substitute for blocked SHD/SSC. SRNN on SSC ~74-80% BPTT (mem); reservoir number not found. Regime A. CPU: moderate (MFCC or cochlea-to-spikes preprocessing once).
Rejected: sCIFAR (CIFAR hosts blocked), N-MNIST / DVS Gesture (blocked), LRA Pathfinder data (bucket private), chaotic-system control (reservoir controllers already work: Canaday 2021, Koeglmayr 2024), Hochreiter long-delay synthetics incl. temporal order (Jaeger 2012 ESN study, solved (mem)), Memory Gym and MuJoCo POMDP -V/-P (pixel/physics cost on 4 cores; Ni 2022 says recurrent baselines work with tuning).
Calibration note: a "random net + readout must fail" filter would have REJECTED cheetah (random genomes scored +2215), so use it only as information, never as a gate; calibrate each task on its easy setting (e.g. assoc recall T=10, ReadySetGo short intervals) where a GRU must succeed.

## Round 3a (RL + discrete/non-differentiable; researcher 2026-12-24)
Verified here (py3.13 venv): minigrid 3.3.0 installs, Memory/KeyCorridor/ObstructedMaze ~3.5k steps/s/core (random actions);
open_spiel 2.0.2 cp313 wheel installs (kuhn/leduc/connect_four/liars_dice load); jax 0.12.2 + jumanji (needs dm-tree)
make Sudoku/Minesweeper/2048; craftax, gymnax, pgx, bsuite download; procgen has no wheel (FAIL). ar5iv blocked.
Rank (impact per CPU-hour):
1. DeepSea (bsuite, ~30 lines numpy) / bit-flip n=16-40: dithering needs 2^N episodes; DQN w/o HER only n<=13 (1707.01495);
   bootstrapped DQN fails size > ~50. ES antithetic policy noise = temporally consistent exploration. Inputs N^2 one-hot (N>>P via I/O).
   Random net + RL readout fails (exploration, not features). Cost: microseconds/step.
2. MiniGrid MemoryS13Random/S17Random (147 inputs, 3 actions used): PPO-LSTM 0.55 on S13 (~chance; 2610.00592); LSTM needs ~5M steps on S11 (2306.09312).
   Random ESN + PPO readout: likely fails (cue held 50+ steps > fading memory) - unmeasured.
3. Deletang algorithmic length generalization (2207.02098): RNN/LSTM/Transformer fail non-regular tasks (reverse/duplicate string, binary addition);
   only stack/tape memory generalizes. Parity is regular (RNN solves; Transformer ~chance (mem)) -> use counter/CF tasks. In-code, cheap.
   Growth angle: N can grow with input length. Random net + readout fails (unbounded memory).
4. KeyCorridorS3R3 / ObstructedMaze-2Dlh: PPO fails without intrinsic motivation (2205.11184, RIDE 2002.12292). Same minigrid cost.
5. Leduc/Kuhn poker vs exploitability (open_spiel): naive self-play 0.741 vs CFR 0.116 on Leduc (2606.22688); PPO oscillates on Kuhn (2610.07686);
   random play 0.458 Kuhn / 2.37 Leduc. Tiny I/O -> N>>P not natural.
6. Jumanji logic (Sudoku, Minesweeper, 2048, RubiksCube): A2C leaves optimality gaps in most envs (2306.09884). JAX on CPU, slower.
7. Deceptive (hard) maze, Lehman-Stanley: objective-based NEAT almost always fails, novelty succeeds; NS-ES (1712.06560). In-code.
   Flag: novelty reward changes the ES objective (learner setting, declare); plain-reward version mainly shows failure.
8. Sparse parity k-of-n (n 50, k 5): gradient carries negligible information (1703.07950). Flag: SQ lower bound also binds population-ES -> expect fail.
Rejected: Craftax-Classic (PPO-RNN 15.3% at 1B steps, 2407.04811: CPU infeasible); Procgen (no wheel); Atari Frostbite (Deep GA 10.5k vs DQN/A3C/ES <1k,
1712.06567, but ALE cost and MinAtar ES-direct ceiling); binary/quantized nets (no ES>STE citation found; a game feature, not a task).
Pre-check per task (calibration): CONTROL ES-direct on fixed hnet must beat random by a declared margin. Cheetah: random genomes +2215 -> passes.

## Round 3c (important tasks where ES/evolution is favoured but backprop works)
Evidence = search snippets (arxiv full text blocked; alphaxiv unresolvable). Calibration rule: every pre-check below is "flat ES (CONTROL, plain MLP/RNN) reaches the published/backprop level"; on cheetah this passes (Salimans ES solved HalfCheetah), so none would have rejected it.
1. Int8 / integer recurrent char-LM (EGGROLL, 2511.16652, ICML 2026): EGG int8 RNN, no activations (clipping only), trained by ES; minipile 3.40 bits/byte, beats a 6L-256D backprop Transformer at equal batch with large population. Why ES: integer/clipped arithmetic has no gradient (STE needed). Value: edge/MCU language and sequence models. CPU: yes at small scale (tiny-shakespeare/enwik8 slice, char vocab, ~1-5M steps). Avail: in-code (text files). Fit: high - HNs with clipped int state are a recurrent dynamical net; regime A (ridge/softmax readout on developed int net) and B both apply. Pre-check: flat-ES int8 RNN (CONTROL, 10k params) gets <= 2.5 bits/char on tiny-shakespeare in 2 CPU-h vs backprop-STE GRU same size; pass if within 15%.
2. Analog / noisy-substrate inference with unknown device model (Wright 2022 PAT needs a digital twin; in-situ GA/CMA-ES on photonic chips, 2601.15989 Iris 92.1%; review 2406.03372). Task: keyword spotting (Speech Commands, 12 cls) or seq-MNIST executed on a simulated device with hidden nonidealities (per-chip fixed weight mismatch, crosstalk, ADC 4-bit, drift). Why ES: only forward evaluations on the real device; backprop through a mismatched twin degrades. Value: analog AI accelerators (IBM, Mythic, photonics). CPU: yes (MFCC features small). Fit: high - development on the specific chip IS adaptation; ES finds perturbation-robust solutions (Lehman 2018, 1712.06568). Pre-check: backprop on ideal twin then deployed on device loses >= 10 pts while flat ES in-situ (CONTROL) loses <= 3.
3. Recurrent spiking control policies (Evolving Connectivity, NeurIPS 2023, 2305.17650): ES-type EC beats surrogate-gradient RSNN on all Brax tasks incl. Humanoid, 2-3x faster than ES on weights; follow-up 2601.21572 competitive with PPO-LSTM. Why ES: spike nondifferentiable, SG biased and sensitive to surrogate beta. Value: neuromorphic robots/drones (Loihi). CPU: moderate (Hopper/Ant on MuJoCo; avoid cheetah/humanoid per user). Fit: high - spiking HNs, connectivity choices per synapse = our edit-synapse rule. Pre-check: flat EC/ES RSNN on Hopper reaches >= 2000 in <= 20M steps (paper level) on 4 cores.
4. Deceptive / sparse-reward Atari from RAM or MinAtar (Such 2017, 1712.06567: GA Frostbite 10,500 vs DQN/A3C/ES < 1,000; ~4 h vs 4-10 days wall-clock; Wong 2024, 2402.06912: ES linear policy from Atari RAM beats DQN). Why ES: no value function, invariant to delayed reward/frame-skip (Salimans 1703.03864). Value: recognized benchmark. CPU: yes (MinAtar pip, ALE RAM 128 bytes). Fit: medium (memory helps on Frostbite/Skiing). Overlaps RL/discrete researcher.
5. Contact-rich / stiff control where differentiable-sim gradients are biased (Suh 2022, ICML, 2202.00817; ICLR 2026 follow-up 2604.18161): zeroth-order beats first-order on discontinuous/stiff dynamics. Task: pushing / in-hand box flip (MuJoCo). Value: manipulation. CPU: yes. Fit: medium. Baseline: PPO works, so fair comparison is vs PPO not analytic gradients.
6. LLM fine-tuning by ES (Qiu 2509.24372: ES > PPO/GRPO on Countdown; replication 2601.20861: GRPO ahead 56.4 vs 53.0, more forgetting with ES). Not CPU-feasible; disputed. Reject.
7. Learning-to-rank on NDCG (ES-Rank (1+1)-ES competitive with 14 LTR methods; LambdaMART is a surrogate bound). Static, no dynamics; hypernet adds little. Low.
8. Finance P&L / Sharpe, HVAC/data-centre cooling: no ES-vs-RL head-to-head found (RL only: 9-21% energy savings). No evidence; skip.
Recommendation: 1 (int8 char-LM) and 2 (noisy analog substrate KWS) first: both mainstream tasks, backprop baseline exists, ES advantage is mechanistic (no gradient / no device model), CPU-cheap, and a grown recurrent net is natural.
