# Cross-task games and genomes (researcher, 2026-12-25)
Goal (USER): one ES genome reused across tasks so ES cost amortises. Context: regime A (frozen
developed net + ridge readout); grown nets have never beaten random nets of the same N.
Network note: arxiv.org and neurips.cc were blocked for fetching; numbers below come from search
snippets or memory, and "(mem)" marks numbers not re-verified.

## 3. Literature: do evolved/meta-learned developmental or plasticity rules beat random reservoirs?
- Unsupervised local plasticity on reservoirs: SORN (Lazar, Pipa, Triesch 2009; STDP + synaptic
  normalisation + intrinsic plasticity) beats static random reservoirs on letter prediction/counting,
  but only with all three rules combined; the gain comes from better state separation.
  https://www.frontiersin.org/articles/10.3389/neuro.10.023.2009/pdf .
  Morales, Mirasso, Soriano 2021: anti-Hebbian (decorrelating) + intrinsic plasticity on an ESN
  improves prediction tasks; best near the edge of instability; the combination beats either alone.
  https://arxiv.org/abs/2101.05848 . IP (Schrauwen 2008) gains are modest and limited for tanh
  (Boedecker 2009, https://www.esann.org/sites/default/files/proceedings/legacy/es2009-132.pdf).
  -> Hand rules beat a NAIVE random reservoir by roughly 10-30% (mem); they barely beat a TUNED one.
- Evolved/meta-learned reservoir hyperparameters on task FAMILIES: Subramoney, Scherr, Maass 2019
  "Reservoirs learn to learn" (https://arxiv.org/abs/1909.07486): tuning over a family "substantially"
  speeds readout learning. Leger et al. 2024 ER-MRL (https://arxiv.org/abs/2312.06695, code
  https://github.com/corentinlger/ER-MRL): evolved reservoir hyperparameters help RL, and the paper
  tests transfer to unseen envs; gains are mostly early in learning. Lesson: what transfers is
  hyperparameter-level structure (spectral radius, leak spread, input scale, sparsity).
- Meta-learned plasticity/learning algorithms: Najarro and Risi 2020 Hebbian (https://arxiv.org/abs/2007.02686):
  random weights that self-organise per lifetime; adapt to unseen quadruped damage in <100 steps.
  A reviewer noted static nets beat Hebbian nets on 2 of 3 distance results, so no clear win over
  trained nets. VSML (Kirsch and Schmidhuber 2021, https://arxiv.org/abs/2012.14905): a learner
  meta-trained on MNIST generalises to Fashion-MNIST, sometimes learning faster than SGD
  online. GPICL (Kirsch et al. 2022, https://arxiv.org/abs/2212.04458): learners that generalise need
  many tasks (sharp transition from memorising to generalising) and are limited by STATE SIZE, not by
  parameter count. This supports N >> P and suggests a diverse suite matters more than policy size.
  Lindsey and Litwin-Kumar 2020 (https://arxiv.org/abs/2006.09549): meta-learned local rules +
  feedback match OML on regression/classification, best at continual learning. Confavreux et al.
  2023/2025 (ES-evolved rules for spiking networks, https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12021293/):
  rules that stabilise dynamics are found; performance drops for complex rules or tasks; many
  degenerate solutions.
- Developmental programs: NDP (Najarro, Sudhakaran, Risi 2023, https://arxiv.org/abs/2307.08197,
  https://github.com/enajx/NDP) grows nets for simple control tasks; no win over direct encodings
  reported. LNDP + spontaneous-activity pre-phase (Plantec et al. 2024, https://arxiv.org/abs/2406.09787):
  structural plasticity helps on non-stationary tasks (CartPole, foraging). Genomic bottleneck
  (Shuvaev et al. PNAS 2024, https://pmc.ncbi.nlm.nih.gov/articles/PMC11420173/): compressed "genome"
  nets reach near-trained performance at birth and transfer better, but only on COMPLEX tasks.
- Verdict: no paper shows an evolved developmental rule beating a TUNED random reservoir of the same
  N with a linear readout on standard benchmarks (NARMA/MG). Wins happen where (a) the comparison is
  against naive random nets, (b) the task needs structure random features lack (binding, gating,
  memory selection), or (c) the measure is learning speed or adaptation. So the suite should weight
  the tasks where GRU >> random (ICL, Dyck, parity), not NARMA/MG.

## 1. Multi-task ES fitness
Suite (all <= ms per episode, graded at N 256-2000, measured in-house):
 T1 ICL d2 k10 (binding; random N200 0.79 / N2000 0.28 / GRU 0.018 NMSE)
 T2 Dyck k4 m16 T100 (stack; 0.861 / 0.870 / 0.918 acc; flat in N, so the gap is gating-specific)
 T3 delayed parity n5 tau10 (multiplicative memory; check that N400 is not saturated first)
 T4 NARMA10 (nonlinear forecasting; keep at low weight because tuned ESN is near the ceiling)
Held-out (never in fitness): within family ICL d1 and d3, Dyck k8 m16; across family popgym
autoencode (order memory) and assoc recall K4. The transfer claim needs an across-family win.
Normalisation per task t: s_t = (L_rand(N) - L_dev) / (L_rand(N) - L_ref_t), where L_rand(N) is a
tuned random net interpolated at the developed net's own N (log-N fit of 4 sizes, measured once,
CONTROL) and L_ref is GRU-32. s=0 means equal to random, s=1 means equal to GRU. ES fitness = per-task
centred ranks within the generation averaged over tasks (scale-free, so no task dominates), on 2
tasks sampled per generation. All antithetic pairs see the same tasks and seeds (common random
numbers). Report mean s and min s per task. Evolve small (16x16; rank 256->2000 spearman 0.85), deploy big.
Amortisation: ES cost / number of tasks deployed (suite + held-out), reported next to per-task ESN grid cost.

## 2. Game proposals (ranked by expected impact per CPU-hour; pre-checks are CONTROL, info only)
Cheetah calibration for all three: each pre-check only asks whether random or hand-set instances of
the feature give a graded gain over the plain baseline. In the cheetah, random genomes already gave
graded return (+2215), so the analogue passes. None gates a task.
G1 MT-GATE (in hand: --in-vec --in-gate --gate-syn + suite fitness). Per synapse, the syn head chooses
 drive vs gate type from that synapse's own corr and stats. Sigma-pi units give the products ICL and
 parity need and the gating a stack needs (GRU/LSTM gates; dendritic gain modulation in cortex). Ant
 analogy: response-threshold task allocation, where each unit picks a role from local stimulus.
 Pre-check: random nets N=500 with a random fraction g in {0, 0.1, 0.3} of synapses set to gate type,
 same isc/rho grid. Pass if g>0 cuts ICL d2 NMSE >= 15% OR adds >= 0.02 Dyck acc, on >= 2 of T1-T3.
 Cost: +5 fl per gate synapse per step; policy unchanged (1 extra logit).
G2 MT-STP (builds on --stf). The syn head sets each synapse's short-term plasticity class
 (depressing / static / facilitating, 3-way, CRN-sampled). Neuron-model dynamics are a fixed game
 rule like leak, and the policy chooses the class. Source: synaptic working memory (Mongillo, Barak,
 Tsodyks 2008); STP gives activity-dependent multiplicative gains and slow hidden state at O(1) per
 synapse. Pre-check: random per-synapse class mix vs static at N=500 on T1, T2 and assoc recall K4.
 Pass if relative error falls by >= 10% on >= 2 of 3.
G3 MT-SELFORG (SORN/IP route, task-agnostic). Add SET_GAIN (per-HN tanh gain) and HN obs of local
 decorrelation (|corr| with in-neighbours, own output entropy proxy), so the policy can rediscover
 IP / anti-Hebbian / normalisation if they help across the suite. Development runs on each task's
 own input stream, like activity-dependent wiring driven by spontaneous waves (Plantec 2024).
 Pre-check: hand IP + anti-Hebbian rule (scripted, CONTROL only) on N=500 vs a tuned ESN on T1-T4.
 Pass if mean s >= 0.05. If even the scripted rule cannot beat tuned random, the policy cannot either.
Do not use in-episode Hebbian fast weights as a fixed rule: a scripted weight change breaks the
framework. A policy-decided per-synapse plasticity rule chosen at development is close to the
banned "genome-chosen per-connection rules", so it needs a design audit first.

## 4. Risks
- Overfitting the suite: GPICL shows memorising regimes when tasks are few. Use 4 families with
  per-episode resampling (fresh functions, bracket strings), judge only on held-out families, and
  check s on held-out ICL d3 / Dyck k8.
- Ceiling: tuned random nets are hard to beat on forecasting (Verdict above). Expect gains mostly on T1-T3;
  report "s=0, cheaper forward (sparser net)" as a cost win, not a score win.
- ES noise: multi-task variance is larger (sigma 0.05 already at the noise floor on popauto).
  Use CRN, rank shaping per task, sigma 0.15, and >= 2 tasks per generation.
- Cost: the ridge readout dominates (readout/fwd 65-77x). Keep the suite at N <= 256 during ES, with
  short fit sets (1-2k episodes) and shared train features. A suite run costs ~2x a single-task run
  (2 tasks/gen) and is amortised over >= 6 deploy tasks.
- Comparator mismatch: grown N varies, so compare against random nets interpolated at the same N,
  and also at the same forward flops.
