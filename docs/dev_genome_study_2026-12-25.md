# Developmental genome study: tiny P builds large, task-competent nets (researcher, 2026-12-25)
Goal: P ~300 shared policy, N in the thousands, score rises with N, beats random of same N, transfers.

## Diagnosis (from code + logs, not a rule aimed at one failure)
- Random ESNs scale with N because their features are DIVERSE: random-sign, varied-magnitude,
  long-range weights (ICL d2: N200 0.75 -> N2000 0.28). In game.py WIRE gives all n new synapses
  the SAME weight W_WIRE*amt from sources within R=4 (apply_op, WIRE branch). A grown net starts
  homogeneous and local, so it needs many costly syn-head edits just to reach random-net diversity.
  The one win so far (in-cols 16, dense random input at birth: 0.62 at N255 vs random 0.79) came from
  restoring random diversity on the input side.
- So: (1) synaptogenesis should be stochastic and diverse, with the policy SELECTING (Changeux and
  Danchin 1976, selective stabilisation; Edelman's neural Darwinism; strong lottery ticket: pruning a
  larger random net approximates a target net, Malach et al. 2020 arXiv 2002.00585). (2) Structure
  should come from rules that copy themselves as N grows (cell identity -> wiring rules: Kovacs,
  Barabasi and Barabasi PNAS 2020; bilinear identity model, Qiao eLife 2023; genomic bottleneck,
  Shuvaev et al. PNAS 2024). (3) Fitness must reward scaling directly.
- Literature caution: structured wiring vs size-matched random is inconclusive (arXiv 2410.00584:
  random asymmetric reservoirs beat small-world/bio ones). Heterogeneity of neuron properties helps
  reliably (arXiv 2412.05126). So every design keeps random diversity as its floor.

## Shared policy (all 3 games)
HN head: obs 17-21 -> tanh 16 -> op logits (9) + amount + count ~ 2*(21*16+16*11) ~ 1.0k fl/call.
Synapse head: [h_i (16), syn feats 9-17] -> tanh 4 -> keep/edit/cut + dz (+ flip) ~ 2*(33*4+4*5)
~ 0.3k fl/synapse. P ~ 300-420. Per HN call with 16 synapses ~ 1.0k + 4.8k + obs ~2.5k (WIN 20)
~ 8k fl. Forward ~ 2*(FI+nnz_in) ~ 40-60 fl/HN-step. Calls every K=200 steps with gate firing ~55%
-> ~22 fl/HN-step -> learn/fwd_dev ~ 0.4-0.6 (measured G1synG 0.67-0.97; obs-ema cuts obs to O(1)).

## Game D1 SEL-STAB: stochastic synaptogenesis + policy selection (rank 1)
Rules: WIRE (policy: count n, scale g from the amount output) creates n synapses whose sources are
drawn over the WHOLE grid with P(d) ~ exp(-d/lambda) (fixed game rule, lambda = grid/8; cortical
exponential distance rule, Ercsey-Ravasz et al. Neuron 2013) and whose weights are drawn from the
CRN hash, w = g * N(0,1)/sqrt(FI) (random sign and magnitude, like the newborn's random w_u). Then
only the syn head changes them: keep / edit / cut / flip sign, from that synapse's own features
(w, corr, lag-1 corr, src mean/sd, src fan-out, budget room). Nothing copied at division.
Why it scales: the net's floor is a random reservoir of the same N (the policy can learn "wire
densely, keep all"); selection then removes harmful synapses and keeps useful ones, and the pool of
candidates grows with N (lottery-ticket argument). Per-HN behaviour is size-free, so evolve at 16x16
and deploy at 64x64.
Risks: ES may settle on "keep all" (= random net, s = 0; still a cost win only if sparser). The
random draw is a game rule, not a policy choice of each weight: needs a design audit (same status as
random w_u and random child placement, which passed).
Pre-check (CONTROL, info only): random ESN N=500 (ICL d2, Dyck k4m16T100), 5 seeds; prune 30% of
recurrent synapses by each of 4 hand local criteria (smallest |w|, highest |corr|, lowest |corr|,
most negative lag-1 corr) vs 30% random pruning. Signal if the best criterion beats random pruning
by >= 5% NMSE on ICL or >= 0.01 acc on Dyck. Cheetah calibration: in the cheetah, simple local
reflex rules beat random controllers, so the analogue check would have shown a signal; it rejects nothing.
Cost: as G1synG; fewer edits are needed (diversity is free), so K can rise -> learn/fwd ~0.3-0.6.

## Game D2 TYPE-WIRE: cell identity state + neighbour messages (rank 2)
Rules: each HN carries an identity vector e_i in [-1,1]^4 (internal state). New HN-head output
SET_EXPR writes e_i from own obs + the mean e of alive HNs in its R-box (local morphogen-like
message, 4 extra obs) + dopamine. A newborn starts with its parent's e (cell state, not wiring:
needs audit against "no inherited wiring"; fallback e = 0). Synapse features get e_pre and e_post
(+8), so keep/edit/cut/flip depend on identity pairs (bilinear identity -> wiring, Qiao 2023). WIRE
as in D1, but the syn head runs once on each of m=4 candidate sources and keeps the best-scoring
ones (per-synapse decision from local info; no coordinates, no template).
Why it scales: wiring rules are typed, not indexed, so a motif found at N=256 repeats wherever its
types occur at N=4096 (column replication; genomic bottleneck acts as a regulariser and helps
transfer on complex tasks, Shuvaev 2024). Ant analogue: response-threshold role choice from local
stimulus and neighbours' roles gives a division of labour that scales with colony size.
Risks: types collapse to one (then = D1); policy +~40 params; obs +~330 fl/call (81-cell box mean).
Pre-check (CONTROL, info only): N=500 nets with k=3 random types (type-block gain matrix, per-type
leak and input scale), 50 random block draws vs 50 plain-ESN hyperparameter draws, ICL d2 + Dyck.
Signal if best-of-50 typed beats best-of-50 plain by >= 10% NMSE on ICL, and the typed ranking
correlates across tasks (spearman >= 0.3). Cheetah calibration: random cheetah genomes already
differed and the good ones were graded, so a variance-across-random-structures check passes.
Cost: ~1.2x D1 per call -> learn/fwd_dev ~0.4-0.7.

## Game D3 SCALE-FIT: two-scale episodes + size-free obs (rank 3, cheapest)
Rules (episode structure): each ES evaluation develops the same genome on two grids (16x16 and
32x32, CRN seeds). Fitness = mean over both grids of s = (L_rand(N) - L)/(L_rand(N) - L_gru), with
L_rand interpolated at each net's own N (suite_ref table). Obs that carry absolute size (age/T_d,
fo/FI clip) are replaced by relative ones (age in own calls, fan-out / local mean fan-out). Only
genomes whose advantage holds as N doubles score well. Works with D1 or D2 on top.
Why it scales: it selects for it directly; rank check 256->2000 (spearman 0.85) says small-N ranks
predict large-N, so two scales are enough.
Risk: ~2.5x ES cost per generation (32x32 dominates); compute s against random at equal forward
flops too.
Pre-check (info only): deploy the best ICL IVall genome (s1, val 0.621 at N255) at 16/32/64 grids,
3 dev seeds each, score s vs random at the same N. If s at 64x64 >= 0.5x s at 16x16, scaling
already holds and D3 drops to rank 4. Cheetah calibration: replaying cheetah genomes in new
conditions (cmd-blind replay) was informative and rejected nothing; same here.

## Not proposed
Scripted IP/anti-Hebbian (already G3 MT-SELFORG); fast-weight lifelong (TEACH-B, filed);
HyperNCA/NDP coordinate queries (banned). NDP (Najarro 2023) and LNDP (Plantec 2024) show growth
works for small control tasks, with no win over direct encodings: the gain must come from selection
over diverse random synapses, not from growth alone.

Sources: https://www.nature.com/articles/264705a0 ; https://arxiv.org/pdf/2002.00585 ;
https://pmc.ncbi.nlm.nih.gov/articles/PMC7007360 ; https://elifesciences.org/reviewed-preprints/91532 ;
https://pmc.ncbi.nlm.nih.gov/articles/PMC11420173/ ; https://pmc.ncbi.nlm.nih.gov/articles/PMC4517947 ;
https://www.cns.nyu.edu/~tony/vns/readings/markov-etal-2013.pdf ; https://arxiv.org/html/2410.00584v1 ;
https://arxiv.org/html/2412.05126v2 ; https://ieeexplore.ieee.org/document/6889600
