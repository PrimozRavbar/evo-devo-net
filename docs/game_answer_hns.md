# Game ANSWER HNs (v2, 2026-12-30, code evo_devo_net/answer/; USER allowed output HNs, asked why evolution does not decide which

> **DOES NOT COUNT (framework violation, 2026-12-31).** Versions 1-6 let reward and learning cost up to 2.0x the forward pass, the level of backprop, and most runs below sat at or above 1x
> (PAT, PATC, WORD, WORD2, WORD4, GROW, DEEP, MANY). The user's rule is: clearly below backprop. Their reward rules were also designed by hand, not evolved. Nothing below is progress towards the goal;
> it is kept as a record only. Version 7 is the first one with learning limited to 1x and the reward rules as genes.
HNs they are, and wants something that works across many tasks)
No trained readout anywhere. The net itself gives the answer; one global reward (dopamine) comes back. Classes and actions are the same thing
here, so the same game fits speech, bandits, memory tasks and control with discrete actions.
FRAMEWORK: one shared policy (genome), run locally by every HN, ES-trained on the global score only; every change of the net is its decision.
Life: a stream of labelled clips (fit pool only). Forward through the clip from x = 0; at the clip end the net answers; dopamine = reward (1 right,
 0 wrong) - its running mean. The right answer itself is never shown. Then the policy may act. No backward credit, no per-HN payment.
HN: x += leak (tanh(sum w x_src + sum w_u u + b) - x); w, b, leak and links are set only by the policy.
Answer HNs: every HN is either silent or votes for one answer. JOIN (offered answer drawn at random) and LEAVE are policy actions, so evolution
 decides which HNs answer, for what, and how many. Answer = the option with the largest mean end state of its voters + exploration noise (size: gene;
 0 when scored). Ties and a net without voters: a random answer. An option without voters is never chosen.
 No price: there is no trained head, so more voters give nothing for free.
Signals: dopamine (global) and the outcome bit: a voter sees +1 / -1 (its option was the answer or not), a silent HN sees 0. The right answer is never
 sent. Ablation: outcome bit off.
Gate: per clip each HN decides by the policy (one linear unit) whether its synapses are called now. Synapse call sees w, z-scored end state and clip mean of the
 source, its sd, target end / mean / z-score, dopamine, voter, outcome bit, number of synapses of the target, age, a random number. 4 product units ->
 change of w (|w| <= 20), CUT. HN call (share per clip: gene) sees own slow mean and variance, bias, leak, synapse counts, voter, outcome, dopamine,
 reward level, age, a random number -> NOOP, DIVIDE, DIE, WIRE, JOIN, LEAVE, SET_BIAS, SET_LEAK.
 DIVIDE: a new silent HN without synapses at the end of the birth order. WIRE: wire_n (gene) synapses at w = 0 from offered sources: input channel, any HN, or
 near = born within 8 places (shares: genes). Repeated offers of one source are allowed. No space, no fan-in limit.
Evolves: policy weights (P 373) + 8 genes (HN call rate, wire_n, 3 offer shares, noise, slow-trace speed, leak of new HNs).
Start: 64 silent HNs, no synapses. Start genome: best of 48 random policies by validation, output offsets make DIE, DIVIDE and CUT rare at first (evolvable away).
Life: 5,000 clips or 1e10 forward ops, whichever comes first (one compute budget for every genome; no cap on N or
 synapses, but the budget is shared: 5,000 full clips allow about 2 E + 5 N = 20,400; bigger nets live shorter). About 1-15 s per life.
Fixed rules besides these: the last HN cannot die; weight steps start small and the gate mostly closed (offsets, evolvable away).
Cost: forward 2 E + 5 N per step; learning counts traces, clip means, votes, reward mean, gate, called synapses (all obs, random numbers and policy ops), offers, HN calls.
 When learning passes 2.0 x forward the policy is not called for that clip (skipped clips logged). Development only; ES cost = all lives, logged as ops per life.
ES: 12 +/- pairs, sigma 0.1, 30 iterations, validation accuracy (600 clips) of the frozen net, centred ranks per task, mean over tasks, same streams within an iteration.
SMOKE is speech only (gsc_g1, gsc_g2); it says nothing about "many tasks". Before a full run a second family (delayed-reward / memory tasks with discrete actions), its
 held-out version and its bars get fixed here. gsc_g5 stays out of ES (it has old control logs in runs/gsc_groups; TEST of g1 / g2 was read often for other games).
WHY (CONTROLs, runs/outhn/; one random net and one learning seed each, 40,000 clips = 2 passes, TEST g1 / g2): hand-written reward rule N 300 0.612 / 0.580, told the
 answer 0.657 / 0.581; states whitened OFFLINE over all fit clips 0.840 / 0.783 (not shown to be reachable by HNs); trained ridge head on all HNs, N 1000: 0.93 / 0.92.
 At 3,000 clips (a smoke life has 5,000) the reward rule gets only 0.475 / 0.438. A hand-set policy in this game (game.hand(), CONTROL, never a start genome) reaches ~0.27
 validation in 5,000 clips: the game can express learning,
 but far below the plain reward rule, so passing bar (a) in the smoke is unlikely.
BARS (TEST, 10 developments): (a) random nets, >= 3, with the best online reward rule (per-source scaling, tuned on validation), same clips, same N; (b) GRU by backprop, tuned, same
 clips and same ops (it sees the labels; ES cost shown beside it); (c) grown net, links redrawn, then the synapse calls run again for the same clips (HN actions off), against the
 intact net given the same extra clips; (d) dopamine taken from the clip before; (e) outcome bit off; (f) ridge head on the same net, for the gap.
SMOKE RULE: 2 ES seeds, 30 iterations each, TEST mean over both tasks. LEARNS (= partial) = both seeds final > start + 0.10 and (d) < 0.20 (majority class 0.159 / 0.169).
 PASS = LEARNS and both above (a). Both within 0.03 of chance: FAILED. The start genome sits at chance, so LEARNS is no more than "evolution found a learning rule".
PATTERN TASKS (added 2026-12-30, before the run; same game, same code path): pat_<C>_<K>, 40 channels, 10 steps, every life has its own random prototypes and prototype -> answer
 table, so a score above 1 / C needs learning within the life. Reason: on speech seed 0 the ES sat at chance for 18 of 30 iterations. Validation of the hand-set policy (CONTROL),
 1,000 clips: pat_2_4 0.999, pat_4_8 0.988, pat_7_14 0.549; best of 40 random policies 0.679 / 0.312 / 0.184. ES on pat_2_4 + pat_4_8 (seeds 0, 1); held out pat_7_14.
 LEARNS = TEST mean (10 x 8 fresh lives) above chance + 0.20 on both, both seeds, and falls to chance with the dopamine of the clip before. Then the same genome, unchanged,
 on speech (transfer), then ES on patterns + speech from it.
patc_<C>_<K> (added 2026-12-30 before the run): the same with one signal common to all channels carrying ~80% of the input variance (speech: 82%). Run PATC_s0: from the seed 0 genome
 at iteration 60ish (exact in the checkpoint file) on pat_4_8, patc_2_4, patc_4_8; held out patc_7_14, pat_7_14. PAT seed 3 FAILED (chance after 150 iterations).
word_<C> (added 2026-12-30 before the run): real speech, each life C random words of the 28 in g1-g4 (g5 never), frames averaged by 4 (24 steps). Genome PATC_s0 it 11 unchanged,
 validation: word_2 0.606, word_3 0.425 (hand-set policy 0.611 / 0.415); on gsc_g1 (7 words, 98 steps) still chance 0.152. Run WORD_s0: patc_4_8, word_2, word_3, 1,500 clips,
 3e8 ops per life. LEARNS = TEST above chance + 0.10 on both word tasks and chance with the dopamine of the clip before; compare with start genome and with the best online
 reward rule on tuned random nets on the same lives. TEST clips come from the test files; lives use fit clips only. PAUSED (SIGSTOP, not dropped) for cores: PAT_s0 (it 75ish), PAT_s2, PATC_s0.
RESULTS v1-v2 (2026-12-30).
 Speech from random starts FAILED 2/2, TEST g1 / g2: ANS_s0 0.150 / 0.144, ANS_s1 0.131 / 0.155 (s1 ended with N = 1).
 PAT_s1, TEST, 80 lives: pat_2_4 1.000, pat_4_8 0.899 (start 0.496 / 0.266). VALIDATION, 3 x 8 lives: pat_4_8 with the dopamine of the clip before 0.224, held-out pat_7_14 0.309
 (chance 0.143). Limits: N stayed 64 (N/P 0.17), learn/fwd_dev 1.66 / 2.00. PAT_s3 FAILED (TEST 0.507 / 0.250, chance). LEARNS needs seeds 0 and 1, seed 0 is unfinished: NOT met yet.
 STOPPED UNFINISHED on v2 code (commit b2cc984; checkpoints in runs/answer/saved, to be finished there), last centre validation: PAT_s0 it 70 1.000 / 0.994 (N 577 / 322), PAT_s2
 it 75 1.000 / 0.719 (N 1,042 / 1,156), PATC_s0 it 10 0.985 / 0.987 / 0.734 (pat_4_8, patc_2_4, patc_4_8), WORD_s0 it 30 0.838 / 0.729 / 0.497 (patc_4_8, word_2, word_3).
BAR (a) on words (runs/answer/BAR_words.log): random net + hand-written reward rule, TEST, 8 lives: N 64 0.806 / 0.691, N 300 0.821 / 0.689. Not yet on the same lives as the runs
 (1,500 different clips instead of drawn with replacement; 8 of 80 lives): to be redone with the runs' own seeds and orders, ops printed, before any comparison is claimed.
v3 (2026-12-30): (1) gene vote_mean: a vote is (1 - q) end state + q clip mean of the voter (words end in silence); (2) one synapse per ordered pair: an offer of a source the HN
 already has fails (charged). (2) is the plain meaning of a link; it was added after seeing ~190 synapses per HN with ~110 possible sources.
WORD2_s0 (seed 30) and WORD2_s1 (seed 31): patc_4_8, word_2, word_3, 1,500 clips, 3e8 ops, 100 iterations. NOT equal replicates: s0 starts from WORD_s0 it 30 (chain PAT_s0 it 62 ->
 PATC_s0 it 11 -> WORD_s0), s1 from PAT_s1 final. --init sets vote_mean to 0.5, so "start" is the parent + that change.
 LEARNS = TEST above chance + 0.10 on word_2 and word_3 in both, and word_2 within 0.05 of chance with the dopamine of the clip before. TEST words are the ES's 28 words, new clips;
 new words = gsc_g5, scored once at the end. PASS = LEARNS and both above bar (a) on the same lives.
 ES cost, forward / learning / validation ops: a run's log includes its direct parent; add for s0 PATC_s0 1.5e12 / 2.9e12 / 6.7e11 and PAT_s0 3.7e12 / 5.7e12 / 1.9e12; failed or stopped:
 PAT_s2 2.3e12 / 3.8e12 / 1.2e12, PAT_s3 4.1e11 / 8.1e11 / 9.2e10, ANS_s0 6.5e12 / 7.1e11 / 1.4e12, ANS_s1 1.6e12 / 2.9e11 / 1.6e11.

## Version 4 (code: `docs/answer_v4.patch`, merged once WORD2_s0 has ended)
Why: bar (a) on the runs' own lives is 0.84 / 0.72 (word_2 / word_3, N 64; N 300: 0.85 / 0.73; learn/fwd ~0.12 once the clip means are counted; the log says 0.07-0.08 without them). Taking parts out of that hand-written rule (CONTROL,
`scripts/answer_rule_parts.py`, 24 validation lives, word_2 / word_3 / word_7): full 0.840 / 0.735 / 0.465; sources not centred 0.809 / 0.679 / 0.362;
shared dopamine instead of own error 0.812 / 0.704 / 0.366; neither centred nor scaled, shared dopamine 0.773 / 0.573 / 0.236.
Changes, all evolvable, both local:
1. A source sends (state - adapt x its own running mean) x (its running variance)^(-scale/2). `adapt` and `scale` are two new genes (0 to 1, start 0.5). No weight or bias changes.
   This is slow neuron state, declared as such: it changes a source's effective gain without a policy decision and stays (fixed) in the frozen net. Input channels adapt too.
   Mean = running average of clip means; variance = running variance of clip-END states. The idea was taken from the hand-written rule. Finals are also scored with both genes off.
2. New observation for synapses and gate: dopamine minus the HN's own vote (0 for HNs that do not vote).
P 384 + 11 genes. Forward ops 2E + 7N + 2D per step (was 2E + 5N); the new observation and adaptation are counted in the learning cost.
Hand-set policy (CONTROL, `scripts/answer_v4_hand.py`, 3 x 8 validation lives), old / both changes: word_2 0.611 / 0.690, word_3 0.423 / 0.481, patc_4_8 0.800 / 0.934. With `scale` on too: 0.663 / 0.444 / 0.837.
Runs WORD4_s0 (from WORD2_s0's final genome) and WORD4_s1 (from WORD2_s1's), but with adapt and scale set to 0.5, so the start is not the WORD2 genome unchanged; the seeds have different ancestors and are reported separately. Bar (a) is rerun on their own TEST lives. gsc_g5 words are scored only after all finals are fixed. Same tasks, budget, iterations and pass rule as WORD2.

## GROW runs: tasks where size pays (version 5 rules, P + genes 413)
Bar (a), 10,000 clips, N 64 / 300 / 1000 (CONTROL): word_7 0.542 / 0.566 / 0.565; pat_2_100 0.803 / 0.880 / 0.901; pat_2_300 0.634 / 0.692 / 0.713. Size pays on many random patterns, hardly on short speech.
Transfer (validation, 8 lives, 4,000 clips, never evolved on these): WORD2_s0 it ~80 (genes 0.5) pat_2_30 0.811, pat_2_100 0.664; WORD4_s1 it ~29 0.960 / 0.752. N 64 in all, E ~6,000: nearly every HN is linked to every source.
Audit of the first version: FAIL (growth out of reach: DIVIDE +3 gave no division; size did not pay for that genome). Changes, version 5 (`docs/answer_v5.patch`):
1. When an HN WIREs, the policy also sets the mean and spread of the new synapses' weights (two new outputs, seen from the HN's own observations; before: always 0). P 402 + 11 genes.
   Why (hand-set policies, CONTROL, `scripts/answer_size_hand.py`, pat_2_100, 4,000 clips, 8 validation lives): version 4, N 64 / 300 / 1000 with nearly all HNs voting 0.729 / 0.737 / 0.729.
   Version 5, silent HNs wired once with random weights, a minority voting: N 64 0.761, N 300 0.825, N 1000 0.857 (best of the settings tried). So size can pay inside the game; evolution has to find it.
2. The start genome's DIVIDE offset is raised by 4 (an ordinary weight, free to evolve back). N of six perturbed start genomes at +0: 64-66; +4: 124-290; +5: 343-3,660; +6: 16,432-39,472.
Run GROW_s0 (GROW_s1 later, from WORD4_s1's final genome, same flags, --seed 51; reported separately; WORD4_s0 is NOT run):
`python -m evo_devo_net.answer.es --tasks pat_2_30,pat_2_100,word_3 --clips 3000 --max-ops 3e9 --lives 4 --div-up 4 --pairs 16 --iters 60 --workers 2 --seed 50 --init runs/answer/WORD2_s0_final.npz --out runs/answer/GROW_s0`
Declared before launch, on TEST lives: LEARNS = final above both the start genome and its unchanged parent (WORD2_s0 final, padded) by 0.03 on every task, and within 0.05 of chance with the wrong dopamine on every task.
GROWS = mean final N above P + genes on at least one task AND on that task the final genome beats itself with DIVIDE switched off (its offset at -60; same lives, same op budget).
PASS = LEARNS, GROWS and above bar (a) (same lives, 3,000 clips) at N 64 and at the net's own N, in both seeds. One seed alone supports no claim. All checks use 4 lives per development, as the run.
Audit: PASS. Before evolution DIVIDE on / off scores (4 validation lives): pat_2_30 0.881 / 0.849, pat_2_100 0.656 / 0.656, word_3 0.647 / 0.633; learn/fwd 2.0 (at the bound) on the pattern tasks.

## WORD2 results (old rules, TEST, 80 lives each)
| | start patc_4_8 / word_2 / word_3 | final | wrong dopamine word_2 | bar (a) N 64 |
|---|---|---|---|---|
| s0 | 0.801 / 0.701 / 0.551 | 0.982 / 0.767 / 0.610 (N 65-66) | 0.497 | 0.986 / 0.841 / 0.719 |
| s1 | 0.367 / 0.669 / 0.450 | 0.699 / 0.768 / 0.581 (N 64) | 0.505 | 0.983 / 0.838 / 0.722 |

LEARNS 2/2, PASS 0/2 (below bar (a) on words). Learn/fwd 1.3-2.0, N/P 0.17. gsc_g5 words not scored.

## WORD4_s1 result (version 4 rules, TEST, 80 lives; one seed, supports no claim)
patc_4_8 / word_2 / word_3: start 0.741 / 0.774 / 0.573, final 0.873 / 0.799 / 0.621 (N 64, learn/fwd 0.83-2.0), wrong dopamine word_2 0.493, bar (a) N 64 0.977 / 0.837 / 0.717 (learn/fwd 0.12-0.26). LEARNS, does not pass.
GROW_s1 was STOPPED at iteration 3 (launch mistake): +4 on DIVIDE gave this genome no division (N 64-67), so growth could not be selected. N of six perturbed start genomes: +5 65-69, +6 69-76, +7 79-127, +8 168-80,945.
Relaunched as GROW_s1b with --div-up 7.5: a changed run, not the declared one. GROW_s1's log is kept.

## GROW_s0 result: FAILED (TEST, 40 lives)
pat_2_30 / pat_2_100 / word_3: start 0.870 / 0.675 / 0.626 (N 148-213), final 0.937 / 0.704 / 0.590 (N 88-107, 78-87 of them voting). word_3 fell, pat_2_100 missed its margin (+0.029), N shrank (and was below P from the start): neither LEARNS nor GROWS.
Guess at the reason, not shown: nearly all HNs vote, so there are no silent feature HNs, and these tasks can be answered well enough by weighted sums of the inputs.

## DEEP runs (version 5 rules, now in `evo_devo_net/answer/`): tasks where silent HNs should pay, from random policies
New task `patl_<C>_<K>_<d>`: as pat_, but the K prototypes lie in d random directions of the 40 channels, so weighted sums of the inputs reach only about 0.63 (patl_2_12_3) and 0.57 (patl_2_30_4), fitted with the true labels (auditor's CONTROL, 30 lives, TEST; pat_2_8 1.000).
patl_2_30_4, 3,000 clips: genomes that let all HNs vote 0.634 (WORD4_s1, N 64), 0.613 (GROW_s0, N 94) (validation, 8 lives); hand-set policy (CONTROL) N 64 / 300 / 1000 0.663 / 0.684 / 0.726;
bar (a) (CONTROL, TEST) 0.717 / 0.757 / 0.770.
`python -m evo_devo_net.answer.es --tasks pat_2_8,patl_2_12_3,patl_2_30_4 --clips 2000 --max-ops 2e9 --pairs 16 --iters 100 --workers 2 --seed 60 (61) --out runs/answer/DEEP_s0 (_s1)`
Random policies at the start (48, best by validation), 8 lives. Declared before launch, on the run's TEST lives: LEARNS = final above the start genome by 0.03 on every task,
above the weighted sum + 0.03 on both patl tasks, and within 0.05 of chance with the wrong dopamine on all three.
GROWS = mean N above P + genes (413) on at least one task, and there better by 0.03 than itself with DIVIDE off (offset -60), same lives and budget. Reported too: voters and silent HNs, score with silent HNs cut.
PASS = LEARNS, GROWS and above bar (a) (same lives, 2,000 clips) at N 64 and at its own N, in both seeds. That silent HNs are needed is not proven (all-voting nets reach 0.63 on patl_2_30_4).
Audit: PASS. The 48 random starts have N 18-212.

## STOPPED, UNFINISHED (user direction 2026-12-31: many more tasks, standard ones, and moving agents)
DEEP_s0 at it 19: validation 0.805 / 0.679 / 0.528, N ran up to ~14,600 (voters ~6,500) without a gain on patl_2_30_4 (0.528). GROW_s1b at it 34: 0.993 / 0.755 / 0.607 (N 120-145). Both have no TEST and support no claim.

## MANY: one genome evolved on many standard tasks (version 6)
Tasks: 22 standard ones (`tasks2/standard.py`) and 12 moving-agent ones (`answer/envs.py`, compiled, checked step by step against gymnasium / minigrid in tests/test_envs.py;
FrozenLake, T-maze, DarkRoom and foraging have no such check).
First scores, genomes unchanged, 3,000 clips, 3 seeds, TEST. GRU H 64: backprop with the right answers, the same clips once. Rule: CONTROL, random net N 300 + hand-written reward rule.

| task | answers | most frequent | WORD4_s1 | WORD2_s0 | rule | GRU backprop |
|---|---|---|---|---|---|---|
| iris | 3 | 0.378 | 0.793 | 0.622 | n/a | 0.928 |
| wine | 3 | 0.386 | 0.932 | 0.909 | 0.955 | 0.939 |
| cancer | 2 | 0.641 | 0.941 | 0.923 | 0.953 | 0.953 |
| digits | 10 | 0.120 | 0.130 | 0.202 | 0.812 | 0.949 |
| arrow | 3 | 0.394 | 0.267 | 0.297 | 0.613 | 0.552 |
| gunpoint | 2 | 0.507 | 0.596 | 0.444 | 0.842 | 0.984 |
| motions | 4 | 0.250 | 0.675 | 0.617 | 0.875 | 0.950 |
| vowels | 9 | 0.238 | 0.341 | 0.516 | 0.987 | 0.971 |
| leaf | 6 | 0.227 | 0.185 | 0.147 | 0.539 | 0.623 |
| wiimote | 10 | 0.100 | 0.093 | 0.167 | 0.327 | 0.613 |
| power | 2 | 0.501 | 0.528 | 0.501 | n/a | 0.967 |
| xor | 2 | 0.507 | 0.506 | 0.491 | 0.566 | 1.000 |
| parity3 | 2 | 0.501 | 0.555 | 0.560 | 0.721 | 0.499 |
| match | 2 | 0.513 | 0.491 | 0.479 | 0.542 | 0.514 |
| recall | 4 | 0.256 | 0.318 | 0.503 | 0.848 | 1.000 |
| order | 2 | 0.504 | 0.500 | 0.501 | 0.867 | 1.000 |
| tmaze | 2 | 0.509 | 0.772 | 0.737 | 1.000 | 1.000 |
| appliance | 10 | 0.100 | 0.107 | 0.140 | 0.483 | 0.560 |
| mnist | 10 | 0.115 | 0.096 | 0.148 | 0.589 | 0.889 |
| fashion | 10 | 0.107 | 0.080 | 0.335 | 0.641 | 0.765 |
| gsc | 35 | 0.043 | 0.031 | 0.033 | 0.094 | 0.442 |
| shd | 20 | 0.054 | 0.045 | 0.080 | 0.270 | 0.587 |

Version 6 changes to the game:
1. Moving agents: the voted answer is the action. State kept within an episode, 2 net steps per environment step. The reward a step learns from = reward + gamma x mean vote of the next chosen action
   (0 at the end of an episode), gamma a gene; dopamine = that minus its running mean, as before. It arrives one step later and is broadcast; nothing flows back through the net.
2. A source gate: the policy (3 genes: offset, |state now|, |clip mean|) decides which sources let their synapses be called.
3. A synapse call is computed as HN part + source part + synapse part: identical nets (checked, 4 cases), learning cost about halved.
4. Over the learning bound a step does no learning and no bookkeeping (before: slow averages still ran and could use up the whole bound on nets with many inputs).
Runs: `python -m evo_devo_net.answer.es --tasks <26 training tasks> --sample 8 --clips 1500 --steps 6000 --lives 2 --n-val 300 --max-ops 2e9 --pairs 16 --iters 200 --workers 2`
MANY_s0: --seed 70 --init WORD4_s1_final --div-up 6; MANY_s1: --seed 71, from random policies. Every iteration draws 8 of the training tasks; ranks per task, averaged.
Training: iris cancer digits arrow gunpoint motions leaf wiimote power appliance mnist gsc xor match recall tmaze | lake cliff cartpole mountaincar acrobot empty8 fourrooms tmaze darkroom forage.
Held out, scored once at the end: fashion vowels wine order parity3 shd | taxi doorkey6.
In the code's names: training std_iris std_cancer std_digits std_arrow std_gunpoint std_motions std_leaf std_wiimote std_power std_appliance std_mnist std_gsc std_xor std_match std_recall std_tmaze
env_lake env_cliff env_cartpole env_mountaincar env_acrobot env_empty8 env_fourrooms env_tmaze env_darkroom env_forage; held out: `standard.HELD`, refused by es.py.
The split was chosen after the table above was seen (older genomes' TEST on the held-out standard tasks). std_gsc has 28 words from now on: the 7 held-out words of gsc_g5 are left out (the table's gsc row has all 35).
Agents: score = mean return of the episodes that END in the last quarter of the life; no such episode, or steps not lived because the op budget ran out: the task's worst return (`envs.WORST`).
Wrong dopamine for agents: that of a random earlier step (up to 512 back). Known flaw: an HN that JOINs after an action is treated in the next learning step as if it had voted for it.
gamma x next vote together with "dopamine minus own vote" is an error like that of SARSA: designed by us, not found by evolution (its weight and use evolve). Finals are also scored with gamma 0.
Learning at the 2.0 bound (agents skip about half their steps there) is backprop-level cost and is reported as such.
Declared before launch, TEST, final genome: LEARNS = above both the start genome and (MANY_s0) the unchanged WORD4_s1 genome on at least 20 of 26 training tasks and at least 6 of 8 held-out ones,
by 2 standard errors (lives and test-set size both counted) on at least half of each, AND with the wrong dopamine no better than chance / random by 2 SE on at least 30 of 34.
PASS = on more than half of all 34 tasks at or above backprop with the same experience AND 2 SE above chance / random there. Bars, to be run: GRU at 1,500 clips; for agents a backprop actor-critic with the same
6,000 steps, first shown to solve the tasks with a larger budget. Seeds reported separately.
Launched 2026-12-31: es.py --tasks std_iris,std_cancer,std_digits,std_arrow,std_gunpoint,std_motions,std_leaf,std_wiimote,std_power,std_appliance,std_mnist,std_gsc,std_xor,std_match,std_recall,std_tmaze,env_lake,env_cliff,env_cartpole,env_mountaincar,env_acrobot,env_empty8,env_fourrooms,env_tmaze,env_darkroom,env_forage --sample 8 --clips 1500 --steps 6000 --lives 2 --n-val 300 --max-ops 2e9 --pairs 16 --iters 200 --n-test-dev 5 --workers 2 --seed 70 --init WORD4_s1_final.npz --div-up 6 (MANY_s0); --seed 71 (MANY_s1)

## STOPPED: MANY_s0 at it 50, MANY_s1 at it 189 (old rules, no TEST, do not count)
s1 (random start) stayed at chance on nearly every task for 175 iterations.

## VERSION 7: genome = shared policy + rules of the game, scored on short training after development at fixed total cost (user direction 2026-12-31)
P = 545 policy weights + 58 genes, all in one vector, all evolved together by the ES. Start N 64 (gene n0), no cap on N. N/P is about 0.1 at the start: far from the goal N >> P.

**Evolves (genes, `G0` in game.py explains each):** reward (trace: steps seen by moving agents; trace_clip: across clips; base_rate, base, neg: global dopamine; own, local: local dopamine;
gamma; curious), selfish synapses (cap), learn_max (at most 1x forward), n0, div_off, die_off, cut_off, type_off, call rates, WIRE number and offers, near, step_off, w_max, HN (leak, 4 response curves,
adapt, scale, spiking share and threshold), votes (noise, vote_mean, vote_pow, join_said), ticks, messages (2 kinds x 4 routes: forward, backward, near, all; by_weight; rounds), length of development
(dev, dev_steps), training after it (lr, batch, gain, explore).
**Logic of reward = part of the shared policy:** RA/RB/RC (global dopamine from 9 numbers), LA (dopamine as one HN sees it, from its own part and vote). Starts at 0 in no genome: random starts draw it.
**Messages:** what is said is decided by the shared policy (MA); backward messages make a backprop-like rule possible, nothing builds it in.
**Spiking HNs:** a type per HN, set at birth by a gene and changed by the policy's action TYPE. A synapse costs 1 op per spike, 2 per step from a graded HN.

**Still fixed, with the reason.** Size of the policy (4/8 hidden units), what an HN can observe, 2 message kinds: they set the length of the genome (to be opened next, see below). Limits on step size 10,
bias 5, leak 6, messages 5, dopamine 10: against number overflow only. Running variance starts at 0.1 replaced by the first step for the HNs of the start; HNs born later copy their parent or start at 0.1. Offsets -2 of the gate and of the spread of new weights, observation scales 0.2/0.3: the policy's own evolved bias and weights take their
place. The cap shrinks synapses in proportion: one form only. Trainer after development (Adam, clipping 1, for agents Q(lambda), 16 copies, 20 steps, gamma 0.99): the same for our nets and the GRU.

**Fitness on a task:** score averaged over three TOTAL costs: development + reward + learning + training. Unit: one training batch of a GRU with 16 units on that task; budgets 5, 15, 50 units. No limit on the number of
batches. A net whose development alone costs more scores a guess there (moving agents: the worst return). Standard tasks: accuracy. Moving agents: return of the best actions, 0 = random actions, after training by Q(lambda).
Tasks are weighted by how repeatable the differences between genomes are.
**Reported apart:** score before training (raw), every budget, N, N/P, learning cost; CONTROLS at the end: wrong dopamine, shuffled wiring. **Bar:** GRU at the same budgets, size, lr and exploration tuned per task
(`scripts/budget_bar.py`; the cost of that tuning is not charged to the GRU; the cost of the ES is reported beside our score).
**Held out:** the 8 old ones and 4 new tasks no genome of ours was selected on: std_most, std_ends, env_catch, env_repeat. Clean: std_most, std_ends, env_repeat (env_catch also tests the trainer). Two old genomes and one random policy were run once on std_most, one life pair of the same
on env_catch, to test the code; nothing was chosen from it.
**Known conflict:** a score at fixed total cost limits N: at 50 units about 1,200-2,700 HNs (auditor's estimate), N/P at most about 2-4.5. If N stays small the budgets grow in the next run.
