CHOOSE RANGE (--offer-range 1). USER approved 2026-12-29: each HN chooses how far away it looks for partners. Design audit 2026-12-29: PASS to build.
Why: the fixed distance rule of the offer draw is the best-supported cause of random partners beating grown ones on GSC
(RANGE_gsc.log: +0.032 / +0.015); on Waterworld whole-grid offers reach 63% of motors instead of 36%.
RULE. On top of TRY-AND-KEEP (works with and without --look 1). The policy's HN head gets ONE more output z, read at every call
 that draws candidates: s = 4^tanh(z); local box radius = round(4 s), long-range length = 4 s, both limited to 16
 cells at every grid size. So 1 to 16 cells, z = 0 is exactly today's draw. The HN still cannot pick a partner by place: it only sets the reach, then accepts or refuses
 each offered candidate from its local features as before. DIVIDE and all observations keep their radius.
 Start: weights of the new output 0, so the start is today's game; ES moves them. No bonus or fee for near or far.
 Cost: the extra output and every extra draw attempt are charged to the learn cost. No new observation.
 Logged: distribution of the chosen reach, mean partner distance.
TASKS: GSC and Waterworld.
P 334 (357 with look); N at most 256 at 16x16, so N >> P is NOT met there (a goal, reported).
CONTROLS for the ES screen: recorded reaches shuffled among HNs (does each HN's OWN choice matter, or only a wider average?), the same game with fixed range (runs exist), yoked, wperm, inswap, sparse random with own counts.
NOT claimed by a gain alone: that specific partners matter. That still needs yoked AND inswap beaten in every run.
ES screen, its rule, the ES score (600 or 8000 clips) and look on/off: written after SCORE_gsc_look and SCORE_gsc_fit, before launch.
Reading: if the logged reach stays near 4, "ES did not move it", never "range does not help". Candidates found per draw are logged by reach.
SIZE TEST (planned 2026-12-29, audit with the ES rule): finals evolved at 16x16 are also grown and scored at 32x32 (N 1024, ~3x P) and
 64x64 (N 4096, ~12x P), each against the sparse random net with its own counts. First measure memory and time of one 64x64 net.
ES PLAN (USER 2026-12-29, replaces GSC-only): game gene ON (try-and-keep, look, range are genes, start = today's game) and every genome
 scored on SHD plus GSC VERSIONS in every iteration: the 35 GSC words are split once, by a fixed seed, into groups; some groups are
 used in the ES score, one group is never used by ES. Final test: the same genome and game, unchanged, on the unused group, on full
 GSC and on SHD, against sparse random nets with its own counts and the yoked / inswap twins. Waterworld and Craftax: tested unchanged,
 joined to the ES score when an untrained or evolved genome gets above the trivial policy. Rule, numbers and cost: before launch, audited.
CODE AUDIT 2026-12-29 (b2db146): PASS, merged. Before any scoring: (a) each HN's OWN reach is isolated by yoked - yoked_reach (print it, not
 final - yoked_reach), with the twins' repairs and the reach spread between HNs in the same call round; no spread = the test says nothing.
 (b) Reach 16 finds fewer candidates (4.06 vs 4.69 per draw) and holds 13-19% fewer synapses: not a pure distance change.
 ES PLAN needs: K 250 as a gene choice (else today's game cannot be the start), the three switches as genes, R fixed at 4 or the range
 assert handled, scorers that accept game-gene runs, a fixed word split, per-task scaling by chance and reference, each task's own readout
 stated, game genes counted in P, cost of all tasks counted, and a CONTROL run with a fixed game, same tasks and evaluations. Only the
 unused word group shows transfer.
GAME GENE + TRY-AND-KEEP (builder 9f3b5d8, not audited or merged): tk, look, range are switches, K 250 is a choice, iteration 0 = today's game.
 P per genome 1081 if everything is counted (483 policy + 122 switches/constants + 476 rule-function numbers that do nothing under tk);
 start policy decoded 325-357. Scratch run without a log: 7 of 24 single mutations at gg-sigma 0.3 cost > 2x forward (0.34-8.08).
 Decided before any ES: genes without effect are not perturbed; learn/fwd_dev >= 2.0 on any task = ineligible (the USER's hard minimum;
 no other cost term); gg-sigma chosen from a logged measurement. Audit follows.
GAME GENE AUDIT 2026-12-29 (469b7d6): PASS, merged. P 435 = 357 policy + 78 gene numbers; N <= 256, N >> P NOT met at 16x16. The chosen FINAL genome
 must be < 2.0 learn/fwd_dev on every task. If the evolved game has no try-and-keep, "above yoked" is UNTESTED, not failed. Start look and range ON,
 gg-sigma 0.2. Still to audit before the ES: word split, score scaling, fixed-game CONTROL run, total cost.
