LOOK AGAIN LATER (--look 1; code evo_devo_net/devnet/look.py; design docs/games_batch_variety.md game 1). Code audited 2026-12-28: PASS.
TRY-AND-KEEP plus: every held synapse keeps one policy-written number m, and the policy chooses in how many calls it looks at
 that synapse (or draws candidates) again: 1, 2, 4, 8 or 16. Start value 4, movable by ES. No fee, no bonus. P 348.
Measured before training (learn/fwd_dev, 8 random policies, GSC 16x16): TRY-AND-KEEP 1.404 | interval 1: 1.486, 4: 0.665, 16: 0.441.
 32x32 (2 policies): 1.461 | 1.484 | 0.666 | 0.410: no fall with N at a fixed interval. Longer intervals also leave fewer synapses.

Honest cost (auditor, real genomes, interval 4): 0.671 (was 1.565) and 0.653 (was 1.443); about two thirds of the saving is rarer
 candidate draws, not fewer synapses. Fixed game rule to know: a new synapse is due at the next call (one early look is forced).

ES SCREEN (written before launch; rule corrected by the auditor). Same command as the long GSC runs plus --look 1: start
 runs/trykeep/gsc_best_theta.npy with the new part appended, 120 iterations, ES seeds 2-5, logs runs/trykeep/ES_gsc_look_s2..s5.log.
 Reference: the unchanged game, ES_gsc_long_s2..s5.log (s4, s5 are new runs for this comparison). 4 runs per game.
 Score: final genome of each run chosen on validation, the same 10 development seeds, TEST; difference tested over RUNS, not nets.
 (a) COST: learn/fwd_dev of every scored net < 1.0. The start already meets it (0.67), so this only checks that ES does not drift
     back to short intervals; the interval distribution is logged.
 (b) SCORE, look - long: "not worse" if the one-sided 95% lower bound is above -0.05; "worse" if the one-sided 95% upper bound is
     below 0; otherwise "undecided".
     If both hold (a small but certain loss), the verdict is "worse" and "the same result for less" may not be said.
     Welch test over run means (separate evolutions); paired bounds printed, not used.
     Declared: ES_gsc_long_s2 / _s3 are scored on the same 10 TEST seeds in SCORE_gsc_long.log before this comparison is run.
 (c) MEMORY: final above mperm and above mzero, paired p <= 0.05, in every run -> "this genome depends on m", never "memory improves
     the game". Printed with looks per synapse; losing means little unless that is well above 1 (~1.4 at interval 4).
 "The same result for less" may be said only if (a) holds and (b) is "not worse".
Audit 2026-12-28 21:36 UTC, before launch: PASS (merge, launch, scoring). With a run sd of 0.03, equal games give "not worse" only
 62% of the time and "undecided" 33%: "undecided" may not be reported as "same". Valid for this start genome and these 10
 development seeds. (a) covers every net scored in steps a and b; quote the learn/fwd_dev range of the ES logs beside it. Check
 that the s2 / s3 finals equal those in SCORE_gsc_long.log. No game code change until scoring ends.
