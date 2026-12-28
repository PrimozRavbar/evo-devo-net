LOOK AGAIN LATER (--look 1; code evo_devo_net/devnet/look.py; design docs/games_batch_variety.md game 1). DRAFT, audit pending.
TRY-AND-KEEP plus: every held synapse keeps one policy-written number m, and the policy chooses in how many calls it looks at
 that synapse (or draws candidates) again: 1, 2, 4, 8 or 16. Start value 4, movable by ES. No fee, no bonus. P 348.
Measured before training (learn/fwd_dev, 8 random policies, GSC 16x16): TRY-AND-KEEP 1.404 | interval 1: 1.486, 4: 0.665, 16: 0.441.
 32x32 (2 policies): 1.461 | 1.484 | 0.666 | 0.410: no fall with N at a fixed interval. Longer intervals also leave fewer synapses.

ES SCREEN (written before launch). Same command as the long GSC runs plus --look 1: start runs/trykeep/gsc_best_theta.npy with the
 new part appended, 120 iterations, ES seeds 2 and 3 (paired with ES_gsc_long_s2 / _s3). Logs runs/trykeep/ES_gsc_look_s2.log, _s3.log.
 Score: as the long runs (final genome chosen on validation, 10 development seeds, TEST).
 (a) COST: learn/fwd_dev of every scored net < 1.0. (b) SCORE: mean over the 2 runs not more than 0.02 below the long runs' mean.
 (c) MEMORY: final above mperm and above mzero, each paired p <= 0.05, in both runs.
 PASS = (a) and (b): the same result for less. (c) is reported separately and decides only whether the memory m is used.
 2 seeds, one start genome: a PASS is a screen, not a claim.
