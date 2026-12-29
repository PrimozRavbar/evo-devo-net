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
