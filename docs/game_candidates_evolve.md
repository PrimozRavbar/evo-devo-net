GAME "CANDIDATES EVOLVE" (USER 2026-12-29: everything must evolve, candidates included; global connections; N/P and development are key). Not audited yet.
 --offer-range 2: the HN head (shared policy) sets, per HN and draw, the reach (1 cell to the whole grid) and the shares of 5 candidate kinds:
 near, far, global (any living HN), friend (partner of a partner), input. Start: equal shares, reach 4. All ops charged. No yoked twin yet.
 New genes (only with --offer-range 2): grid size x0.5-4 per side, aspect up to 4, growth time x0.5-4, attempts 2-16, candidates 4-32, pair spacing 8-64,
 input layout "space" (nearby rows read nearby channels). Code: devnet/reach.py, gamegene.py REGISTRY_EVO. Tests: tests/test_cands_evolve.py.
TASKS: tasks2/chaos.py, Lorenz-96 versions l96_<sites>_<forcing>: ES l96_40_8, l96_40_10, l96_20_8; held out l96_60_8, l96_40_12. Ridge readout, free run.
BARS: random nets with LOCAL partners and the same counts (not plain random), and a GRU by backprop. Report N/P with every result.
LAUNCH (written before any run). ES, everything evolves, start N ~2900, 2 seeds x 2 processes, 40 iterations (~12 min each):
 python train_devnet.py --task xtask --xtasks l96_40_8,l96_40_10,l96_20_8,gsc_g1,gsc_g2 --xt-rank 1 --sq-fit 600 --sq-val 300 --H 64 --W 64 --T-d 8000 --K 250
 --hidden 8 --syn-head 1 --in-vec 1 --in-layout space --in-C 5 --in-cols 32 --protect-io 1 --offer 8 --offer-tk 32 --tk-every 32 --look 1 --offer-range 2
 --game-gene 1 --gg-sigma 0.2 --max-learn 2.0 --sigma 0.05 --pairs 4 --ga-mu 4 --eval-seeds 1 --rs-init 0 --init-theta runs/l96/F_s0_mid_theta.npy
 --workers 2 --save-parents 1 --iters 40 --seed s --log runs/evo/ES_E_s<s>.log
 AUDIT 2026-12-29: framework, costs, task code, genes PASS; launch PASS after: dual ridge above N = fit steps (in), 40 iterations (in), start only when the
 older runs are done, final genome defined: the best of the last 4 parents by mean rank over members on 4 fresh developments; it is then compared on 10 OTHER
 fresh developments per member. N and grid size are logged per iteration: the score has no N term, so ES may also shrink the net; that is then reported.
 RULE. SCREEN, 2 seeds (no claim of significance from 2): final vs start genome on fresh developments, every member; PROMISING = both seeds above the start on
 the mean of the 3 L96 members and not below it on speech. Then more seeds. CLAIMS need >= 4 seeds, one-sided t over ES runs, p <= 0.05, Holm over tasks, on:
 held-out l96_60_8, l96_40_12, gsc_g5; against random nets with LOCAL partners (same N, E, inputs; settings tuned on other seeds), plain random nets, and a GRU by
 BPTT tuned on validation, with all costs (ES, development, readout, BPTT) side by side. Held-out tasks are scored once, after all finals are fixed.
 Reported with every result: N, P, N/P, learn/fwd_dev, connection length, kinds used. Known: start genome is poor on L96 (0.06-0.12 Lyapunov times; random 0.29,
 local random 0.67 at N 1000); first grown nets did not gain from N.
EVOLVED HN MODEL (USER: everything must evolve), --cell-k 1, game.cell_maker: every HN has k hidden states X, sends x = X @ gv; Z = I Ain + X Arec + (X U1)(I U2) + cb;
 X += clip(lam a) (act(Z) - X); I = weighted inputs + bias, a = leak, both set by the policy. Genes: k 1 / 2 / 4, act tanh / relu / sigmoid / spike, the numbers of
 the update. Start k 1 = the plain leaky tanh exactly. Recurrent input, observations, try-and-keep and readout all use x only (N features, not N k). Flops counted.
LAUNCH C: the LAUNCH command above + --cell-k 1, logs runs/evo/ES_C_s<s>.log, seeds 0 and 1, same RULE. It replaces ES_E_s0, which is stopped when C starts
 (at iteration ~2 of 40, before any result was looked at beyond iteration 0; its log stays) so that both seeds play the same game.
Audit of C (2026-12-29): FAIL as first committed, fixed: the old evolved neuron (nm_k) is off when --cell-k is on (its nets had no batched path: crash); --max-learn
 now divides by the forward of the PLAIN 8-flop HN (fwd_plain), so a dearer HN model cannot relax the limit; TEST fits with N + 1 <= T use float64.
Speed (same nets, round-off only, same counts): one evaluation 48 -> 22 s (l96_40_8), 38 -> 22 s (gsc_g1). ES_E_s0 took 2938 s for iteration 0 and was stopped before
 iteration 1 ended: no result. Run time of C: unknown until its first iterations; if it is over 24 h per seed, that is reported, the 40 iterations stay.
Re-audit after the fixes: PASS, launched 2026-12-29. Note: in ES_C logs quote the per-member learn/fwd_dev (plain-HN forward), not the ep / cum fields.

**--skip-costly 1 (ES bookkeeping, 2026-12-29, after ES_C_s1 it 13 / ES_C_s0 it 4; needs audit).** Why: one genome with N ~60,000 and K 25
(learn/fwd_dev far over the limit 2.0) took hours although it can never be selected. Change, same for both seeds: every genome plays its
first member; if learn/fwd_dev there is at or over --max-learn it is ineligible (as before) and does not play the others; otherwise the
others are played (and stopped once one is over). Only eligible genomes are ranked, so the ranks do not depend on which members an
ineligible genome happened to play; ineligible genomes come last, as before. No limit on N; the games, the policy and the costs counted for
what was played do not change. The runs switch at a checkpoint, between iterations.
Audit: PASS after one fix (a single eligible genome got NaN ranks; fixed, tested). Not exactly as before: without the ineligible genomes in
the ranking the order of the eligible ones can change, and with fewer than 4 eligible the ineligible ones follow in list order. The logged
cum cost, pop N and worst ratio of ineligible genomes can vary with timing. Switch: each run's log has a second config line and "resume ...
at it <k>" where --skip-costly 1 starts. Runs behind a claim (>= 4 seeds) use one rule from iteration 0.
RESULT ES_C_s0 (2026-12-30, final genome vs start, TEST, 10 developments, model time units / accuracy): l96_40_8 1.347 vs 0.147, l96_40_10 1.012 vs 0.129,
 l96_20_8 2.137 vs 0.508, gsc_g1 0.930 vs 0.896, gsc_g2 0.917 vs 0.876. Passes the screen for this seed. N 2,800 (start 3,010), P 402, N/P 7, learn/fwd_dev 0.74.
CONTROLS (scripts/evo_controls.py, 4 developments or nets): FAILED on Lorenz-96. Random nets with local inputs, same N, tuned by 60 random settings:
 2.152 / 1.575 / 3.201 vs grown 1.375 / 1.020 / 2.175. Recurrent weights 0: 1.571 / 1.131 / 2.111; partners redrawn 1.428 / 1.087 / 2.245; everything the policy
 placed shuffled over HNs 1.335 / 1.031 / 2.119. So the placement of links, leaks, biases and inputs adds nothing here; the gain over the start is the HN model and the
 statistics. The best random nets have NO recurrence and leak 1: with all sites visible the next state depends on the present one only, so this task needs no
 memory and cannot test grown dynamics. The GRU bar (0.417 / 1.386) is weak, not to be used as "beats backprop".
CONTROLS s0, speech (2 developments / nets, TEST): gsc_g1 grown 0.928, norec 0.842, near 0.925, shuffle 0.932, random local tuned (40 draws) 0.939; gsc_g2 0.920 / 0.774 /
 0.915 / 0.915 / 0.932. Recurrence helps speech, WHERE the policy puts it does not; tuned random nets are again as good or better (they had their own search, not
 counted against ES). FOUND: on every readout task the global dopamine is 0 during development: the HNs never get any signal about the task's goal, they only see
 the input stream. Task-specific placement can then not be learned within a life. Next batch: games with a reward signal in development.
RESULT ES_C_s1 (2026-12-30, final vs start, TEST, 10 developments): l96_40_8 1.324 vs 0.147, l96_40_10 0.990 vs 0.129, l96_20_8 2.121 vs 0.508, gsc_g1 0.929 vs 0.896,
 gsc_g2 0.918 vs 0.876. Passes the screen, so both seeds do. N 4,060 (start 3,020), P 348, N/P 11.7 (9.0 with game genes), learn/fwd_dev 0.80, max 0.82.
CONTROLS s1 (grown / norec / near / shuffle / random tuned): FAILED vs tuned random on 5/5. l96_40_8 1.297/1.443/1.281/1.105/2.338; l96_40_10 0.997/1.128/0.981/0.832/1.658;
 l96_20_8 2.176/2.359/2.141/2.045/3.357; gsc_g1 0.928/0.809/0.933/0.937/0.940; gsc_g2 0.919/0.749/0.927/0.922/0.935. Unlike seed 0, shuffling hurts on the three
 Lorenz-96 members (-0.19, -0.17, -0.13); on speech it does not.
PARTIAL VIEW (scripts/l96_partial_check.py, random nets, N 1000, TEST time units): seeing every 2nd site, best with memory 0.20, without 0.083; every 4th 0.20 vs 0.087:
 memory is needed there, unlike full view.
