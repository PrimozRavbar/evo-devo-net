MULTI-TASK ES WITH EVOLVING GAME (USER 2026-12-29: genomes across tasks / versions, games evolve jointly). DRAFT, audits pending.
STEP 1, START GENOME (scripts/start_search.py; no learning, no TEST, no held-out task). gsc_best was evolved on all 35 words, so it cannot give a clean
 held-out claim, and it scores 0 on every running task. Instead 300 random policies x 5 tasks (cheetah_fb, cheetah_fb_pos, walker_fb, gsc_g1,
 gsc_g2) x 2 seeds; mean rank over tasks; top 8 on 10 fresh seeds; start = best mean rank there. By score only.
 Reading: a policy MOVES on a running task if its mean return is >= +1 (300 steps) with p <= 0.05 / 24 (8 policies x 3 tasks); smaller mean returns count as 0 in the ranks (jitter); start under 2.0
 learn/fwd_dev on every task. If none of the 8 moves on any running task, the
 ES still starts, but its running part begins on a plateau and this is said.
STEP 2, ES. Members: cheetah_fb, cheetah_fb_pos, cheetah_fb_body, walker_fb, gsc_g1, gsc_g2, gsc_g3, gsc_g4. Score = mean over members of the candidate's RANK
 inside its iteration (ties averaged), so no member dominates and no PPO reference is needed. 2 evaluation seeds. Look and range on at the start,
 gg-sigma 0.2, max-learn 2.0. Arms: G = game gene on; F (CONTROL) = the same with the game fixed. 2 seeds each first, then more seeds.
 The rule for "learned", "transfers" and "evolving the game helps" is written after step 1 and before any launch.
HELD OUT, never in an ES score or a choice: gsc_g5, cheetah_fb_newbody, ant_fb, hopper_fb, Craftax-Classic.
AUDIT 2026-12-29: tasks PASS (merged); search PASS after its two edits (in). Before the ES launch: rank score with a small dead band (0.1) on running tasks,
 raw scores logged, more than 2 seeds on running tasks. LEARNED = final above start on fresh seeds, per member, tested over ES runs. TRANSFERS = held-out tasks
 scored once, after all finals are fixed; final above BOTH the start genome and matched sparse random nets, Holm over tasks, yoked twins too; gsc_g5 and newbody
 are near, ant and hopper far; random policies already ran on the held-out bodies (CHECK.log). GAME HELPS = G vs F with the same start, seeds, evaluations and one
 main measure fixed before (mean held-out gain); 2 seeds only screen, >= 4 pairs for a claim, a miss is "undecided"; ops and N per arm. All "from this start".
LAUNCH PLAN AND RULE (written 2026-12-29 before the start search has finished; audit pending). Rank score, dead band and seeds: a4afb70.
 COMMAND, arm G (arm F: the same line with --game-gene 0; --max-learn 2.0 in both), seed s, 60 iterations (~3.5 h each on 1 core at 212 s per iteration):
  python train_devnet.py --task xtask --xtasks cheetah_fb,cheetah_fb_pos,cheetah_fb_body,walker_fb,gsc_g1,gsc_g2,gsc_g3,gsc_g4 --xt-rank 1 --xt-dead 0.1
  --xt-loco-seeds 4 --sq-fit 600 --sq-val 300 --H 16 --W 16 --T-d 4000 --K 250 --hidden 8 --syn-head 1 --in-vec 1 --in-layout group --in-C 5 --in-cols 8
  --protect-io 1 --offer 8 --offer-tk 32 --tk-every 32 --look 1 --offer-range 1 --game-gene 1 --gg-sigma 0.2 --max-learn 2.0 --sigma 0.05 --pairs 4
  --ga-mu 4 --eval-seeds 2 --rs-init 0 --init-theta runs/multi/start_theta.npy --workers 1 --save-parents 1 --iters 60 --seed s --log runs/multi/ES_G_s<s>.log
 RUNS: G and F, seeds 0-3 (same start, ES seeds, members, evaluations); seeds 0 and 1 first. No stop check in between: all 8 run to full length and are reported.
 UNIT. For a task and a pair of genomes A, B on the same 10 fresh developments: these seeds DIFFER per ES seed and are
 shared by G, F and the start within one ES seed. W(A,B) = share of developments with A above B (ties 1/2; running returns
 within +/-0.1 count as 0 first). 0.5 = no difference. Tests: one-sided t over ES runs of W - 0.5, never over nets.
 LEARNED (per arm, 4 runs): mean over the 8 members of W(final, start), p <= 0.05; "learned across tasks" only if the mean over the 4 running members AND
 the mean over the 4 speech members pass, each at p <= 0.05. The single members are reported, not claimed.
 TRANSFERS (per arm and held-out task, 4 runs): W(final, start) AND W(final, final's sparse random net) both > 0.5 with p <= 0.05, Holm over the 4 tasks.
  gsc_g5, newbody = near; ant, hopper = far. Held-out tasks are scored once, after ALL finals are fixed (8 finals).
 WIRING: W(final, its yoked twin) in the same way on the members; without it "the grown wiring matters" is not said. No try-and-keep in the game = untested.
 GAME HELPS: main measure = mean W(G final, F final) over the 4 held-out tasks, same ES seed paired, 4 pairs, one-sided p <= 0.05; else "undecided" (or
 "worse" if significant the other way). Ops, N and learn/fwd_dev per arm next to it: "at the same evaluations, not the same cost".
 Final genome = last top parent; must be under 2.0 learn/fwd_dev on every member, else the best saved parent that is (latest iteration first, then ES rank); none = the run failed.
 All claims hold "from this start genome"; every speech group has its own ridge readout; N <= 256 in the start game, N >> P not met.
 Audit 2026-12-29: merge PASS, launch PASS with these edits (in). lifelong = 1 in an evolved game: W against sparse / yoked on running tasks is "not like for
 like", no claim. A miss is "undecided", never "does not transfer" (power ~17% for a true gain of 0.5 sd at the strictest Holm step). Rank score is not
 progress: raw scores and the share of running values outside +/-0.1 are read from the logs. multitask_score.py: NOT usable yet (members-only mode, W, Holm,
 eligibility fallback, seeds per run missing); fixed and audited before any scoring.
