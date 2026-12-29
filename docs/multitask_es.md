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
