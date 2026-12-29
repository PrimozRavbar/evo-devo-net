MULTI-TASK ES WITH EVOLVING GAME (USER 2026-12-29: genomes across tasks / versions, games evolve jointly). DRAFT, audits pending.
STEP 1, START GENOME (scripts/start_search.py; no learning, no TEST, no held-out task). gsc_best was evolved on all 35 words, so it cannot give a clean
 held-out claim, and it scores 0 on every running task. Instead 300 random policies x 5 tasks (cheetah_fb, cheetah_fb_pos, walker_fb, gsc_g1,
 gsc_g2) x 2 seeds; mean rank over tasks; top 8 on 10 fresh seeds; start = best mean rank there. By score only.
 Reading: a policy MOVES on a running task if its mean return is >= +1 (300 steps) with p <= 0.05 / 8. If none of the 8 moves on any running task, the
 ES still starts, but its running part begins on a plateau and this is said.
STEP 2, ES. Members: cheetah_fb, cheetah_fb_pos, cheetah_fb_body, walker_fb, gsc_g1, gsc_g2, gsc_g3, gsc_g4. Score = mean over members of the candidate's RANK
 inside its iteration (ties averaged), so no member dominates and no PPO reference is needed. 2 evaluation seeds. Look and range on at the start,
 gg-sigma 0.2, max-learn 2.0. Arms: G = game gene on; F (CONTROL) = the same with the game fixed. 2 seeds each first, then more seeds.
 The rule for "learned", "transfers" and "evolving the game helps" is written after step 1 and before any launch.
HELD OUT, never in an ES score or a choice: gsc_g5, cheetah_fb_newbody, ant_fb, hopper_fb, Craftax-Classic.
