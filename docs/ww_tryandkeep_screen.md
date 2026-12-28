# TRY-AND-KEEP on WATERWORLD: ES screen (written 2026-12-28 before any ES run; needs an auditor PASS)
2 seeds, 30 iterations, no new game rule; motor HNs are the only output, no trained head. Per seed S = 0, 1:
 OMP_NUM_THREADS=1 python train_devnet.py --task waterworld --H 16 --W 16 --T-d 4000 --K 250 --hidden 8 --syn-head 1
 --in-vec 1 --in-layout group --in-C 13 --in-cols 4 --n-seed-out 7 --n-val 2 --protect-io 1 --offer 8 --offer-tk 32
 --tk-every 32 --pairs 4 --ga-mu 4 --eval-seeds 8 --workers 1 --seed S --iters 30 --save-parents 1
 --init-theta runs/trykeep/ww_start_theta.npy --log runs/trykeep/ES_ww_sS.log
Known before launch: the start policy (best of 24 random ones by validation) is input-blind (motors reached from input: 0)
and scored +4.1 there, -20.2 on other seeds. Per-candidate se of a child - parent difference is ~14 return points, so
small gains are invisible to selection. learn/fwd_dev 1.80-1.88 (limit 2). ~4 h per run.
SCORING, TEST: 20 fresh developments x 5 fresh episodes (between-development sd 32.6, between-episode sd 16.8), the same for
start, final and every control. Final genome = best of the 4 last parents on 8 fresh validation developments.
 Blind reference (CONTROL): the known input-blind net of runs/closed/ww_gg_screen_s1 on the same TEST episodes.
 PASS (i): final - start >= 15, paired one-sided p <= 0.05, AND final mean above floor = max(85, blind reference mean) by a
 one-sided one-sample test over developments, p <= 0.05; in both runs.
 PASS (ii): final above zeroed input, REPLAYED input (recorded from another episode of the same net: same statistics, wrong
 moment), yoked, wperm and layerswap, each p <= 0.05; in both runs. "Uses its sensors" needs zeroed AND replayed beaten.
 (i) without that is reported as "a better blind policy", never as solving the task.
 layerswap: log the share of synapses on input->motor paths that could not move; above 50% "not beaten" says nothing.
 COST: any scored net with learn/fwd_dev >= 2 fails the hard minimum and is reported as such, whatever its return.
 A fail does not drop the game or the task (blind start, noisy selection). Both seeds run to full length.
Audit 2026-12-28: PASS to launch this command; the scoring script needs these changes and a re-audit before it reads TEST.
Re-audit of the scoring script (31330ee): PASS. When reporting: add the paired p of final vs blind reference; "PASS | COST FAIL" =
fails the hard minimum; if layerswap is flagged uninformative and not beaten, write "untested", never "connections do not matter".
