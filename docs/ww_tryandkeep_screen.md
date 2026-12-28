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
 PASS (i): final - start >= 15, paired one-sided p <= 0.05, AND final mean > +85 (the blind wobble), in both runs.
 PASS (ii): final above zeroed input, yoked, wperm and layerswap, each p <= 0.05, in both runs.
 (i) without "above zeroed input" is reported as "a better blind policy", never as solving the task.
KILL POINT (resources only, not a verdict on the game): none; both seeds run to full length.
