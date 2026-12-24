#!/bin/bash
# Pixel batch 1, G1 (wire_recv + sensor_passive + act_softmax B=3), MinAtar SpaceInvaders. Prepared; run only after "go".
# Step 1 (random-genome pre-check, no learning): FAIL if wired sensors p50 < 60/600, ratio_pool > 0.6, or < 8/64 genomes
#   with min-over-2-seeds score > 7.0, in either seed (see the "G1 seed S" lines).
# Step 2 (ES gate): 15 gens, seeds 0/1; PASS if centre >= 20 at gen 14 in both.
# 2 runs x 2 workers = 4 processes.
set -e
cd "$(dirname "$0")/.."
G1="--env minatar --morph 1 --hidden 11 --multi-divide 1 --norm 1 --bundle 24 --sched birth2 --det 2 --wire-recv 1 --sensor-passive 1 --act-softmax 3"
if [ "$1" = "precheck" ]; then
  for S in 0 1; do python scripts/precheck_minatar_var.py $G1 --init-scale 3 --rs-init 64 --seed $S --workers 2 > runs/pixel_g1_var_s$S.log 2>&1 & done; wait
  grep -h "^RESULT\|^G1" runs/pixel_g1_var_s0.log runs/pixel_g1_var_s1.log
elif [ "$1" = "es" ]; then
  for S in 0 1; do python train_genome.py $G1 --es elite_ga --eval-seeds 2 --sigma 0.05 --init-scale 3 --rs-init 64 --pairs 16 \
      --iters 15 --workers 2 --seed $S --log runs/pixel_g1_es_s$S.log --ckpt checkpoints/pixel_g1_es_s$S > runs/pixel_g1_es_s$S.out 2>&1 & done; wait
  for S in 0 1; do grep "^it 14 " runs/pixel_g1_es_s$S.log | awk -v s=$S '{print "seed", s, "it14 centre", $6, ($6 >= 20 ? "PASS" : "FAIL")}'; done
fi
