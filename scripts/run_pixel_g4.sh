#!/bin/bash
# Pixel batch 2: corr pre-check (CONTROL measurement, no learning) and G4 ES gate (--sensor-code 01). Run only after "go".
# corr: 4 runs (pm1/01 x seeds 0/1) x 1 worker = 4 processes. es: 2 runs x 2 workers = 4 processes.
# G4 gate (declared): PASS if centre >= 10 at it 14 in both seeds AND centre_axons(it14) >= centre_axons(it0).
set -e
cd "$(dirname "$0")/.."
G12="--env minatar --morph 1 --hidden 11 --multi-divide 1 --norm 1 --bundle 24 --sched birth2 --det 2 --wire-recv 1 --sensor-passive 1 --act-softmax 3 --motor-tile 8"
if [ "$1" = "corr" ]; then
  for C in pm1 01; do for S in 0 1; do
    python scripts/precheck_pixel_corr.py $G12 --sensor-code $C --init-scale 3 --rs-init 64 --seed $S --workers 1 > runs/pixel_corr_${C}_s$S.log 2>&1 &
  done; done; wait
  grep -h "^RESULT\|^POOL" runs/pixel_corr_*_s*.log
elif [ "$1" = "es" ]; then
  for S in 0 1; do python train_genome.py $G12 --sensor-code 01 --es elite_ga --eval-seeds 2 --sigma 0.05 --init-scale 3 --rs-init 64 \
      --pairs 16 --iters 15 --workers 2 --seed $S --log runs/pixel_g4_es_s$S.log --ckpt checkpoints/pixel_g4_es_s$S > runs/pixel_g4_es_s$S.out 2>&1 & done; wait
  for S in 0 1; do grep "^it 0 \|^it 14 " runs/pixel_g4_es_s$S.log | cut -c1-200; done
fi
