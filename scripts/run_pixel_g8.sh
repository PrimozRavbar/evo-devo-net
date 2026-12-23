#!/bin/bash
# Pixel batch 3 idea 2 (--elig-obs 1, --tg 2000). Run only after "go".
# pre: falsifier, 2 seeds x 2 workers = 4 processes. es: ES gate, 2 seeds x 2 workers = 4 processes.
# ES gate (declared): PASS if centre >= 10 at it 14 in both seeds AND centre axons not falling (it14 >= it0)
#   AND ratio_cum below the G1+G2 base 1.50 (s0) / 1.37 (s1).
set -e
cd "$(dirname "$0")/.."
G12="--env minatar --morph 1 --hidden 11 --multi-divide 1 --norm 1 --bundle 24 --sched birth2 --det 2 --wire-recv 1 --sensor-passive 1 --act-softmax 3 --motor-tile 8 --sensor-code pm1"
G8="$G12 --elig-obs 1 --tg 2000"
if [ "$1" = "pre" ]; then
  for S in 0 1; do
    python scripts/precheck_pixel_g8.py $G8 --init-scale 3 --rs-init 64 --seed $S --workers 2 > runs/pixel_g8_pre_s$S.log 2>&1 &
  done; wait
  grep -h "^ARM\|^RESULT" runs/pixel_g8_pre_s*.log
elif [ "$1" = "es" ]; then
  for S in 0 1; do python train_genome.py $G8 --es elite_ga --eval-seeds 8 --sigma 0.05 --init-scale 3 --rs-init 64 \
      --pairs 16 --iters 15 --workers 2 --seed $S --log runs/pixel_g8_es_s$S.log --ckpt checkpoints/pixel_g8_es_s$S > runs/pixel_g8_es_s$S.out 2>&1 & done; wait
  for S in 0 1; do grep "^it 0 \|^it 14 " runs/pixel_g8_es_s$S.log | cut -c1-220; done
fi
