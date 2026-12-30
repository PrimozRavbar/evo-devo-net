#!/bin/bash
# game ANSWER HNs: seeds in turn, each resumed from its checkpoint after a crash (at most 5 times); logs pushed by keep_alive.sh
cd "$(dirname "$0")/.." || exit 1
mkdir -p runs/answer
for s in "$@"; do
  for k in 1 2 3 4 5; do
    grep -q "^DONE" runs/answer/ANS_s$s.log 2>/dev/null && break
    OMP_NUM_THREADS=1 python -m evo_devo_net.answer.es --seed $s --workers 3 --out runs/answer/ANS_s$s > /dev/null 2> runs/answer/ANS_s$s.err
  done
  grep -E "TEST|DONE" runs/answer/ANS_s$s.log | cut -c1-330 || { echo "FAILED seed $s"; tail -3 runs/answer/ANS_s$s.err; }
done
