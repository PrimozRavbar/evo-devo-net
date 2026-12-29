#!/bin/bash
# restart_at_iter.sh <run name>...: stop each runs/evo run right after its next checkpoint; scripts/keep_alive.sh resumes it with the current code.
cd "$(dirname "$0")/.." || exit 1
for n in "$@"; do (
  c=runs/evo/${n}_ckpt.npz; m=$(stat -c %Y $c)
  while [ "$(stat -c %Y $c)" = "$m" ]; do sleep 5; done
  sleep 5; pkill -f "^python train_devnet.*runs/evo/$n.log"; sleep 3; echo "$(date -u) stopped $n at $(grep '^it' runs/evo/$n.log | tail -1 | cut -c1-6)"
  bash scripts/keep_alive.sh 2>&1 | grep "$n" ) & done; wait
