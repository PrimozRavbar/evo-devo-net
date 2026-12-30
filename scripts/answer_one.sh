#!/bin/bash
# answer_one.sh <name> <es.py arguments>: runs one ANSWER HNs run to its end outside the 2 h limit of background tasks, resuming after a crash (at most 5 times)
cd "$(dirname "$0")/.." || exit 1
n=$1; shift
for k in 1 2 3 4 5; do
  grep -q "^DONE" runs/answer/$n.log 2>/dev/null && exit
  OMP_NUM_THREADS=1 python -m evo_devo_net.answer.es "$@" --out runs/answer/$n > /dev/null 2> runs/answer/$n.err
done
grep -q "^DONE" runs/answer/$n.log || echo "FAILED: stopped 5 times" >> runs/answer/$n.log
