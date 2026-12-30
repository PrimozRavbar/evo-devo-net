#!/bin/bash
# waits for the seed 1 scores, then runs the declared CONTROLs for it, 3 at a time
cd "$(dirname "$0")/.." || exit 1
export OMP_NUM_THREADS=1
until grep -q RESULT runs/evo/ES_C_s1_score.log; do sleep 60; done
printf '%s\n' l96_40_8 l96_40_10 l96_20_8 gsc_g1 gsc_g2 | xargs -P 3 -I{} sh -c 'python scripts/evo_controls.py runs/evo/ES_C_s1 {} > runs/evo/CONTROL_s1_{}.log 2>&1 || echo FAILED {}'
echo done; grep RESULT runs/evo/ES_C_s1_score.log | cut -c1-500; tail -qn 3 runs/evo/CONTROL_s1_*.log | cut -c1-250
