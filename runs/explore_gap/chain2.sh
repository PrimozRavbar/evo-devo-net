#!/bin/bash
# after the MiniGrid queue: Crafter gap check (2 parallel, 15 min/arm) + Waterworld GRU64 PPO 60 min (1 thread)
cd /home/user/evo-devo-net
while pgrep -f "xargs -P 2 -L 1 runs/explore_gap/run.sh" >/dev/null; do sleep 30; done
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
( python baselines/explore_gap.py --task waterworld --arm gru --rscale 10 --minutes 60 --seed 0 > runs/explore_gap/waterworld_gru64_60min_s0.log 2>&1 ) &
head -3 runs/explore_gap/jobs_crafter.txt | xargs -P 1 -L 1 runs/explore_gap/run.sh
tail -1 runs/explore_gap/jobs_crafter.txt | xargs -L 1 runs/explore_gap/run.sh
wait
