#!/bin/bash
# CONTROL queue resumed on 1 thread (screen has priority): DoorKey, Memory, Crafter arms, then Waterworld GRU64 60 min
cd /home/user/evo-devo-net
xargs -P 1 -L 1 runs/explore_gap/run.sh < runs/explore_gap/jobs_resume2.txt
OMP_NUM_THREADS=1 python baselines/explore_gap.py --task waterworld --arm gru --rscale 10 --minutes 60 --seed 0 > runs/explore_gap/waterworld_gru64_60min_s0.log 2>&1
