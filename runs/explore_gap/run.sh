#!/bin/bash
# usage: run.sh task arm N rscale  (CONTROL gap check, 1 thread, 15 min; random arm 3 min / 500 episodes)
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd /home/user/evo-devo-net
M=15; [ "$2" = random ] && M=3
python baselines/explore_gap.py --task $1 --arm $2 --N $3 --rscale $4 --minutes $M --seed 0 > runs/explore_gap/$1_$2$3_s0.log 2>&1
