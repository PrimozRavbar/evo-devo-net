# SMOKE (pipeline + timing only), 2 ES iterations, --task seqcls --tasks shd,gsc, game gene, real fitness sizes.
cd /home/user/evo-devo-net
OMP_NUM_THREADS=1 python train_devnet.py --task seqcls --tasks shd,gsc --H 16 --W 16 --R 4 --FI 16 --K 100 --T-d 2000 --WIN 10 \
 --in-cols 16 --IN0 0.5 --W-WIRE 1.0 --DW 0.5 --WMAX 2.0 --hidden 8 --syn-head 1 --syn-hidden 4 --gate 1 \
 --gate-syn 1 --in-vec 1 --in-gate 1 --in-layout group --in-C 5 \
 --game-gene 1 --init-theta runs/devnet/CLGRP_charlm_screen_s0_theta.npy --rs-init 0 \
 --sigma 0.15 --pairs 6 --ga-mu 4 --eval-seeds 1 --sq-fit 600 --sq-val 300 --iters 2 --workers 2 --seed 0 \
 --log runs/seqcls/SMOKE3_sq_s0.log
