#!/bin/bash
# Safe to run at any time, also in a brand-new container: restores packages + data if missing, relaunches every
# listed run that is neither finished nor alive (same command, resumes from its checkpoint), commits and pushes
# logs + checkpoints. To add a run: add a `job` line. Usage: bash scripts/keep_alive.sh
cd "$(dirname "$0")/.." || exit 1
exec 9>/tmp/evo_keep_alive.lock; flock -n 9 || { echo "keep_alive already running"; exit 0; }
export OMP_NUM_THREADS=1
uptime
python -c "import torch, mujoco, numba, h5py, minatar, minigrid, crafter; from pettingzoo.sisl import waterworld_v4" 2>/dev/null || {
  echo "installing packages"
  pip install -q numba h5py scipy minatar minigrid gymnasium torch mujoco pygame-ce "pymunk<7" 2>&1 | grep -i "^error"
  pip install -q --use-pep517 crafter 2>&1 | grep -i "^error"
  pip install -q --use-pep517 --no-deps pettingzoo==1.24.3 2>&1 | grep -i "^error"; }
if [ ! -e data/shd/shd_T100_test_spk.npy ]; then echo "restoring SHD"; mkdir -p data/shd
  for f in train test; do [ -e data/shd/shd_$f.h5.gz ] || { curl -sSfL -o data/shd/$f.part https://zenkelab.org/datasets/shd_$f.h5.gz && mv data/shd/$f.part data/shd/shd_$f.h5.gz; }; done
  python -c "from evo_devo_net.tasks2 import shd; shd.data()"; fi
if [ ! -e data/gsc/gsc_mel40_test_y.npy ]; then echo "restoring GSC"; mkdir -p data/gsc/raw
  curl -sSfL https://storage.googleapis.com/download.tensorflow.org/data/speech_commands_v0.02.tar.gz | tar xz -C data/gsc/raw
  python -c "from evo_devo_net.tasks2 import gsc; gsc.data()"; fi

MAXP=4   # at most 4 processes (4 cores); later jobs wait and start when a core frees up
RUNF=()
job() {  # job <log> <finished-pattern> <unique process pattern> <stdout file> <command...>
  local log=$1 fin=$2 pat=$3 out=$4; shift 4
  for e in .log _ckpt.npz _theta.npy; do [ -e "${log%.log}$e" ] && RUNF+=("${log%.log}$e"); done
  if grep -q "$fin" "$log" 2>/dev/null; then echo "FINISHED  $log"
  elif pgrep -f -- "^python .*$pat" >/dev/null; then echo "ALIVE     $log"
  elif [ "$(pgrep -fc '^python (train_devnet|scripts/)')" -ge $MAXP ]; then echo "QUEUED    $log"; return
  else echo "LAUNCH    $log"; nohup setsid "$@" >> "$out" 2>&1 9>&- & sleep 20
    pgrep -f -- "^python .*$pat" >/dev/null || { echo "FAILED TO START $log"; tail -n 3 "$out"; }; fi
  echo "    $(date -r "$log" '+last write %F %T') | $(tail -n 1 "$log" | cut -c1-160)"; }

COMMON="--game-gene 1 --H 16 --W 16 --R 4 --FI 16 --IN0 0.5 --W-WIRE 1.0 --DW 0.5 --WMAX 2.0 --in-vec 1 --in-gate 1 --in-layout group --syn-head 1 --syn-hidden 4 --gate 1 --gate-syn 1 --hidden 8 --K 100 --WIN 10 --T-d 2000 --init-theta runs/devnet/CLGRP_charlm_screen_s0_theta.npy --rs-init 0 --pairs 4 --ga-mu 4 --workers 1"
sq() {  # sq <seed>
  local L=runs/seqcls/SQGG_screen_s$1
  job $L.log "^TEST top parent" "$L.log" $L.out python train_devnet.py --task seqcls --tasks shd,gsc --sq-fit 600 --sq-val 300 $COMMON --in-cols 16 --in-C 5 --sigma 0.15 --eval-seeds 1 --iters 30 --seed $1 --log $L.log; }
xt() {  # xt <name> <seed> <iters>: 6-task cross-task run from the SQGG s0 genome (audited 2026-12-28)
  local L=runs/xtask/$1
  job $L.log "^TEST top parent" "$L.log" $L.out python train_devnet.py --task xtask --xtasks shd,gsc,waterworld,fourrooms,breakout,freeway --sq-fit 600 --sq-val 300 --xt-k 0 ${COMMON/CLGRP_charlm_screen_s0_theta.npy/..\/seqcls\/SQGG_screen_s0_theta.npy} --in-cols 16 --in-C 5 --sigma 0.15 --eval-seeds 1 --iters $3 --seed $2 --log $L.log; }
L=runs/closed/CONTROL_twins_ww_s1.log
[ -e runs/closed/ww_gg_screen_s1_ckpt.npz ] && grep -q "^TEST top parent" runs/closed/ww_gg_screen_s1.log && \
  job $L "^RESULT.*stats: " "closed_twins.py --log runs/closed/ww_gg_screen_s1.log" $L python scripts/closed_twins.py --log runs/closed/ww_gg_screen_s1.log --episodes 30 --draws 3
tk() {  # tk <seed> [name] [iters] [extra flags]: TRY-AND-KEEP ES screen on GSC (docs/game_try_and_keep.md, rule v2)
  local L=runs/trykeep/ES_gsc_${2:-}s$1
  job $L.log "^TEST top parent" "$L.log" $L.out python train_devnet.py --task seqcls --tasks gsc --sq-fit 600 --sq-val 300 --H 16 --W 16 --T-d 4000 --K 250 --hidden 8 --syn-head 1 --in-vec 1 --in-layout group --in-C 5 --in-cols 8 --protect-io 1 --offer 8 --offer-tk 32 --tk-every 32 --pairs 4 --ga-mu 4 --eval-seeds 2 --workers 1 --seed $1 --iters ${3:-30} ${4:-} --init-theta runs/trykeep/gsc_best_theta.npy --log $L.log; }
job runs/trykeep/RANGE_gsc.log "^DONE" "RANGE_gsc.log" runs/trykeep/RANGE_gsc.out python scripts/partner_range_check.py --logs runs/trykeep/ES_gsc_long_s2.log,runs/trykeep/ES_gsc_long_s3.log --out runs/trykeep/RANGE_gsc.log
job runs/trykeep/RANGE_ww_reach.log "^DONE" "RANGE_ww_reach.log" runs/trykeep/RANGE_ww_reach.out python scripts/ww_reach_check.py --out runs/trykeep/RANGE_ww_reach.log
tk 0
tk 1
# score both runs (RULE v2, script audited 2026-12-28) once both have finished
if grep -q "^TEST top parent" runs/trykeep/ES_gsc_s0.log 2>/dev/null && grep -q "^TEST top parent" runs/trykeep/ES_gsc_s1.log 2>/dev/null; then
  job runs/trykeep/SCORE_gsc.log "^RESULT OVERALL (ii)" "tryandkeep_score.py" runs/trykeep/SCORE_gsc.out python scripts/tryandkeep_score.py --steps a,b,c --start runs/trykeep/gsc_best_theta.npy --runs runs/trykeep/ES_gsc_s0.log,runs/trykeep/ES_gsc_s1.log --log runs/trykeep/SCORE_gsc.log
fi
tw() {  # tw <seed>: TRY-AND-KEEP ES screen on Waterworld (docs/ww_tryandkeep_screen.md)
  local L=runs/trykeep/ES_ww_s$1
  [ -d ${L}_parents ] && RUNF+=(${L}_parents)
  job $L.log "^TEST top parent" "$L.log" $L.out python train_devnet.py --task waterworld --H 16 --W 16 --T-d 4000 --K 250 --hidden 8 --syn-head 1 --in-vec 1 --in-layout group --in-C 13 --in-cols 4 --n-seed-out 7 --n-val 2 --protect-io 1 --offer 8 --offer-tk 32 --tk-every 32 --pairs 4 --ga-mu 4 --eval-seeds 8 --workers 1 --seed $1 --iters 30 --save-parents 1 --init-theta runs/trykeep/ww_start_theta.npy --log $L.log; }
tw 0
tw 1
tk 2 long_ 120
tk 3 long_ 120
if grep -q "^TEST top parent" runs/trykeep/ES_gsc_long_s2.log 2>/dev/null && grep -q "^TEST top parent" runs/trykeep/ES_gsc_long_s3.log 2>/dev/null; then
  job runs/trykeep/SCORE_gsc_long.log "^RESULT OVERALL (ii)" "SCORE_gsc_long.log" runs/trykeep/SCORE_gsc_long.out python scripts/tryandkeep_score.py --iters 120 --steps a,b,c --start runs/trykeep/gsc_best_theta.npy --runs runs/trykeep/ES_gsc_long_s2.log,runs/trykeep/ES_gsc_long_s3.log --log runs/trykeep/SCORE_gsc_long.log
fi
tf() {  # tf <seed> <A|B> <fit clips>: FIT SIZE TEST (docs/game_try_and_keep.md)
  local L=runs/trykeep/ES_gsc_fit$2_s$1
  job $L.log "^TEST top parent" "$L.log" $L.out env SEQCLS_ANY_PROTOCOL=1 python train_devnet.py --task seqcls --tasks gsc --sq-fit $3 --sq-val 1000 --H 16 --W 16 --T-d 4000 --K 250 --hidden 8 --syn-head 1 --in-vec 1 --in-layout group --in-C 5 --in-cols 8 --protect-io 1 --offer 8 --offer-tk 32 --tk-every 32 --pairs 4 --ga-mu 4 --eval-seeds 2 --workers 1 --seed $1 --iters 40 --init-theta runs/trykeep/ES_gsc_long_s2_theta.npy --log $L.log; }
if grep -q "^TEST top parent" runs/trykeep/ES_ww_s0.log 2>/dev/null && grep -q "^TEST top parent" runs/trykeep/ES_ww_s1.log 2>/dev/null; then
  job runs/trykeep/SCORE_ww.log "^RESULT.*(ii) in every run" "tryandkeep_ww_score.py" runs/trykeep/SCORE_ww.out python scripts/tryandkeep_ww_score.py --steps a,b,c --start runs/trykeep/ww_start_theta.npy --runs runs/trykeep/ES_ww_s0.log,runs/trykeep/ES_ww_s1.log --log runs/trykeep/SCORE_ww.log
fi
tf 4 A 8000; tf 4 B 600
for s in 2 3 4 5; do tk $s look_ 120 "--look 1"; done   # LOOK AGAIN LATER (docs/game_look_again.md), audited
tk 4 long_ 120   # its reference runs
tk 5 long_ 120
LK=$(ls runs/trykeep/ES_gsc_look_s[2-5].log 2>/dev/null | paste -sd,); LG=$(ls runs/trykeep/ES_gsc_long_s[2-5].log 2>/dev/null | paste -sd,)
if [ "$(grep -l "^TEST top parent" runs/trykeep/ES_gsc_look_s[2-5].log runs/trykeep/ES_gsc_long_s[2-5].log 2>/dev/null | wc -l)" = 8 ]; then
  job runs/trykeep/SCORE_gsc_look.log "^CLAIM" "SCORE_gsc_look.log" runs/trykeep/SCORE_gsc_look.out python scripts/look_score.py --steps a,b,c --start runs/trykeep/gsc_best_theta.npy --look $LK --long $LG --log runs/trykeep/SCORE_gsc_look.log
fi
job runs/trykeep/RANGE_ww_search.log "^DONE" "RANGE_ww_search.log" runs/trykeep/RANGE_ww_search.out python scripts/ww_search.py --log runs/trykeep/RANGE_ww_search.log --export runs/trykeep/ww_search_top8.npz
for s in 5 6 7; do tf $s A 8000; tf $s B 600; done
for s in 0 1; do job runs/multi/START_search_$s.log "^DONE" "START_search_$s.log" runs/multi/START_search_$s.out python scripts/start_search.py --log runs/multi/START_search_$s.log --shard $s/2; done
if grep -q "^DONE" runs/multi/START_search_0.log 2>/dev/null && grep -q "^DONE" runs/multi/START_search_1.log 2>/dev/null; then
  job runs/multi/START_final.log "^DONE" "START_final.log" runs/multi/START_final.out python scripts/start_search.py --log runs/multi/START_final.log --final runs/multi/START_search_0.log,runs/multi/START_search_1.log --export runs/multi/start_theta.npy
fi
mt() {  # mt <G|F> <seed>: multi-task ES, G = game gene on, F = CONTROL fixed game (docs/multitask_es.md, audited 2026-12-29)
  local L=runs/multi/ES_$1_s$2 g=1; [ $1 = F ] && g=0
  job $L.log "^TEST top parent" "$L.log" $L.out python train_devnet.py --task xtask --xtasks cheetah_fb,cheetah_fb_pos,cheetah_fb_body,walker_fb,gsc_g1,gsc_g2,gsc_g3,gsc_g4 --xt-rank 1 --xt-dead 0.1 --xt-loco-seeds 4 --sq-fit 600 --sq-val 300 --H 16 --W 16 --T-d 4000 --K 250 --hidden 8 --syn-head 1 --in-vec 1 --in-layout group --in-C 5 --in-cols 8 --protect-io 1 --offer 8 --offer-tk 32 --tk-every 32 --look 1 --offer-range 1 --game-gene $g --gg-sigma 0.2 --max-learn 2.0 --sigma 0.05 --pairs 4 --ga-mu 4 --eval-seeds 2 --rs-init 0 --init-theta runs/multi/start_theta.npy --workers 1 --save-parents 1 --iters 60 --seed $2 --log $L.log; }
if grep -q "^DONE start_search" runs/multi/START_final.log 2>/dev/null && [ -e runs/multi/start_theta.npy ]; then
  for s in 0 1; do mt G $s; mt F $s; done   # seeds 2, 3 (16x16) dropped 2026-12-29: USER wants the size caps removed
fi
ev() {  # ev <seed>: everything evolves, 2 worker processes (docs/game_candidates_evolve.md, audited 2026-12-29); needs 2 free cores
  local L=runs/evo/ES_C_s$1 old=$(pgrep -fc "^python train_devnet.*runs/multi/ES_") new=$(pgrep -f "^python train_devnet.*runs/evo/ES_C" -a | grep -oE "ES_C_s[0-9]+.log" | sort -u | grep -vc "ES_C_s$1.log")
  if ! pgrep -f "^python .*ES_C_s$1.log" >/dev/null && ! grep -q "^TEST top parent" $L.log 2>/dev/null && [ $((old + 2 * new)) -gt 2 ]; then echo "QUEUED    $L.log"; return; fi
  MAXP=9 job $L.log "^TEST top parent" "ES_C_s$1.log" $L.out python train_devnet.py --task xtask --xtasks l96_40_8,l96_40_10,l96_20_8,gsc_g1,gsc_g2 --xt-rank 1 --sq-fit 600 --sq-val 300 --H 64 --W 64 --T-d 8000 --K 250 --hidden 8 --syn-head 1 --in-vec 1 --in-layout space --in-C 5 --in-cols 32 --protect-io 1 --offer 8 --offer-tk 32 --tk-every 32 --look 1 --offer-range 2 --cell-k 1 --game-gene 1 --gg-sigma 0.2 --max-learn 2.0 --skip-costly 1 --sigma 0.05 --pairs 4 --ga-mu 4 --eval-seeds 1 --rs-init 0 --init-theta runs/l96/F_s0_mid_theta.npy --workers 2 --save-parents 1 --iters 40 --seed $1 --log $L.log; }
evs() {  # evs <seed>: score a finished ES_C run by the RULE (docs/game_candidates_evolve.md)
  local L=runs/evo/ES_C_s$1
  grep -q "^TEST top parent" $L.log 2>/dev/null || return
  MAXP=9 job ${L}_score.log "^RESULT" "scripts/evo_score.py $L" ${L}_score.log python scripts/evo_score.py $L 2
  [ -e ${L}_score.jsonl ] && RUNF+=(${L}_score.jsonl); }
mkdir -p runs/evo; [ -e runs/evo/.launch_C ] && { ev 0; ev 1; }   # ES_E_s0 (fixed HN model) stopped at iteration 1, replaced by C
evs 0; evs 1
for s in 4 5 6 7; do
  grep -q "^TEST top parent" runs/trykeep/ES_gsc_fitA_s$s.log 2>/dev/null && [ -e runs/trykeep/.refine_audit_pass ] && \
  job runs/trykeep/REFINE_gsc_fitA_s$s.log "^RESULT" "REFINE_gsc_fitA_s$s.log" runs/trykeep/REFINE_gsc_fitA_s$s.out python scripts/refine_gsc.py --run runs/trykeep/ES_gsc_fitA_s$s.log --log runs/trykeep/REFINE_gsc_fitA_s$s.log
done
if [ "$(grep -l "^TEST top parent" runs/trykeep/ES_gsc_fit[AB]_s[4-7].log 2>/dev/null | wc -l)" = 8 ]; then
  job runs/trykeep/SCORE_gsc_fit.log "^RESULT" "SCORE_gsc_fit.log" runs/trykeep/SCORE_gsc_fit.out python scripts/fit_test_score.py --seeds 4,5,6,7 --out runs/trykeep/SCORE_gsc_fit.log
fi
xt XT6_start 0 0
xt XT6_screen_s0 0 10
xt XT6_screen_s1 1 10
xt XT6_full_s0 0 40
xt XT6_full_s1 1 40
xt XT6_full_s2 2 40
xt XT6_full_s3 3 40
sq 1
L=runs/closed/ww_gg_screen_s1
job $L.log "^TEST top parent" "$L.log" $L.out python train_devnet.py --task waterworld $COMMON --in-cols 4 --in-C 13 --n-seed-out 7 --n-val 2 --sigma 0.05 --eval-seeds 2 --iters 40 --seed 1 --log $L.log
L=runs/seqcls/SQGG_screen_s0_deploy1024.log
job $L "^DEPLOY" "deploy_genome.py --log runs/seqcls/SQGG_screen_s0.log --H 32" $L python scripts/deploy_genome.py --log runs/seqcls/SQGG_screen_s0.log --H 32 --W 32 --in-cols 32 --T-d 8000
refine() {  # refine <arm> <seed>: short BPTT of the grown / random SHD net (no checkpoint, ~20 min, restarts if killed)
  local L=runs/seqcls/refine_shd_$1_s$2.log
  job $L "^RESULT" "refine_shd.py --arm $1 --epochs 6 --lr 1e-3 --seed $2" $L python scripts/refine_shd.py --arm $1 --epochs 6 --lr 1e-3 --seed $2; }
L=runs/seqcls/CONTROL_shuffle_s2.log
job $L "^RESULT" "shuffle_control.py --log runs/seqcls/SQGG_screen_s2.log" $L python scripts/shuffle_control.py --log runs/seqcls/SQGG_screen_s2.log
L=runs/seqcls/CONTROL_stats_s0.log
job $L "^RESULT" "shuffle_control.py --arms stats" $L python scripts/shuffle_control.py --arms stats
refine grown 0
refine newborn 0
sq 2
sq 3

# V7 (runs/answer) and V8b (runs/rules) are PAUSED at their checkpoints: scripts/launch_v7.sh, scripts/launch_v8.sh (needs scripts/v8_commit = f2fdbbb) resume them
for S in 0 1; do o=$PWD/runs/search/sieve9_s$S   # version 9 sieve of start genomes, 200,000 lists per seed
  [ -e runs/search/sieve9_start_s$S.npz ] || grep -q "^DONE" $o.log 2>/dev/null || pgrep -f "sieve9.py --seed $S " >/dev/null || { echo "LAUNCH sieve9 $S"; nohup setsid python scripts/sieve9.py --seed $S --n 200000 --workers 2 --out $o > /dev/null 2>> $o.err 9>&- & }
done
if [ ! -e runs/search/sieve9_start_s1.npz ] && grep -q "^DONE" runs/search/sieve9_s0.log 2>/dev/null && grep -q "^DONE" runs/search/sieve9_s1.log 2>/dev/null; then
  for S in 0 1; do cp runs/search/sieve9_s$S.npz runs/search/sieve9_start_s$S.npz; done; fi
[ -e runs/search/sieve9_start_s1.npz ] && bash scripts/launch_v9.sh 9>&-     # version 9 ES, both seeds together, only after both sieves
# commit only these run files (never other staged work), then push
for f in runs/seqcls/CONTROL_*.log runs/trykeep/FIT_*.log runs/trykeep/CONTROL_sparse_*.log runs/seqcls/SQGG_*_size*.log runs/closed/CONTROL_*.log; do [ -e $f ] && RUNF+=($f); done
# ANSWER HNs: live logs and checkpoints are not tracked; snapshots of them are
mkdir -p runs/answer/saved; cp -u runs/answer/*.log runs/answer/*_ck.npz runs/answer/saved/ 2>/dev/null; RUNF+=($(ls runs/answer/saved/* runs/rules/saved/* runs/search/sieve9_start_s?.npz 2>/dev/null))
git add -f "${RUNF[@]}"
if ! git diff --cached --quiet -- "${RUNF[@]}"; then git commit -q -m "Run logs and checkpoints" -m "Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01CzejypRDcymkmy4qEUasoN" -- "${RUNF[@]}"; fi
git push -q origin HEAD:claude/bold-ritchie-ledi8j 2>&1 | grep -iE "error|rejected|fatal" || echo "pushed $(git log --oneline -1)"

# keep one background loop that repeats this script every 5 min while the container lives
if [ -z "$KEEP_ALIVE_LOOP" ] && ! pgrep -f "[k]eep_alive_loop" >/dev/null; then
  nohup setsid bash -c 'while sleep 300; do KEEP_ALIVE_LOOP=1 bash scripts/keep_alive.sh >> /tmp/keep_alive.out 2>&1; done' keep_alive_loop >/dev/null 2>&1 9>&- &
  echo "started 5-min loop"; fi
