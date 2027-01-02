#!/bin/bash
# launch_v9.sh: (re)starts the version 9 ES runs (docs/game_one_list.md) that are neither finished nor alive; resumes from the checkpoint. Needs scripts/v9_commit (the audited commit) and the sieve of each seed.
cd "$(dirname "$0")/.." || exit 1
R=$PWD/runs/rules; [ -e scripts/v9_commit ] || exit 0
mkdir -p $R/saved
for S in ${V9_ONLY:-0 1}; do n=V9_s$S
  H=${V9_COMMIT:-$(grep -s "^$S " scripts/v9_switched | tail -1 | cut -d" " -f2)}; H=${H:-$(cat scripts/v9_commit)}; C=$PWD/runs/code_v9_$H      # a seed moved by switch_v9.sh stays on its new code
  if [ ! -e $C/HASH ]; then mkdir -p $C && git archive $H evo_devo_net scripts | tar x -C $C && ln -sfn $PWD/data $C/data && echo $H > $C/HASH; fi
  for e in .log _ck.npz; do [ -e $R/$n$e ] || cp $R/saved/$n$e $R/ 2>/dev/null; done
  grep -q "^DONE" $R/$n.log 2>/dev/null && { echo "FINISHED  $n"; continue; }
  pgrep -f "rules.es .*--out $R/$n\$" >/dev/null && { echo "ALIVE     $n"; continue; }
  Z=$PWD/runs/search/sieve9_start_s$S.npz; [ -e $Z ] || { echo "NO SIEVE  $n"; continue; }   # frozen copy of the sieve file, made at the launch
  echo "LAUNCH    $n"; echo "code $H launched $(date -u '+%F %H:%M')" >> $R/$n.log
  (cd $C && OMP_NUM_THREADS=1 setsid nohup python -m evo_devo_net.rules.es --tasks std_iris,std_cancer,std_digits,std_arrow,std_gunpoint,std_power,std_motions,std_leaf,std_appliance,std_wiimote,std_mnist,std_gsc,std_xor,std_match,std_recall,std_tmaze,env_lake,env_cliff,env_cartpole,env_mountaincar,env_acrobot,env_empty8,env_fourrooms,env_tmaze,env_darkroom,env_forage,env_deepsea,env_bandit --points 0,5,15 --max-train 2e11 --sample 10 --lives 2 --pairs 12 --iters 400 --n-starts 64 --workers 2 --seed $S --sieve $Z --out $R/$n > /dev/null 2>> $R/$n.err 9>&- &)
done
cp -u $R/V9*.log $R/V9*_ck.npz $R/saved/ 2>/dev/null; true
