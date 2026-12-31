#!/bin/bash
# launch_v7.sh: (re)starts the version 7 runs that are neither finished nor alive; same command, resumes from the checkpoint. Safe to run at any time.
cd "$(dirname "$0")/.." || exit 1
R=$PWD/runs/answer; C=$PWD/runs/code_v7; mkdir -p $R
if [ ! -e $C/HASH ]; then mkdir -p $C && git archive 89a8790 evo_devo_net scripts | tar x -C $C && ln -sfn $PWD/data $C/data && echo 89a8790 > $C/HASH; fi
for S in 0 1; do n=V7_s$S
  for e in .log _ck.npz; do [ -e $R/$n$e ] || cp $R/saved/$n$e $R/ 2>/dev/null; done
  grep -qE "^(DONE|FAILED)" $R/$n.log 2>/dev/null && { echo "FINISHED  $n"; continue; }
  pgrep -f "answer_one.sh $n " >/dev/null && { echo "ALIVE     $n"; continue; }
  echo "LAUNCH    $n"
  CODE=$C setsid nohup scripts/answer_one.sh $n --tasks std_iris,std_cancer,std_digits,std_arrow,std_gunpoint,std_power,std_motions,std_leaf,std_appliance,std_wiimote,std_mnist,std_gsc,std_xor,std_match,std_recall,std_tmaze,pat_2_8,pat_4_8,env_lake,env_cliff,env_cartpole,env_mountaincar,env_acrobot,env_empty8,env_fourrooms,env_tmaze,env_darkroom,env_forage,env_deepsea,env_bandit --budgets 5,15,50 --sample 10 --weigh 1 --lives 2 --pairs 12 --iters 150 --n-starts 32 --n-val 300 --n-test-dev 5 --workers 2 --seed $S >/dev/null 2>&1 9>&- &
done
