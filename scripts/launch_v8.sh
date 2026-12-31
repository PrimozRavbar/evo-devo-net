#!/bin/bash
# launch_v8.sh: V8b = same game, ES that keeps the parent (V8_s0, V8_s1 = first ES settings, stopped). (Re)starts the version 8 runs (game RULES AS PROGRAMS) that are neither finished nor alive; resumes from the checkpoint. Safe to run at any time. Needs scripts/v8_commit: the audited commit.
cd "$(dirname "$0")/.." || exit 1
R=$PWD/runs/rules; [ -e scripts/v8_commit ] || exit 0
H=$(cat scripts/v8_commit); C=$PWD/runs/code_v8_$H; mkdir -p $R/saved
if [ ! -e $C/HASH ]; then mkdir -p $C && git archive $H evo_devo_net scripts | tar x -C $C && ln -sfn $PWD/data $C/data && echo $H > $C/HASH; fi
for S in 0 1; do n=V8b_s$S
  for e in .log _ck.npz; do [ -e $R/$n$e ] || cp $R/saved/$n$e $R/ 2>/dev/null; done
  grep -q "^DONE" $R/$n.log 2>/dev/null && { echo "FINISHED  $n"; continue; }
  pgrep -f "rules.es .*--out $R/$n\$" >/dev/null && { echo "ALIVE     $n"; continue; }
  echo "LAUNCH    $n"
  (cd $C && OMP_NUM_THREADS=1 setsid nohup python -m evo_devo_net.rules.es --tasks std_iris,std_cancer,std_digits,std_arrow,std_gunpoint,std_power,std_motions,std_leaf,std_appliance,std_wiimote,std_mnist,std_gsc,std_xor,std_match,std_recall,std_tmaze,env_lake,env_cliff,env_cartpole,env_mountaincar,env_acrobot,env_empty8,env_fourrooms,env_tmaze,env_darkroom,env_forage,env_deepsea,env_bandit --points 0,5,15,50 --sample 10 --lives 2 --pairs 12 --iters 400 --n-starts 64 --workers 2 --seed $S --out $R/$n > /dev/null 2>> $R/$n.err 9>&- &)
done
cp -u $R/V8*.log $R/V8*_ck.npz $R/saved/ 2>/dev/null; true
