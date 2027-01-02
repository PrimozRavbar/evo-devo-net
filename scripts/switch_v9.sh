#!/bin/bash
# switch_v9.sh <commit>: moves each V9 seed to <commit> right after its next finished round (checkpoint written, genome line logged). Stops only that seed's own processes.
cd "$(dirname "$0")/.." || exit 1
H=$1; C=$PWD/runs/code_v9_$H; O=(x x); for S in 0 1; do O[$S]=$(grep -c "^   genome" runs/rules/V9_s$S.log); done
while [ "${O[*]}" != "done done" ]; do
  for S in 0 1; do L=$PWD/runs/rules/V9_s$S; [ "${O[$S]}" = done ] && continue
    if [ "$(grep -c "^   genome" $L.log)" -gt "${O[$S]}" ]; then
      sleep 15; echo $S $H >> scripts/v9_switched      # first, so that a relaunch by keep_alive also takes the new code
      kill -KILL $(pgrep -f "rules.es .*--out $L\$"); sleep 2
      cp $L.log ${L}_before_$H.log; cp ${L}_ck.npz ${L}_before_$H.npz
      echo "SWITCH to code $H (evolved reach, numbers mutate, total compute added to the cost): gains from here on are not comparable with those above" >> $L.log
      V9_ONLY=$S V9_COMMIT=$H bash scripts/launch_v9.sh 9>&-; O[$S]=done; date -u
      git add scripts/v9_switched && git commit -qm "V9_s$S switched to $H" -- scripts/v9_switched && git push -q origin claude/bold-ritchie-ledi8j; fi      # a new container must know
  done; sleep 5; done
