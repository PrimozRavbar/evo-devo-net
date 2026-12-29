#!/bin/bash
# watch_runs.sh <seconds>: keeps the machine awake and ends early, with the reason, when an ES_C run is dead for > 11 min or its processes
# use almost no CPU for 10 min (hang). Finished runs are skipped.
cd "$(dirname "$0")/.." || exit 1
end=$(($(date +%s) + $1)); declare -A idle cpu
while [ "$(date +%s)" -lt "$end" ]; do
  sleep 60
  for r in ES_C_s0 ES_C_s1; do
    grep -q "^TEST top parent" runs/evo/$r.log && continue
    c=0; for p in $(pgrep -f "^python train_devnet.*runs/evo/$r.log"); do read -ra f < /proc/$p/stat && c=$((c + f[13] + f[14])); done
    if [ $((c - ${cpu[$r]:-0})) -ge 600 ] || [ $c -lt "${cpu[$r]:-0}" ]; then idle[$r]=0; else idle[$r]=$((${idle[$r]:-0} + 1)); fi
    cpu[$r]=$c
    [ "${idle[$r]}" -ge 11 ] && { echo "PROBLEM $r: dead or no CPU use for 11 min"; tail -n 3 runs/evo/$r.out | cut -c1-300; exit 1; }
  done
done
echo "ok"
