#!/bin/bash
# evo_status.sh [n]: last n iterations of the ES_C runs, short
cd "$(dirname "$0")/.." || exit 1; date -u
for s in 0 1; do echo "s$s procs $(pgrep -fc "^python train_devnet.*ES_C_s$s.log")"; grep "^it" runs/evo/ES_C_s$s.log | tail -${1:-4} | while read -r l; do echo "$l" | grep -oE "^it [0-9]+|(l96[a-z0-9_]+|gsc_g.) raw \S+ N [0-9]+|pop N mean [0-9]+ max [0-9]+|ineligible [^|]*genomes| [0-9]+s( |$)" | sed -E 's/ raw//; s/\(learn.*task\) //' | tr '\n' ';'; echo; done; done
