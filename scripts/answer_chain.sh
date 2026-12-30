#!/bin/bash
# answer_chain.sh <run to wait for> <code folder> <new run> <es.py arguments>: after the first run is DONE, freeze its final genome as <run>_final.npz and start the next run from it
R=/home/user/evo-devo-net/runs/answer; o=$1; c=$2; n=$3; shift 3
until grep -q "^DONE" $R/$o.log; do sleep 20; done
cp $R/${o}_ck.npz $R/${o}_final.npz; cp $R/${o}_final.npz $R/saved/
cd $c || exit 1
for k in 1 2 3 4 5; do
  grep -q "^DONE" $R/$n.log 2>/dev/null && exit
  OMP_NUM_THREADS=1 python -m evo_devo_net.answer.es "$@" --init $R/${o}_final.npz --out $R/$n > /dev/null 2> $R/$n.err
done
grep -q "^DONE" $R/$n.log || echo "FAILED: stopped 5 times" >> $R/$n.log
