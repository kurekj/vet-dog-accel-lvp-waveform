#!/bin/bash
# R2: trainings of the 120-epoch configuration. Waits for the training stages of master_r2.sh, then runs detached.
#   nohup setsid ./master_e120.sh [workers per GPU, default 4] > master_e120.log 2>&1 < /dev/null &
D=.; PY=python
cd $D || exit 1
NW=$((2*${1:-4}))
pool() { xargs -a "$1" -d '\n' -P "$2" --process-slot-var=XSLOT -I{} ./run1.sh '{}'; }
$PY make_queue_e120.py || exit 1
until [ -f R2_TRAIN_DONE ] || [ -f R2_DONE ] || [ -f E120_GO ]; do sleep 30; done
date +%s > E120_START; rm -f E120_DONE
echo "[$(date '+%F %T')] trainings"; pool queue_e120_1.txt $NW; pool queue_e120_1.txt 2
echo "[$(date '+%F %T')] personalisation"; pool queue_e120_2.txt $NW; pool queue_e120_2.txt 2
date +%s > E120_DONE; echo "[$(date '+%F %T')] finished"
