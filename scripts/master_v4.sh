#!/bin/bash
# v4: reference-list check + winner-based personalisation x3 seeds
# + cross-series personalisation. Runs detached via nohup.
D=.
PY=python
cd $D
echo "[$(date)] master_v4 start" >> master_v4.log

$PY bib_verify.py >> master_v4.log 2>&1 &
BIBPID=$!

DOGS="MK21 MK22 MK23 MV06 MV07 MV08 MV09 MV10 MV12 MV13 MV14 MV15 MV17 MV18 MV19 MV20 MV21 MV22 MV23"
: > queue_v4.txt
for s in 0 1 2; do
  for d in $DOGS; do
    echo "$PY $D/personalize.py --dog $d --prefix uwd --width 1.5 --seed $s" >> queue_v4.txt
  done
done
for d in MK21 MK22 MK23; do
  echo "$PY $D/personalize.py --dog $d --ckpt $D/runs/uwd_acc_fMKall_s42/best.pt --prefix uwdx --width 1.5 --seed 0" >> queue_v4.txt
done
split -n l/2 -d queue_v4.txt qv4_
mv qv4_00 queue_v4a.txt
mv qv4_01 queue_v4b.txt

bash run_q.sh $D/queue_v4a.txt 0 $D/v4_0.log &
P0=$!
bash run_q.sh $D/queue_v4b.txt 1 $D/v4_1.log &
P1=$!
wait $P0 $P1 $BIBPID
echo "[$(date)] master_v4 FINISHED" >> master_v4.log
touch $D/V4_DONE
