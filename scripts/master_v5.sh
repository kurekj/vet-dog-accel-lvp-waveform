#!/bin/bash
# v5: waits for v4, then: personalisation seeds 3-4, adaptation-dose curve,
# finetune-epochs ablation, width x2.0 capacity point, LSTM seeds, GBM probe.
D=.
PY=python
cd $D
echo "[$(date)] master_v5 start (waiting for V4_DONE)" >> master_v5.log
until [ -f $D/V4_DONE ]; do sleep 60; done
echo "[$(date)] V4 done, building v5 queue" >> master_v5.log

DOGS="MK21 MK22 MK23 MV06 MV07 MV08 MV09 MV10 MV12 MV13 MV14 MV15 MV17 MV18 MV19 MV20 MV21 MV22 MV23"
: > queue_v5.txt
# priority 1: personalisation seeds 3,4 (-> 5-seed personalised ensemble)
for s in 3 4; do
  for d in $DOGS; do
    echo "$PY $D/personalize.py --dog $d --prefix uwd --width 1.5 --seed $s" >> queue_v5.txt
  done
done
# priority 2: adaptation-data dose curve (seed 0)
for af in 0.25 0.5; do
  for d in $DOGS; do
    echo "$PY $D/personalize.py --dog $d --prefix uwd --width 1.5 --seed 0 --adapt-frac $af" >> queue_v5.txt
  done
done
# priority 3: finetune epochs ablation (10 epochs, seed 0)
for d in $DOGS; do
  echo "$PY $D/personalize.py --dog $d --prefix uwd --width 1.5 --seed 0 --epochs 10" >> queue_v5.txt
done
# priority 4: capacity point width 2.0
for d in $DOGS; do
  echo "$PY $D/train_lvp.py --model unet --fold $d --seed 42 --width 2.0 --tag uw20_acc_f${d}_s42" >> queue_v5.txt
done
# priority 5: LSTM seeds for seed-variance reporting
for s in 43 44; do
  for d in $DOGS; do
    echo "$PY $D/train_lvp.py --model lstm --fold $d --seed $s" >> queue_v5.txt
  done
done
# priority 6: GBM probe
echo "$PY $D/cls_delta.py --clf gbm" >> queue_v5.txt

split -n l/2 -d queue_v5.txt qv5_
mv qv5_00 queue_v5a.txt
mv qv5_01 queue_v5b.txt
bash run_q.sh $D/queue_v5a.txt 0 $D/v5_0.log &
P0=$!
bash run_q.sh $D/queue_v5b.txt 1 $D/v5_1.log &
P1=$!
wait $P0 $P1
echo "[$(date)] queues done, refreshing analysis" >> master_v5.log
$PY analyze_master.py >> master_v5.log 2>&1 || true
bash build_ms.sh >> master_v5.log 2>&1 || true
touch $D/V5_DONE
echo "[$(date)] master_v5 FINISHED" >> master_v5.log
