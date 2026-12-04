#!/bin/bash
# v2 pipeline: sweep + SSL + personalisation + saliency ->
# winner selection (validation only) -> winner seeds -> analysis refresh.
D=.
PY=python
cd $D
echo "[$(date)] master_v2 start" >> master_v2.log

$PY make_queue_v2.py >> master_v2.log 2>&1

bash run_q.sh $D/queue_v2_0.txt 0 $D/v2_0.log &
P0=$!
bash run_q.sh $D/queue_v2_1.txt 0 $D/v2_1.log &
P1=$!
bash run_q.sh $D/queue_v2_2.txt 1 $D/v2_2.log &
P2=$!
bash run_q.sh $D/queue_v2_3.txt 1 $D/v2_3.log &
P3=$!
wait $P0 $P1 $P2 $P3
echo "[$(date)] stage1 done" >> master_v2.log

$PY select_winner.py >> master_v2.log 2>&1

bash run_q.sh $D/queue_seedw0.txt 0 $D/seedw0.log &
S0=$!
bash run_q.sh $D/queue_seedw1.txt 1 $D/seedw1.log &
S1=$!
wait $S0 $S1
echo "[$(date)] stage2 (winner seeds) done" >> master_v2.log

$PY analyze_master.py >> master_v2.log 2>&1 || true
touch $D/V2_DONE
echo "[$(date)] master_v2 FINISHED" >> master_v2.log
