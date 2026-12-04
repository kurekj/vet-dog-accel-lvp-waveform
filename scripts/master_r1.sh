#!/bin/bash
# Revision R1 pipeline (runs detached).
# Usage: nohup setsid ./master_r1.sh [PAR] > master_r1.log 2>&1 &
PY=python
PAR=${1:-4}
mkdir -p logs_r1 analysis_r1
date +%s > R1_START
echo "[$(date +%T)] prep_rt"; $PY prep_rt.py || exit 1
dogs=$(cut -d, -f3 prep/index.csv | tail -n +2 | sort -u)
: > queue_r1.txt
i=0
for s in 42 43 44 45 46; do for v in c b; do for d in $dogs; do
  tag=uwd${v}_acc_f${d}_s${s}
  echo "test -f runs/$tag/metrics.json || CUDA_VISIBLE_DEVICES=$((i % 2)) $PY train_lvp.py --model unet --width 1.5 --fold $d --seed $s --rt $v --tag $tag > logs_r1/$tag.log 2>&1" >> queue_r1.txt
  i=$((i+1))
done; done; done
echo "[$(date +%T)] training $(wc -l < queue_r1.txt) runs, one worker per GPU (only ~3.5 GB free per GPU)"
for g in 0 1; do ( grep "CUDA_VISIBLE_DEVICES=$g " queue_r1.txt | while IFS= read -r line; do sh -c "$line" < /dev/null; done ) & done
wait
echo "[$(date +%T)] retry pass"
while IFS= read -r line; do sh -c "$line" < /dev/null; done < queue_r1.txt
date +%s > R1_TRAIN_DONE
echo "[$(date +%T)] streaming inference"
CUDA_VISIBLE_DEVICES=0 $PY eval_stream.py --prefix uwdc --rt c > logs_r1/stream_uwdc.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 $PY eval_stream.py --prefix uwdb --rt b > logs_r1/stream_uwdb.log 2>&1 &
wait
CUDA_VISIBLE_DEVICES=0 $PY eval_stream.py --prefix uwd > logs_r1/stream_uwd.log 2>&1
echo "[$(date +%T)] analysis"
$PY analyze_r1.py > logs_r1/analyze_r1.log 2>&1
date +%s > R1_DONE
echo "[$(date +%T)] R1 pipeline finished"
