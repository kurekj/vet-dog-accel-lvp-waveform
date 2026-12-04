#!/bin/bash
# usage: run_queue.sh <gpu_id|cpu>
D=.
Q=$D/queue_$1.txt
[ "$1" = cpu ] || Q=$D/queue_gpu$1.txt
LOG=$D/queue_$1.log
: > "$LOG"
n=0
while IFS= read -r cmd; do
  n=$((n+1))
  echo "[$(date +%H:%M:%S)] TASK $n: $cmd" >> "$LOG"
  if [ "$1" = cpu ]; then
    eval "$cmd" >> "$LOG" 2>&1
  else
    CUDA_VISIBLE_DEVICES=$1 eval "$cmd" >> "$LOG" 2>&1
  fi
  echo "[$(date +%H:%M:%S)] TASK $n exit=$?" >> "$LOG"
done < "$Q"
echo "[$(date +%H:%M:%S)] QUEUE $1 FINISHED ($n tasks)" >> "$LOG"
