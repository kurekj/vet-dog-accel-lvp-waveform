#!/bin/bash
# usage: run_shard.sh <shard_id> <gpu_id>
D=.
Q=$D/queue_shard$1.txt
LOG=$D/shard$1.log
: > "$LOG"
n=0
while IFS= read -r cmd; do
  n=$((n+1))
  echo "[$(date +%H:%M:%S)] TASK $n: $cmd" >> "$LOG"
  CUDA_VISIBLE_DEVICES=$2 eval "$cmd" >> "$LOG" 2>&1
  echo "[$(date +%H:%M:%S)] TASK $n exit=$?" >> "$LOG"
done < "$Q"
echo "[$(date +%H:%M:%S)] SHARD $1 FINISHED ($n tasks)" >> "$LOG"
