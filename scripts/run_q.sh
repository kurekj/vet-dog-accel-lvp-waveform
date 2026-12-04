#!/bin/bash
# usage: run_q.sh <queue_file> <gpu_id> <log_file>
Q=$1; GPU=$2; LOG=$3
: > "$LOG"
n=0
while IFS= read -r cmd; do
  n=$((n+1))
  echo "[$(date +%H:%M:%S)] TASK $n: $cmd" >> "$LOG"
  CUDA_VISIBLE_DEVICES=$GPU eval "$cmd" >> "$LOG" 2>&1
  echo "[$(date +%H:%M:%S)] TASK $n exit=$?" >> "$LOG"
done < "$Q"
echo "[$(date +%H:%M:%S)] QUEUE $Q FINISHED ($n tasks)" >> "$LOG"
