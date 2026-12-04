#!/bin/bash
# R1b: anchor-relative training (train_rel.py). Usage: nohup setsid ./master_r1b.sh <prefix> "<extra args>" [PAR] > master_r1b_<prefix>.log 2>&1 &
PY=python
PREF=${1:-uwdr}; EXTRA=${2:-}; PAR=${3:-4}
mkdir -p logs_r1b
dogs=$(cut -d, -f3 prep/index.csv | tail -n +2 | sort -u)
Q=queue_r1b_$PREF.txt; : > $Q
i=0
for s in 42 43 44 45 46; do for d in $dogs; do
  tag=${PREF}_acc_f${d}_s${s}
  echo "test -f runs/$tag/metrics.json || CUDA_VISIBLE_DEVICES=$((i % 2)) $PY train_rel.py --model unet --width 1.5 --fold $d --seed $s --rt b $EXTRA --tag $tag > logs_r1b/$tag.log 2>&1" >> $Q
  i=$((i+1))
done; done
rm -f R1B_${PREF}_DONE
xargs -P $((2 * PAR)) -I{} sh -c "{}" < $Q
xargs -P 2 -I{} sh -c "{}" < $Q      # retry pass
date +%s > R1B_${PREF}_DONE
echo "done: $(ls runs | grep -c "^${PREF}_acc") runs"
