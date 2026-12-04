#!/bin/bash
# R1c: selected configuration re-trained WITHOUT MV19 and MV20 (17 folds x 5 seeds). One job per GPU, low priority;
# before every run waits until the GPU has at least 12 GB free (other projects have precedence). Idempotent.
PY=python
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
mkdir -p logs_r1c; rm -f CLEAN17_DONE
DOGS="MK21 MK22 MK23 MV06 MV07 MV08 MV09 MV10 MV12 MV13 MV14 MV15 MV17 MV18 MV21 MV22 MV23"
for g in 0 1; do (
  i=0
  for s in 42 43 44 45 46; do for d in $DOGS; do
    i=$((i+1)); [ $((i%2)) = $g ] || continue
    tag=uwdx_acc_f${d}_s${s}
    test -f runs/$tag/metrics.json && continue
    while [ $(nvidia-smi -i $g --query-gpu=memory.free --format=csv,noheader,nounits) -lt 12000 ]; do sleep 30; done
    CUDA_VISIBLE_DEVICES=$g nice -n 15 $PY train_lvp.py --model unet --width 1.5 --fold $d --seed $s --exclude MV19,MV20 --tag $tag > logs_r1c/$tag.log 2>&1
  done; done ) & done
wait; date +%s > CLEAN17_DONE
