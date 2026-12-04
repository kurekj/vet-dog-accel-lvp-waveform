#!/bin/bash
PY=python
for g in 0 1; do (
  for s in 42 43 44 45 46; do
    if [ $g = 0 ]; then d=MV19; x=MV20; else d=MV20; x=MV19; fi
    tag=uwdq_acc_f${d}_s${s}
    test -f runs/$tag/metrics.json || CUDA_VISIBLE_DEVICES=$g $PY train_lvp.py --model unet --width 1.5 --fold $d --seed $s --exclude $x --tag $tag > logs_r1/$tag.log 2>&1
  done ) & done
wait; date +%s > DUPFIX_DONE
