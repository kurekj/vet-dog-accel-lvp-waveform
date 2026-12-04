#!/bin/bash
# R1b exploratory analyses (run in the work directory): writes analysis_r1b/*.json, *.csv
PY=python
mkdir -p analysis_r1b logs_r1b
for ex in "" "--exclude MV19,MV20"; do
  $PY delta_feat.py $ex   > logs_r1b/delta_feat${ex:+_excl}.log 2>&1 &
  $PY delta_hybrid.py $ex > logs_r1b/delta_hybrid${ex:+_excl}.log 2>&1 &
  for p in uwdr uwda uwdn; do $PY eval_rel.py --prefix $p $ex > logs_r1b/eval_rel_${p}${ex:+_excl}.log 2>&1 & done
done
CUDA_VISIBLE_DEVICES=0 $PY amp_sens.py --prefix uwd            > logs_r1b/amp_sens_uwd.log 2>&1
CUDA_VISIBLE_DEVICES=0 $PY amp_sens.py --prefix uwdb --rt b    > logs_r1b/amp_sens_uwdb.log 2>&1
CUDA_VISIBLE_DEVICES=0 $PY amp_sens.py --prefix uwdr --rt b    > logs_r1b/amp_sens_uwdr.log 2>&1
CUDA_VISIBLE_DEVICES=0 $PY amp_sens.py --prefix uwdn --rt b --norm bn > logs_r1b/amp_sens_uwdn.log 2>&1
wait
grep -l Traceback logs_r1b/delta_*.log logs_r1b/eval_rel_*.log logs_r1b/amp_sens_*.log
cat logs_r1b/amp_sens_*.log
date +%s > R1B_ANALYSIS_DONE
