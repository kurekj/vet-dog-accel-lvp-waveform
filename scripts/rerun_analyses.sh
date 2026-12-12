#!/bin/bash
# R2: repeat the CPU analyses after a change of an analysis script (no training, no GPU inference).
#   rerun_analyses.sh <work directory> <main prefix: ue120 or uwd>
D=$1; M=$2; PY=python
cd $D || exit 1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=""
step() { name=$1; shift; echo "[$(date '+%T')]   $name"; "$@" > logs/$name.log 2>&1 || echo "[$(date '+%T')]   FAILED: $name (see logs/$name.log)"; }
rm -f RERUN_DONE
step analyze_r1 $PY analyze_r1.py
step analyze_master_2 $PY analyze_master.py
step delta_feat $PY delta_feat.py &
step delta_hybrid $PY delta_hybrid.py --prefix $M &
for p in r a n; do step eval_rel_$M$p $PY eval_rel.py --prefix $M$p & done
wait
step controls_r1c $PY controls_r1c.py
step locked_r1c $PY locked_r1c.py
date +%s > RERUN_DONE; echo "[$(date '+%T')] rerun finished"
