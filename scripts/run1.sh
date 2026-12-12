#!/bin/bash
# R2 task wrapper: "marker|logname|command". Skips finished tasks; GPU chosen from the xargs slot (XSLOT).
cd .
IFS='|' read -r marker log cmd <<< "$1"
[ -e "$marker" ] && exit 0
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
if [ "$2" = cpu ]; then export CUDA_VISIBLE_DEVICES=""; else export CUDA_VISIBLE_DEVICES=$(( ${XSLOT:-0} % 2 )); fi
nice -n 10 bash -c "$cmd" > "logs/$log.log" 2>&1
