#!/bin/bash
# One-off: the GBM probe needs a GPU for the embeddings (the first start of master_r2e.sh gave it none).
# Runs it, waits for master_r2e.sh to finish, then repeats analyze_master.py so that its macros include the probe.
D=.; PY=python
cd $D || exit 1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
CUDA_VISIBLE_DEVICES=1 $PY cls_delta.py --clf gbm > logs/cls_delta_gbm.log 2>&1 || echo "FAILED: cls_delta_gbm" >> master_r2e.log
until [ -f R2E_DONE ]; do sleep 20; done
$PY analyze_master.py > logs/analyze_master_3.log 2>&1 || echo "FAILED: analyze_master_3" >> master_r2e.log
date +%s > R2E_ALL_DONE; echo "[$(date '+%F %T')] GBM probe included; all done" >> master_r2e.log
