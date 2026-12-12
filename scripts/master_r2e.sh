#!/bin/bash
# R2: all analyses with the 120-epoch U-Net (ue120) as the main model. Run detached:
#   nohup setsid ./master_r2e.sh > master_r2e.log 2>&1 < /dev/null &
D=.; PY=python
cd $D || exit 1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
say() { echo "[$(date '+%F %T')] $*"; echo "$*" > STAGE; }
step() { name=$1; shift; echo "[$(date '+%T')]   $name"; "$@" > logs/$name.log 2>&1 || echo "[$(date '+%T')]   FAILED: $name (see logs/$name.log)"; }
date +%s > R2E_START; rm -f R2E_DONE
say "1/6 cross-series model and GPU evaluations"
( export CUDA_VISIBLE_DEVICES=""; step cls_delta_gbm $PY cls_delta.py --clf gbm ) &      # CPU, the longest task
GBM=$!
export CUDA_VISIBLE_DEVICES=0
test -f runs/ue120_acc_fMKall_s42/metrics.json || step train_MKall $PY train_lvp.py --model unet --fold MKall --seed 42 --epochs 120 --tag ue120_acc_fMKall_s42
for d in MK21 MK22 MK23; do
  test -f personal/${d}_ue120x_s0.json || step pers_${d}_ue120x $PY personalize.py --dog $d --ckpt $D/runs/ue120_acc_fMKall_s42/best.pt --prefix ue120x --seed 0
done
( export CUDA_VISIBLE_DEVICES=1; step eval_saliency $PY eval_saliency.py; step eval_noise_unet $PY eval_noise.py --prefix unet; step eval_noise_ue120 $PY eval_noise.py --prefix ue120 ) &
EV=$!
step cls_delta_lr $PY cls_delta.py
wait $EV
say "2/6 streaming inference"
( export CUDA_VISIBLE_DEVICES=0; step stream_ue120c $PY eval_stream.py --prefix ue120c --rt c ) &
S1=$!
( export CUDA_VISIBLE_DEVICES=1; step stream_ue120b $PY eval_stream.py --prefix ue120b --rt b; step stream_ue120 $PY eval_stream.py --prefix ue120 ) &
S2=$!
wait $S1 $S2
say "3/6 waiting for the GBM probe, then analyze_master"
wait $GBM
step cal_extra $PY cal_extra.py
step bench_latency $PY bench_latency.py
step analyze_master $PY analyze_master.py
say "4/6 R1 analysis"
step analyze_r1 $PY analyze_r1.py
step analyze_master_2 $PY analyze_master.py
say "5/6 exploratory analyses (R1b)"
step delta_feat $PY delta_feat.py &
step delta_hybrid $PY delta_hybrid.py &
for p in ue120r ue120a ue120n; do step eval_rel_$p $PY eval_rel.py --prefix $p & done
step amp_sens_ue120 $PY amp_sens.py --prefix ue120
step amp_sens_ue120b $PY amp_sens.py --prefix ue120b --rt b
step amp_sens_ue120r $PY amp_sens.py --prefix ue120r --rt b
step amp_sens_ue120n $PY amp_sens.py --prefix ue120n --rt b --norm bn
wait
say "6/6 control analyses (R1c)"
step controls_r1c $PY controls_r1c.py
step locked_r1c $PY locked_r1c.py
date +%s > R2E_DONE
say "finished"
echo "FAILED steps: $(grep -c FAILED master_r2e.log)"; echo "logs with Traceback: $(grep -l Traceback logs/*.log 2>/dev/null | wc -l)"
