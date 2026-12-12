#!/bin/bash
# R2, first stage (width x1.5 configuration as main model) on the 17-dog dataset. Runs detached on the training machine:
#   nohup setsid ./master_r2.sh [workers per GPU, default 4] > master_r2.log 2>&1 < /dev/null &
# Queued tasks are skipped when their output file exists; the streaming evaluations and the analysis steps run again on a restart.
D=.; PY=python
cd $D || exit 1
NW=$((2*${1:-4}))
say() { echo "[$(date '+%F %T')] $*"; echo "$*" > STAGE; }
pool() { xargs -a "$1" -d '\n' -P "$2" --process-slot-var=XSLOT -I{} ./run1.sh '{}' $3; }
step() { name=$1; shift; echo "[$(date '+%T')]   $name"; "$@" > logs/$name.log 2>&1 || echo "[$(date '+%T')]   FAILED: $name (see logs/$name.log)"; }
date +%s > R2_START; rm -f R2_DONE
$PY make_queue_r2.py || exit 1
say "1/6 trainings ($(wc -l < queue_r2_1.txt) tasks)"
pool queue_r2_cpu.txt 6 cpu &
pool queue_r2_1.txt $NW; pool queue_r2_1.txt 2          # second call = retry pass for failed tasks
wait
say "2/6 personalisation and GPU evaluations ($(wc -l < queue_r2_2.txt) tasks)"
step select_winner $PY select_winner.py
$PY - <<PYEOF
import json
w = json.load(open('$D/winner.json')); json.dump(w, open('$D/winner_validation_17dogs.json', 'w'), indent=1)
if w['winner'] != 'uwd':
    print('NOTE: validation winner on 17 dogs is', w['winner'], '- this stage keeps the earlier configuration (uwd) as main model')
    w.update(winner='uwd', args='--width 1.5'); json.dump(w, open('$D/winner.json', 'w'), indent=1)
PYEOF
pool queue_r2_2.txt $NW; pool queue_r2_2.txt 2
date +%s > R2_TRAIN_DONE
say "3/6 analysis of the original submission (analyze_master)"
step cal_extra $PY cal_extra.py
CUDA_VISIBLE_DEVICES=0 step bench_latency $PY bench_latency.py
step analyze_master $PY analyze_master.py
say "4/6 streaming inference and R1 analysis"
( export CUDA_VISIBLE_DEVICES=0; step stream_uwdc $PY eval_stream.py --prefix uwdc --rt c ) &
( export CUDA_VISIBLE_DEVICES=1; step stream_uwdb $PY eval_stream.py --prefix uwdb --rt b ) &
wait
CUDA_VISIBLE_DEVICES=0 step stream_uwd $PY eval_stream.py --prefix uwd
step analyze_r1 $PY analyze_r1.py
step analyze_master_2 $PY analyze_master.py
say "5/6 exploratory analyses (R1b)"
step delta_feat $PY delta_feat.py &
step delta_hybrid $PY delta_hybrid.py &
for p in uwdr uwda uwdn; do step eval_rel_$p $PY eval_rel.py --prefix $p & done
export CUDA_VISIBLE_DEVICES=0
step amp_sens_uwd $PY amp_sens.py --prefix uwd
step amp_sens_uwdb $PY amp_sens.py --prefix uwdb --rt b
step amp_sens_uwdr $PY amp_sens.py --prefix uwdr --rt b
step amp_sens_uwdn $PY amp_sens.py --prefix uwdn --rt b --norm bn
wait
say "6/6 control analyses (R1c)"
step controls_r1c $PY controls_r1c.py
step locked_r1c $PY locked_r1c.py
date +%s > R2_DONE
say "finished"
echo "tasks without output: $(cat queue_r2_1.txt queue_r2_2.txt queue_r2_cpu.txt | cut -d'|' -f1 | while read m; do [ -e "$m" ] || echo x; done | wc -l)"
echo "logs with Traceback: $(grep -l Traceback logs/*.log 2>/dev/null | wc -l)"
