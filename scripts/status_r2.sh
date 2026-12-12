#!/bin/bash
# R2 progress: stage, finished tasks, rate and estimated end of the training stages.
cd . || exit 1
now=$(date +%s); st=$(cat R2_START); el=$((now-st))
cnt() { t=0; d=0; while IFS='|' read -r m l c; do t=$((t+1)); [ -e "$m" ] && d=$((d+1)); done < "$1"; echo "$d $t"; }
read d1 t1 <<< "$(cnt queue_r2_1.txt)"; read d2 t2 <<< "$(cnt queue_r2_2.txt)"; read dc tc <<< "$(cnt queue_r2_cpu.txt)"
echo "time $(date +%H:%M) | stage: $(cat STAGE) | running $((el/60)) min"
echo "trainings $d1/$t1 | personalisation+evaluations $d2/$t2 | ridge (CPU) $dc/$tc"
dn=$((d1+d2)); tt=$((t1+t2))
if [ -f R2_DONE ]; then echo "FINISHED after $(( ($(cat R2_DONE)-st)/60 )) min"
elif [ $dn -gt 0 ] && [ $dn -lt $tt ]; then r=$((dn*3600/el)); rem=$(( (tt-dn)*el/dn )); echo "rate $r tasks/h | training stages end ~$(date -d "+$rem sec" +%H:%M) (+ ~30-40 min of analyses)"
fi
echo "GPU tasks running: $(ps -u $USER -o cmd | grep -c '[p]ython .*\(train_\|personalize\|eval_\|ssl_\|cls_delta\)') | GPU mem: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader | tr '\n' ' ')"
echo "logs with Traceback: $(grep -l Traceback logs/*.log 2>/dev/null | wc -l) $(grep -l Traceback logs/*.log 2>/dev/null | head -5 | tr '\n' ' ')"
grep FAILED master_r2.log 2>/dev/null | tail -5
