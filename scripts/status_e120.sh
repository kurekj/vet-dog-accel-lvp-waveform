#!/bin/bash
cd . || exit 1
cnt() { t=0; d=0; while IFS='|' read -r m l c; do t=$((t+1)); [ -e "$m" ] && d=$((d+1)); done < "$1"; echo "$d $t"; }
read d1 t1 <<< "$(cnt queue_e120_1.txt)"; read d2 t2 <<< "$(cnt queue_e120_2.txt)"
echo "time $(date +%H:%M) | 120-epoch runs: trainings $d1/$t1 | personalisation $d2/$t2"
if [ -f E120_DONE ]; then echo "FINISHED after $(( ($(cat E120_DONE)-$(cat E120_START))/60 )) min"
elif [ -f E120_START ]; then el=$(( $(date +%s)-$(cat E120_START) )); n0=17; dn=$((d1+d2-n0)); tt=$((t1+t2-n0))
  [ $dn -gt 0 ] && echo "rate $((dn*3600/el)) tasks/h | end ~$(date -d "+$(( (tt-dn)*el/dn )) sec" +%H:%M)"
else echo "waiting for the main pipeline (R2_DONE)"; fi
echo "logs with Traceback: $(grep -l Traceback logs/*.log 2>/dev/null | wc -l) | GPU mem: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader | tr '\n' ' ')"
tail -2 master_e120.log
