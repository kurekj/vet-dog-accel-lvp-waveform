#!/bin/bash
# prints progress + ETA of the R1 pipeline
now=$(date +%s); st=$(cat R1_START 2>/dev/null || echo $now)
tot=$(wc -l < queue_r1.txt 2>/dev/null || echo 190)
done=$(ls runs/uwd[cb]_acc_f*/metrics.json 2>/dev/null | wc -l)
el=$((now-st))
if [ -f R1_DONE ]; then echo "R1 DONE (total $(( ($(cat R1_DONE)-st)/60 )) min)"; 
elif [ "$done" -gt 0 ] && [ "$done" -lt "$tot" ]; then echo "train $done/$tot, elapsed $((el/60)) min, ETA train $(( el*(tot-done)/done/60 )) min (+~10 min eval/analysis)";
else echo "train $done/$tot, elapsed $((el/60)) min; stage: $(tail -1 master_r1.log 2>/dev/null)"; fi
pgrep -f master_r1.sh >/dev/null && echo "master: running" || echo "master: NOT running"
grep -l -i "error\|Traceback" logs_r1/*.log 2>/dev/null | head -5
