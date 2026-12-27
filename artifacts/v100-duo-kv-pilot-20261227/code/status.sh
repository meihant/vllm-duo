#!/bin/bash
cd "$(dirname "$0")"
date -Is
for pid in $(cat launcher.pid job.pid 2>/dev/null|sort -u); do
 if [[ "$(readlink /proc/$pid/cwd)" == "$PWD" ]];then
   ps -p "$pid" --ppid "$pid" -o pid,ppid,etime,stat,args | cut -c1-190
 fi
done
tail -5 logs/driver
s=$(cat stage)
echo "$s"
if [[ -f logs/$s.log ]];then tail -5 "logs/$s.log"|cut -c1-200;fi
if [[ -f logs/warnings ]];then tail -5 logs/warnings;fi
find out -name '*.json' -printf '%h\n' | sort| uniq -c
nvidia-smi --query-gpu=uuid,memory.used,utilization.gpu --format=csv
