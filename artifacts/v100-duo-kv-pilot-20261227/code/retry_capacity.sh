#!/bin/bash
source env.sh
exec 7>retry_capacity.lock
flock -n 7 || exit 0
echo $$ > retry_capacity.pid
echo "waiting for gpu.lock $(date -Is)"
exec 9>gpu.lock
flock 9
echo "acquired gpu.lock $(date -Is)"
mkdir -p capacity_retry
rc=0
for g in D B_4_1024; do
 for t in 8192 4096; do
   key="capacity_${g}_${t}"
   if test -e "capacity_retry/$key.json" || test -e "done/$key"; then continue; fi
   echo "$(date -Is) $key"
   if python -u capacity_recheck.py "$g" "$t" >"logs/recheck_$key.log" 2>&1; then
      sha256sum capacity_recheck.py >"done/recheck_$key"
   else
      echo "$(date -Is) $key failed"; rc=1
   fi
 done
done
echo "$(date -Is) exit $rc"
exit "$rc"
