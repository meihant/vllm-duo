#!/bin/bash
source env.sh
exec 7>retry_mapping.lock
flock -n 7 || exit 0
echo $$ > retry_mapping.pid
trap 'echo "exit $? $(date -Is)"' EXIT
echo "waiting on gpu.lock $(date -Is)"
exec 9>gpu.lock
flock 9
echo "acquired gpu.lock $(date -Is)"
python -u retry_mapping.py
sha256sum retry_mapping.py quality.py > done/mapping_retry
python report.py
