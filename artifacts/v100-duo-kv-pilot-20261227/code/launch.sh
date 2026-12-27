#!/bin/bash
set -e
cd "$(dirname "$0")"
source env.sh
exec 8>launcher.lock
flock -n 8 || { echo "Launcher already active: $(cat launcher.pid)"; exit 1; }
echo $$ > launcher.pid
exec 9>gpu.lock
echo "PID $$ waiting for GPU lock $(date -Is)"
flock 9
echo $$ > job.pid
echo "PID $$ acquired $(date -Is)"
trap 'echo EXIT $? $(date -Is)' EXIT
test -s smoke.json
mkdir -p done probe
stage(){
 local name=$1; shift
 local hash
 hash=$( { printf '%s\n' "$@"; sha256sum "$1" engine.py run.py model_files.sha256 native_three_margin.pt split.json; } | sha256sum | cut -d ' ' -f 1)
 if [[ -e done/$name && $(cat done/$name) == "$hash" ]]; then return; fi
 echo "$name" > stage
 echo "$(date -Is)" "$name" "$@"
 python -u "$@" >>"logs/$name.log" 2>&1
 echo "$hash" > "done/$name"
}
if [[ $(find out/D/cal -name '*.json' | wc -l) -lt 16 || ! -s out/D/cal3500/000.json ]]; then
 stage cal run.py D 4 4096 cal cal3500
fi
stage gaps gaps.py
stage oracle_check smoke_paths.py oracle
stage cal8 run.py D 2 8192 cal7500
stage hf_check smoke_paths.py hf
stage fit quality.py fit
source next.sh
echo complete > stage
