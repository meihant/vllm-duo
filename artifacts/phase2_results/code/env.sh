#!/bin/bash
set -eu
cd /root/autodl-tmp/canary-src
export PATH=/root/autodl-tmp/envs/vllm-dual-py312/bin:$PATH
export OMP_NUM_THREADS=4 VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_ATTENTION_BACKEND=TRITON_ATTN HF_HUB_OFFLINE=1
export PYTHONPATH=$PWD/hf_eval/code/all_states
ulimit -c 0
mkdir -p phase2/runs
exec 9>phase2/lock
flock -n 9 || exit 91
for label in "$@"; do
  run=phase2/runs/$label
  mkdir -p "$run"
  if test -s "$run/result.json"; then continue; fi
  date; echo "Launching $label"
  python -u gpu256/watch.py "$run/power.csv" 9>&- &
  mon=$!
  trap 'kill "$mon" 2>/dev/null || true' EXIT
  timeout 2100 python -u phase2/code/experiment.py "$label" >"$run/engine.log" 2>&1 || { tail -30 "$run/engine.log"; exit 1; }
  kill "$mon" 2>/dev/null || true
  wait "$mon" 2>/dev/null || true
  trap - EXIT
  tail -3 "$run/engine.log" | cut -c1-240
done
date; echo COMPLETE
