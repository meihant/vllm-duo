#!/bin/bash
set -eu
source /root/autodl-tmp/envs/vllm-dual-py312/bin/activate
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8
mkdir -p results
for label in 1G 1E 2E 2G 3G 3E; do
    group=G
    if [[ ${label:1} == E ]]; then group=E-real; fi
    audit=()
    if [[ ${label:0:1} == 1 ]]; then audit=(--diagnostic readback); fi
    echo "Starting $label $(date -Is)"
    python benchmarks/benchmark_margin_zero.py "$group" "$label" "${audit[@]}" > "$label.log" 2>&1 || { tail -40 "$label.log"; exit 1; }
    tail -1 "$label.log"
done
echo Complete
