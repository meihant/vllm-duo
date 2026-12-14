#!/bin/bash
set -eu
cd "$(dirname "$0")"
source /root/autodl-tmp/envs/vllm-dual-py312/bin/activate
export OMP_NUM_THREADS=8 HF_HUB_OFFLINE=1
for label in 1G 1H 2G 2H 3G 3H diag; do
    tree=${label: -1}
    if [[ $label == diag ]]; then tree=diag; fi
    if [[ -s "$tree/results/$label.json" ]]; then continue; fi
    echo "Starting $label $(date -Is)"
    (cd "$tree" && python benchmarks/benchmark_margin_zero.py G "$label" > "$label.log" 2>&1) || { tail -30 "$tree/$label.log"; exit 1; }
done
echo Complete
