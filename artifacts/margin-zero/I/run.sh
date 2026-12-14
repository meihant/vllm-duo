#!/bin/bash
set -eu
cd "$(dirname "$0")"
source /root/autodl-tmp/envs/vllm-dual-py312/bin/activate
export OMP_NUM_THREADS=8 HF_HUB_OFFLINE=1
for label in 1H 1I 2H 2I 3H 3I diagH diagI; do
    tree=${label: -1}
    export MARGIN_I_DIAG=0
    if [[ $label == diag* ]]; then export MARGIN_I_DIAG=1; fi
    echo "Starting $label $(date -Is)"
    (cd "$tree" && python benchmarks/benchmark_margin_zero.py G "$label" > "$label.log" 2>&1) || { tail -35 "$tree/$label.log"; exit 1; }
done
echo Complete
