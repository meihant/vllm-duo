#!/bin/bash
set -eu
cd "$(dirname "$0")"
source /root/autodl-tmp/envs/vllm-dual-py312/bin/activate
export OMP_NUM_THREADS=8 HF_HUB_OFFLINE=1 MARGIN_I_DIAG=0
for label in recordH recordI 1H 1I 2H 2I 3H 3I; do
    tree=${label: -1}
    export TRAJECTORY_MODE=replay TRAJECTORY_PATH="$PWD/H/results/trace.json.gz"
    if [[ $label == record* ]]; then
        export TRAJECTORY_MODE=record TRAJECTORY_PATH="$PWD/$tree/results/trace.json.gz"
    fi
    echo "Starting $label $(date -Is)"
    (cd "$tree" && python benchmarks/benchmark_margin_zero.py G "$label" > "$label.log" 2>&1) || { tail -35 "$tree/$label.log"; exit 1; }
done
echo Complete
