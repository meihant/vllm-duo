#!/usr/bin/env bash
set -eo pipefail
source /root/autodl-tmp/envs/vllm-dual-py312/bin/activate
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8
export PYTHONPATH="$PWD:/root/autodl-tmp/vllm-dual-model${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p results
measure() {
    local group=$1 label=$2
    shift 2
    if [[ -s results/$label.json ]]; then return; fi
    echo "Starting $label $(date -Is)"
    python benchmarks/benchmark_margin_zero.py "$group" "$label" "$@" > "$label.log" 2>&1 || { tail -40 "$label.log"; return 1; }
    tail -1 "$label.log"
}
if [[ ! -s results/pools.json ]]; then measure probe probe; fi
for label in 1A 1B 1C 1D 1E 1F 1G 1R 2R 2G 2F 2E 2D 2C 2B 2A 3C 3F 3B 3D 3A 3E 3G 3R; do
    group=${label:1}
    if [[ $group == R ]]; then group=E-real; fi
    audit=()
    if [[ $label == 1R || $label == 1G ]]; then audit=(--diagnostic readback); fi
    measure "$group" "$label" "${audit[@]}"
done
measure C replay --diagnostic replay
for group in C E F; do measure "$group" "profile-$group" --diagnostic events; done
echo "Complete $(date -Is)"
