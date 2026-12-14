#!/bin/bash
# Run in the experiment directory containing benchmarks/ and vllm_dual/.
set -euo pipefail
source /root/autodl-tmp/envs/vllm-dual-py312/bin/activate
export OMP_NUM_THREADS=8 HF_HUB_OFFLINE=1 DUAL_IMPL_ROOT="$PWD"
models=/root/autodl-tmp/models
for variant in v3 large v2; do
    if [[ -s "$variant/result.json" ]]; then continue; fi
    mode=grpo
    flags=(--queue-large --checkpoint "$models/grpo_switch_policy_2600.pt")
    case "$variant" in
        v3) flags+=(--merge-route-readback) ;;
        large) mode=large; flags=() ;;
    esac
    echo "START $variant $(date -Is)"
    python benchmarks/benchmark_grpo_router.py "$mode" --batch 256 --output-tokens 2000 \
        --models "$models" --router-large-threshold 0.6475 --kv-budget-gib 64 \
        "${flags[@]}" --out "$variant" > "$variant.log" 2>&1 || { tail -40 "$variant.log"; exit 1; }
    echo "DONE $variant $(date -Is)"
done
python summarize.py > summary.txt
cat summary.txt
