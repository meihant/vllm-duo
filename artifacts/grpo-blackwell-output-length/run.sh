#!/usr/bin/env bash
# Run from the experiment directory containing benchmarks/ and summarize.py.
set -eu
exec 9>.length-sweep.lock
flock -n 9 || exit 0
# On handover, let the already-running session and any surviving GPU worker finish.
if [[ -n ${1:-} ]]; then
  while ps -s "$1" -o stat= | grep -qv '^[[:space:]]*Z'; do sleep 5; done
fi
source /root/autodl-tmp/envs/vllm-dual-py312/bin/activate
export OMP_NUM_THREADS=8 HF_HUB_OFFLINE=1 DUAL_IMPL_ROOT=/root/autodl-tmp/vllm-dual-model
models=/root/autodl-tmp/models
for length in 32 128 512; do
  for batch in 128 256; do
    modes=(grpo large)
    if [[ "$batch" == 256 ]]; then modes=(large grpo); fi
    for mode in "${modes[@]}"; do
      name=b${batch}-o${length}-$mode
      if [[ -s "$name/result.json" ]]; then continue; fi
      if [[ -e "$name" || -e "$name.log" ]]; then
        previous=$(mktemp -d "$name-interrupted-XXXXXX")
        if [[ -e "$name" ]]; then mv "$name" "$previous/"; fi
        if [[ -e "$name.log" ]]; then mv "$name.log" "$previous/"; fi
      fi
      flags=()
      if [[ "$mode" == grpo ]]; then flags=(--queue-large --checkpoint "$models/grpo_switch_policy_2600.pt"); fi
      echo "Starting $name"
      python benchmarks/benchmark_grpo_router.py "$mode" --batch "$batch" --output-tokens "$length" \
        --models "$models" --router-large-threshold 0.6475 "${flags[@]}" --out "$name" > "$name.log" 2>&1 || {
        tail -40 "$name.log"
        exit 1
      }
    done
  done
done
python summarize.py > summary.md.tmp
mv summary.md.tmp summary.md
echo "Verified all 12 runs. Results are in summary.md."
