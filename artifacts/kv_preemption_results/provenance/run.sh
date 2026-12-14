#!/bin/bash
set -eu
cd /root/autodl-tmp/canary-src
export PATH=/root/autodl-tmp/envs/vllm-dual-py312/bin:$PATH PYTHONPATH=$PWD/hf_eval/code/all_states VLLM_ATTENTION_BACKEND=TRITON_ATTN OMP_NUM_THREADS=4 VLLM_ENABLE_V1_MULTIPROCESSING=0
python gpu256/watch.py "gpu256/$1.csv" &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true' EXIT
for mode in "${@:2}"; do
  date
  echo "$mode"
  timeout 1800 python -u gpu256/run.py --small-model ../models/Qwen3-0.6B --large-model ../models/Qwen3-8B --runtime runtime --router "$mode" --checkpoint checkpoints/native_three_margin.pt --input speed256/sample.jsonl --output "gpu256/$mode" > "gpu256/$mode.$1.log" 2>&1
  date
done
echo DONE
