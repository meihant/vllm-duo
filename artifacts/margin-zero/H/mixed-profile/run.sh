#!/bin/bash
set -eu
cd "$(dirname "$0")"
source /root/autodl-tmp/envs/vllm-dual-py312/bin/activate
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8
pkg=/root/autodl-tmp/envs/vllm-dual-py312/lib/python3.12/site-packages/nvidia
g++ -O2 -fPIC -shared -std=c++17 -I"$pkg/cuda_cupti/include" -I"$pkg/cuda_runtime/include" -I/usr/local/cuda/include activity.cpp -L"$pkg/cuda_cupti/lib" -Wl,-rpath,"$pkg/cuda_cupti/lib" -l:libcupti.so.12 -o activity.so
python benchmarks/benchmark_margin_zero.py G H-mixed
