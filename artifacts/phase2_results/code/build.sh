#!/bin/bash
set -eu
pkg=/root/autodl-tmp/envs/vllm-dual-py312/lib/python3.12/site-packages/nvidia
g++ -O2 -fPIC -shared -std=c++17 -I"$pkg/cuda_cupti/include" -I"$pkg/cuda_runtime/include" -I/usr/local/cuda/include phase2/code/activity.cpp -L"$pkg/cuda_cupti/lib" -Wl,-rpath,"$pkg/cuda_cupti/lib" -l:libcupti.so.12 -o phase2/activity.so
