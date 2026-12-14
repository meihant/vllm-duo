#!/bin/bash
set -eu
cd "$(dirname "$0")"
source /root/autodl-tmp/envs/vllm-dual-py312/bin/activate
export OMP_NUM_THREADS=8
src=/root/autodl-tmp/H-mixed-profile-myOdDS
pkg=/root/autodl-tmp/envs/vllm-dual-py312/lib/python3.12/site-packages/nvidia
cp "$src/activity.so" .
g++ -O2 -fPIC -shared -std=c++17 -I"$pkg/cublas/include" -I"$pkg/cuda_runtime/include" -I/usr/local/cuda/include lt.cpp -L"$pkg/cublas/lib" -Wl,-rpath,"$pkg/cublas/lib" -l:libcublasLt.so.12 -o lt.so
python shapes.py "$src"
python -u replay.py
