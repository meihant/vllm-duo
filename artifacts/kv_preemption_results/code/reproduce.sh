#!/bin/bash
# Usage from canary-src (771b953) with the package unpacked as kv_lab/.
set -eu
test -f kv_lab/runtime/vllm_dual/native.py
export PATH=/root/autodl-tmp/envs/vllm-dual-py312/bin:$PATH
mkdir -p gpu256 speed256/graph
test -f gpu256/watch.py || cp kv_lab/provenance/watch.py gpu256/
test -f speed256/sample.jsonl || cp kv_lab/provenance/sample.jsonl speed256/
echo '51dfa519522d96a9bf2e7ee2116397ced45e7637334832ff95d0d6e23826e481  speed256/sample.jsonl' | sha256sum -c -
if ! test -f gpu256/activity.so; then
  pkg=/root/autodl-tmp/envs/vllm-dual-py312/lib/python3.12/site-packages/nvidia
  g++ -O2 -fPIC -shared -std=c++17 -I"$pkg/cuda_cupti/include" -I"$pkg/cuda_runtime/include" -I/usr/local/cuda/include kv_lab/code/activity.cpp -L"$pkg/cuda_cupti/lib" -Wl,-rpath,"$pkg/cuda_cupti/lib" -l:libcupti.so.12 -o gpu256/activity.so
fi
if [ "$#" -gt 0 ]; then
  bash kv_lab/code/env.sh "$@"
else
  python -u kv_lab/code/matrix.py
fi
