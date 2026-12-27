#!/bin/bash
# Run in a fresh directory beside the base vLLM source and model folders.
source env.sh
test ! -e base
mkdir base
cp -a ../vllm-dual-model/vllm ../vllm-dual-model/vllm.egg-info base/
(cd base && patch -p1 <../duo.patch)
if [[ ! -e native_three_margin.pt ]];then cp canary/checkpoints/native_three_margin.pt .;fi
test "$(git hash-object native_three_margin.pt)" = af3d593bf4dbdfbd9c1c8390bb997f5e364d00ba
sha256sum ../models/Qwen3-*/{*.json,*.safetensors} base/vllm/*.so >model_files.sha256
python data.py >logs/data.log
python -u engine.py >logs/smoke 2>&1
bash resume.sh
