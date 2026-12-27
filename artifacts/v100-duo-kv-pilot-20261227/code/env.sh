set -eo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
export RUN_ROOT=$PWD
# Portable copy. Set both variables for the dedicated host and GPU.
test "$(hostname)" = "${PILOT_HOST:?set PILOT_HOST}"
test "$(nvidia-smi --query-gpu=uuid --format=csv,noheader)" = "${PILOT_GPU_UUID:?set PILOT_GPU_UUID}"
source "${PILOT_VENV:?set PILOT_VENV}/bin/activate"
export PYTHONPATH=$PWD/duo:$PWD/canary:$PWD/base:$PWD/extra
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=6 VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_ATTENTION_BACKEND=TRITON_ATTN
export TRITON_CACHE_DIR=$PWD/cache/triton VLLM_CACHE_ROOT=$PWD/cache/vllm TORCHINDUCTOR_CACHE_DIR=$PWD/cache/torch PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES=0 TOKENIZERS_PARALLELISM=false
mkdir -p logs out cache
