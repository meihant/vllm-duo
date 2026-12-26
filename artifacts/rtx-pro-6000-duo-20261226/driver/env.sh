ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd "$ROOT"
export PATH=/root/autodl-tmp/envs/vllm-dual-py312/bin:/usr/local/cuda/bin:/usr/local/bin:/usr/bin:/bin
export GPU=GPU-4640d73b-5520-566c-2a1c-3a4305065ee0
case "${CUDA_VISIBLE_DEVICES-unset}" in unset|0|"$GPU") ;; *) echo "GPU assignment mismatch"; exit 33;; esac
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_ATTENTION_BACKEND=TRITON_ATTN HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false VLLM_NO_USAGE_STATS=1
export PYTHONPATH="$ROOT/${CODE:-base}:$ROOT/canary:$ROOT"
ulimit -c 0
