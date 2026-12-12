<!-- markdownlint-disable MD041 -->
<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/vllm-project/vllm/main/docs/assets/logos/vllm-logo-text-dark.png">
    <img alt="vLLM" src="https://raw.githubusercontent.com/vllm-project/vllm/main/docs/assets/logos/vllm-logo-text-light.png" width="55%">
  </picture>
</p>

# vLLM-Duo

vLLM-Duo aims to accelerate LLM inference by reducing how often a large model
needs to run. It keeps a small and a large language model on one GPU and uses a
router to choose which model generates each token or span.

| Router | Small Language Model | Large Language Model | Router Link | vLLM-Duo Integration |
| --- | --- | --- | --- | --- |
| Entropy (heuristic) | Qwen3-0.6B | Qwen3-8B | [Implementation; no checkpoint](https://github.com/meihant/Canary/tree/main/baseline) | Pending (HF implementation available) |
| R2R | Qwen3-0.6B | Qwen3-8B | [Checkpoint](https://huggingface.co/nics-efc/R2R_router_collections/tree/main/Qwen3-0.6B%2BQwen3-8B) | Pending |
| CITER | Qwen3-0.6B | Qwen3-32B | [Checkpoint registry](https://github.com/meihant/Canary/blob/main/checkpoints/baselines.json) | Pending |
| Co-LLM | Co-LLM Qwen3-0.6B | Qwen3-32B | [Model registry](https://github.com/meihant/Canary/blob/main/checkpoints/baselines.json) | Pending |
| GRPO switch policy | Qwen3-0.6B | Qwen3-8B | [Checkpoint](https://github.com/meihant/vllm-duo/blob/main/grpo_switch_policy_2600.pt) | Adapter available |
| **Comb-Jellies (ours)** | Qwen3-0.6B | Qwen3-8B | [Checkpoint](https://github.com/meihant/comb_jellies_pub/tree/main/model/qwen3-0.6b-to-8b) | Adapter available |
| **Canary (ours)** | Qwen3-0.6B | Qwen3-8B | [Checkpoints](https://github.com/meihant/Canary/tree/main/checkpoints) | `native_three_margin` adapter available |

Separate KV caches keep both models aligned with the accepted output. It supports local inference
and an OpenAI-compatible server with the same configuration. The examples use
Qwen3-0.6B and Qwen3-8B.

## Environment setup

Use Linux, an NVIDIA GPU with enough memory for both models and their KV caches,
and a driver compatible with CUDA 12.9. Install CUDA-enabled PyTorch before
installing vLLM.

```bash
conda create -n vllm-duo python=3.12 git git-lfs -y
conda activate vllm-duo
GIT_LFS_SKIP_SMUDGE=1 git clone --branch main https://github.com/meihant/vllm-duo.git
cd vllm-duo

python -m pip install --upgrade pip
python -m pip install torch==2.9.0 torchvision==0.24.0 torchaudio==2.9.0 \
  --index-url https://download.pytorch.org/whl/cu129
python -m pip install vllm==0.11.2 -r requirements/build.txt 'huggingface-hub[cli]>=0.28,<1'
python -m pip download --no-deps vllm==0.11.2 --dest .wheels
VLLM_USE_PRECOMPILED=1 \
VLLM_PRECOMPILED_WHEEL_LOCATION="$(find "$PWD/.wheels" -name 'vllm-0.11.2-*.whl' -print -quit)" \
  python -m pip install --no-build-isolation --no-deps -e .
python -c 'import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name(0))'

huggingface-cli download Qwen/Qwen3-0.6B --local-dir models/Qwen3-0.6B
huggingface-cli download Qwen/Qwen3-8B --local-dir models/Qwen3-8B
```

Choose a router from the [supported routers](https://github.com/meihant/vllm-duo/blob/main/docs/supported_routers.md), prepare
its source and checkpoint, and copy its example configuration to `router.json`.
Set `model` to the small-model path. Under `additional_config.dual_model`, set
`large_model`, `router_type`, `router_source`, and `router_checkpoint` as needed.
Relative paths are resolved from the working directory; run the following
commands from the repository root with the Conda environment active.

## Local inference

```bash
python -m vllm_dual run --config router.json \
  --prompt 'The capital of France is' --max-tokens 512 \
  --output-json artifacts/generation.json
```

The command prints and saves the generated text, token IDs, elapsed generation
time, and tokens per second. Timing includes prefill and decoding, and excludes
model loading. The default context limit is 2,048 tokens, including input and
output; configure `max_model_len` and `max_num_batched_tokens` together to change
it. The output limit is 512 tokens, including for GSM8K.

## OpenAI-compatible server

Stop the local inference process before starting the server on the same GPU.

```bash
python -m vllm_dual serve --config router.json --host 127.0.0.1 --port 8000
```

In another terminal, wait for the health check to succeed, then send a request:

```bash
curl --fail http://127.0.0.1:8000/health
curl --fail http://127.0.0.1:8000/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"vllm-duo","prompt":"The capital of France is","temperature":0,"max_tokens":512}'
```

Both commands use the same configuration. Switching routers or checkpoints only
requires editing `router.json`; the commands and client requests stay the same.

Built on [vLLM](https://github.com/vllm-project/vllm). See [LICENSE](LICENSE) for
license terms.
