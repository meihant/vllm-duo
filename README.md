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

| Router | Small Language Model | Large Language Model | Router Link |
| --- | --- | --- | --- |
| Entropy (heuristic) | Qwen3-0.6B | Qwen3-8B | |
| R2R | Qwen3-0.6B | Qwen3-8B | [Checkpoint](https://huggingface.co/nics-efc/R2R_router_collections/tree/main/Qwen3-0.6B%2BQwen3-8B) |
| CITER | Qwen3-0.6B | Qwen3-32B | [Checkpoint registry](https://github.com/meihant/Canary/blob/main/checkpoints/baselines.json) |
| Co-LLM | Co-LLM Qwen3-0.6B | Qwen3-32B | [Model registry](https://github.com/meihant/Canary/blob/main/checkpoints/baselines.json) |
| Comb-Jellies | Qwen3-0.6B | Qwen3-8B | [Checkpoint](https://github.com/meihant/comb_jellies_pub/tree/main/model/qwen3-0.6b-to-8b) |
| Canary | Qwen3-0.6B | Qwen3-8B | [Checkpoints](https://github.com/meihant/Canary/tree/main/checkpoints) |

Separate KV caches keep both models aligned with the accepted output. It supports local inference
and an OpenAI-compatible server with the same configuration. The setup below uses
Qwen3-0.6B and Qwen3-8B. For CITER and Co-LLM, see the [32B setup](docs/supported_routers.md#citer).
Co-LLM also requires its trained small model.

## Conda setup

Use Linux with an NVIDIA GPU. For a fresh checkout, run

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone --depth 1 --branch v1.4 https://github.com/meihant/vllm-duo.git
cd vllm-duo
conda create -n vllm-duo python=3.12 pip -y
conda activate vllm-duo
python -m pip install vllm==0.11.2 transformers==4.57.6
cp -asn "$CONDA_PREFIX/lib/python3.12/site-packages/vllm/." vllm/
export VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_ATTENTION_BACKEND=FLASH_ATTN
```

The `cp` command links missing wheel files, including CUDA extensions. Run
`python -m vllm_dual` from this checkout with the environment active so Python
loads the local `vllm` and `vllm_dual` sources. To use this checkout from
[Canary](https://github.com/meihant/canary_pub#inference), pass its absolute path
to `inference.py --runtime`.

For a first run with entropy routing, copy the example configuration.

```bash
cp examples/routers/entropy.json router.json
```

For other policies, follow the [router instructions](docs/supported_routers.md)
and copy the corresponding example configuration to `router.json`.
Set `model` to the local small-model path. Under `additional_config.dual_model`, set
`large_model`, `router_type`, `router_source`, and `router_checkpoint` as needed.
Run from the repository root. For the short check, set `enforce_eager` to
`true`, `distributed_executor_backend` to `"uni"`, `max_model_len` and
`max_num_batched_tokens` to 256, and `max_num_seqs` to 2 at the top level
of `router.json`.

## Local inference

For batch workloads, the [queued decoding guide](docs/benchmarking/queued-decoding.md)
explains how to set the large-model flush threshold, waiting time, and CUDA
Graph capture size independently of request concurrency.

```bash
python -m vllm_dual run --config router.json \
  --prompt 'The capital of France is' --max-tokens 8 \
  --output-json artifacts/generation.json
```

The command prints and saves the generated text, token IDs, elapsed generation
time, and tokens per second. Timing includes prefill and decoding, and excludes
model loading. The eight-token limit is only for this check. Set
`max_model_len` and `max_num_batched_tokens` together for longer inputs and outputs.

Built on [vLLM](https://github.com/vllm-project/vllm). See [LICENSE](LICENSE) for
license terms.
