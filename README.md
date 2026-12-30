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
| R2R | Qwen3-0.6B | Qwen3-8B | [Checkpoint](https://huggingface.co/nics-efc/R2R_router_collections/tree/main/Qwen3-0.6B%2BQwen3-8B) |
| CITER | Qwen3-0.6B | Qwen3-32B | [Checkpoint registry](https://github.com/meihant/canary_pub/blob/main/checkpoints/baselines.json) |
| Co-LLM | Co-LLM Qwen3-0.6B | Qwen3-32B | [Model registry](https://github.com/meihant/canary_pub/blob/main/checkpoints/baselines.json) |
| Comb-Jellies | Qwen3-0.6B | Qwen3-8B | [Checkpoint](https://github.com/meihant/comb_jellies_pub/tree/main/model/qwen3-0.6b-to-8b) |
| Canary | Qwen3-0.6B | Qwen3-8B | [Checkpoints](https://github.com/meihant/canary_pub/tree/main/checkpoints) |

Separate KV caches keep both models aligned with the accepted output. It supports local inference
and an OpenAI-compatible server with the same configuration. The examples use
Qwen3-0.6B and Qwen3-8B.

## Environment setup

Use Linux, Apptainer, Git, Python 3.11 with pip and one NVIDIA GPU with
at least 80 GB of memory. Keep the image, environments and weights in a
shared directory outside the checkout.

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone --depth 1 https://github.com/meihant/vllm-duo.git
cd vllm-duo
export CANARY_WORK="$HOME/vllm-duo-work"
bash install_container.sh
bash download.sh
```

The installer pairs this checkout with the vLLM 0.12.0 container. The download
script fetches the Canary adapter and verifies Qwen3-0.6B, Qwen3-32B and both router
checkpoints. To reuse existing models, link their directories under
`$CANARY_WORK/models/` before downloading.

For an offline GPU node, run `bash install_container.sh --prepare-only` and
`bash download.sh` on the login node. Set `CANARY_ARCH=arm64` for an ARM GPU
host or `amd64` for x86-64. Then run `bash install_container.sh` on the GPU
node with the same checkout and `CANARY_WORK`.

## Local inference

The quick start uses Canary with Qwen3-0.6B and Qwen3-32B, a threshold of
0.45 and a 32,768-token context.

```bash
bash run.sh inference.py --router canary --prompt 'What is the capital of France?' \
  --output-json artifacts/generation.json --save-config router.json
```

Omit `--router` to use CITER at 0.915. Override the threshold with
`--threshold` and the 512-token output limit with `--max-tokens`.
The JSON records the reply, token IDs, large-model token count and generation
speed. For the server below, run `bash run.sh -m vllm_dual serve --config router.json --host 127.0.0.1 --port 8000`
to use the same container.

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
