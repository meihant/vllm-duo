#!/usr/bin/env bash
set -euo pipefail
: "${CANARY_WORK:?Set CANARY_WORK to a directory outside the checkout}"
mkdir -p "$CANARY_WORK"/{models,cache,envs}
work=$(realpath "$CANARY_WORK")
export HF_HOME="$work/cache/huggingface" PIP_CACHE_DIR="$work/cache/pip"

# Keep the adapter, checkpoint and model checksums at one published revision.
revision=2357c00bbb176e0015339de34d45fb9518a73dc1
pub="$work/canary_pub"
if [[ ! -e "$pub" ]]; then
    stage=$(mktemp -d "$work/pub.XXXXXXXX")
    git init -q "$stage"
    git -C "$stage" remote add origin https://github.com/meihant/canary_pub.git
    git -C "$stage" sparse-checkout set --no-cone '/tools/' '/train/configs/' \
        '/checkpoints/native_margin_three_0.6_32B.pt'
    git -C "$stage" fetch --depth 1 --filter=blob:none origin "$revision"
    git -C "$stage" checkout -q --detach FETCH_HEAD
    mv -T "$stage" "$pub"
fi
if [[ $(git -C "$pub" rev-parse HEAD) != "$revision" ]]; then
    echo "Expected canary_pub $revision at $pub. Choose a fresh CANARY_WORK." >&2
    exit 1
fi
test -s "$pub/tools/vllm_duo/router.py"
echo "769b8ba1610c871ae7985eca4a16cd1023f93da7f9d8cf0f60d47524a5829f92  $pub/checkpoints/native_margin_three_0.6_32B.pt" | sha256sum -c -

# Only the download host needs Hugging Face Hub.
download() {
    local env_dir="$work/envs/download-$(uname -m)"
    if [[ ! -x "$env_dir/bin/hf" ]]; then
        "${PYTHON:-$(command -v python3.11 || command -v python3)}" -m venv "$env_dir"
        "$env_dir/bin/python" -m pip install huggingface-hub==0.36.0 >&2
    fi
    "$env_dir/bin/hf" download "$@"
}

model() {
    local path="$work/models/$1"
    if [[ ! -L "$path" ]]; then
        download "Qwen/$1" --revision "$2" --local-dir "$path" \
            --include '*.json' '*.safetensors' '*.txt' '*.jinja'
    fi
    echo "Checking $1"
    (cd "$path" && sha256sum --quiet -c "$pub/train/configs/$1.sha256")
}
model Qwen3-0.6B c1899de289a04d12100db370d81485cdf75e47ca
model Qwen3-32B 9216db5781bf21249d130ec9da846c4624c16137

head_dir="$work/baseline_assets/gsm8k_06b_32b/citer"
mkdir -p "$head_dir"
head_file="$head_dir/confidence_model.pth"
sha=f5fa3efea741778bd8fa89f23ec0022c86077b06d5af5e8729bb39acce92275a
if [[ ! -s "$head_file" ]]; then
    cached=$(download nics-efc/CITER_Qwen3_0_6B_Qwen3_32B confidence_model.pth \
        --revision e9575a67afaeae39d134bd4ae10ffa2b26e78da1)
    echo "$sha  $cached" | sha256sum -c -
    cp "$cached" "$head_file"
fi
echo "$sha  $head_file" | sha256sum -c -
