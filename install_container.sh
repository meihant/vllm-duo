#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "$0")/tools/container_env.sh"
case "${1:-}" in
    ""|--prepare-only) ;;
    *) echo "Usage: bash install_container.sh [--prepare-only]" >&2; exit 2 ;;
esac

mkdir -p "$WORK"/{images,envs,wheels,cache/apptainer} "$APPTAINER_TMPDIR"
wheel="$WORK/wheels/transformers-4.57.6-py3-none-any.whl"
if [[ ! -f "$wheel" ]]; then
    "${PYTHON:-$(command -v python3.11 || command -v python3)}" -m pip download \
        --only-binary=:all: --no-deps --dest "$WORK/wheels" transformers==4.57.6
fi
echo "4c9e9de11333ddfe5114bc872c9f370509198acf0b87a832a0ab9458e2bd0550  $wheel" | sha256sum -c -
if [[ ! -e "$SIF" ]]; then
    apptainer build --arch "$ARCH" --mksquashfs-args "-processors 4" "$SIF" "docker://vllm/vllm-openai:v$VERSION"
fi
apptainer sif list "$SIF" | grep -F "System/$ARCH)" >/dev/null
echo "Image ready: $SIF"
if [[ ${1:-} == --prepare-only ]]; then exit 0; fi

# Supply native extensions from the image while running this checkout's Python.
apptainer exec "${BIND[@]}" "$SIF" bash -seu -- "$VENV" "$REPO" "$wheel" <<'CONTAINER'
if [[ ! -f "$1/pyvenv.cfg" ]]; then
    python3.12 -m venv --system-site-packages "$1"
fi
source "$1/bin/activate"
python -m pip install --no-index "$3"
base=$(python -c 'from importlib.metadata import distribution; print(distribution("vllm").locate_file("vllm"))')
for src in "$base"/*.so "$base"/{_version.py,vllm_flash_attn,third_party/triton_kernels}; do
    dest="$2/vllm/${src#"$base/"}"
    if [[ ! "$src" -ef "$dest" ]]; then
        ln -sT "$src" "$dest"
    fi
done
test -f "$2/vllm/_C.abi3.so"
PYTHONPATH="$2" python - <<'PY'
from pathlib import Path
import transformers, vllm, vllm_dual

for module in (vllm, vllm_dual):
    assert Path(module.__file__).resolve().is_relative_to(Path.cwd()), module.__file__
assert vllm.__version__.split("+")[0] == "0.12.0", vllm.__version__
assert transformers.__version__ == "4.57.6"
print("Ready", vllm.__version__, transformers.__version__)
PY
CONTAINER
