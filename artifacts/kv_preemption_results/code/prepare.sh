#!/bin/bash
# Start in canary-src. runtime is a copy of the earlier patched v1.4 adapter.
set -eu
test -f runtime/vllm_dual/native.py
mkdir -p kv_lab/runtime/vllm_dual
cp runtime/vllm_dual/*.py kv_lab/runtime/vllm_dual/
/root/autodl-tmp/envs/vllm-dual-py312/bin/python - <<'PY'
from pathlib import Path
p=Path('kv_lab/runtime/vllm_dual/scheduler.py')
s=p.read_text()
assert 'positions >= 2 * self.max_num_running_reqs' in s
assert '* 2  # FP16 bytes.' in s
s=s.replace('positions >= 2 * self.max_num_running_reqs','positions >= 2 * self.scheduler_config.max_num_seqs')
s=s.replace('* 2  # FP16 bytes.', '* (1 if self.vllm_config.cache_config.cache_dtype.startswith("fp8") else 2)')
p.write_text(s)
PY
