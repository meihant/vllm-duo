#!/bin/bash
set -eu
source /root/autodl-tmp/envs/vllm-dual-py312/bin/activate
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8 DUAL_IMPL_ROOT="$PWD"
models=/root/autodl-tmp/models
status=0
for mode in grpo large; do
 name=b256-o2048-$mode
 if test -s "$name/result.json"; then continue; fi
 flags=()
 if test "$mode" = grpo; then flags=(--queue-large --checkpoint "$models/grpo_switch_policy_2600.pt"); fi
 echo "Starting $name $(date -Is)"
 if ! python benchmarks/benchmark_grpo_router.py "$mode" --batch 256 --output-tokens 2048 --models "$models" --router-large-threshold 0.6475 --kv-budget-gib 64 "${flags[@]}" --out "$name" > "$name.log" 2>&1; then tail -35 "$name.log"; status=1; fi
done
if test "$status" != 0; then exit "$status"; fi
python - <<'PY' > summary.md.tmp
from pathlib import Path
import json, statistics
d,n=[json.loads((Path('b256-o2048-'+m)/'result.json').read_text()) for m in ('grpo','large')]
assert d['input_sha256']==n['input_sha256']
assert d['requests']==n['requests']==1024 and d['total_output_tokens']==n['total_output_tokens']==2097152
for v in (d,n):
 assert len(v['runs'])==3
 print(v['mode'], 'median tok/s', v['median_tok_s'])
 for r in v['runs']:
  print('  rep',r['rep'],'tok/s',round(r['tok_s'],2),'peak',r['peak_active_decode'],'late resident mean',round(r['late_mean_resident'],1),'preemptions/resumptions',r['preemptions'],r['resumptions'],'8B fraction',round(r['large_route_fraction'],4))
print('V2 / native 8B:', d['median_tok_s']/n['median_tok_s'])
PY
mv summary.md.tmp summary.md
cat summary.md
