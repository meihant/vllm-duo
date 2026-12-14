#!/bin/bash
# Run only in the prepared Canary environment, with a fresh phase2/runs directory.
set -eu
cd /root/autodl-tmp/canary-src
export PATH=/root/autodl-tmp/envs/vllm-dual-py312/bin:$PATH
python - <<'PY'
import gzip,hashlib
from pathlib import Path
def materialize(out,raw):
    if out.exists():
        assert out.read_bytes()==raw, 'existing file differs: '+str(out)
        return
    out.parent.mkdir(exist_ok=True,parents=True)
    with out.open('xb') as f:f.write(raw)
p=Path('phase2')
materialize(Path('gpu256/watch.py'),(p/'watch.py').read_bytes())
materialize(Path('speed256/sample.jsonl'),(p/'sample.jsonl').read_bytes())
for d in (p/'prior').iterdir():
    if not d.is_dir():continue
    for key in ('questions.jsonl','config.json','result.json','tokens.jsonl'):
        out=Path('kv_lab/runs')/d.name/key
        if (d/key).exists():materialize(out,(d/key).read_bytes())
        if (d/(key+'.gz')).exists():materialize(out,gzip.decompress((d/(key+'.gz')).read_bytes()))
PY
bash phase2/code/build.sh
if test "$#" -gt 0; then
    bash phase2/code/env.sh "$@"
    exit
fi
bash phase2/code/env.sh F.short.same1 F.short.2 F.short.fixed.same3 F.short.fixed.4 F.short.fixed.mix1 F.short.fixed.mix2
(cd phase2 && python code/cases.py)
bash phase2/code/env.sh A.replay.1 F-cap.replay.1 F.replay.1 P8.replay.1 F.replay.2 P8.replay.2 F.replay.3 P8.replay.3 R256.replay.1
bash phase2/code/env.sh F.replay.profile P8.replay.profile F.mix.1 F.mix.2 F.mix.3
(cd phase2 && python code/account.py F.replay.profile P8.replay.profile)
# Replay the single upper-bound test chosen for this machine and trace.
bash phase2/code/env.sh F.replay.control F.replay.oracle F.replay.profile.oracle
(cd phase2 && python code/account.py F.replay.profile.oracle && python code/bundle.py)

