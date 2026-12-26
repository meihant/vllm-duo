#!/bin/bash
set -eu
cd "$(dirname "$0")"
source env.sh
python - <<'PY'
from common import *
d=load('driver.json')
pid=d['pid']
assert identity(pid)==d['start_ticks'] and os.getpgid(pid)==d['pgid'] and Path(f'/proc/{pid}/cwd').resolve()==R
print(d)
print(load('progress.json'))
PY
tail -8 driver.log
