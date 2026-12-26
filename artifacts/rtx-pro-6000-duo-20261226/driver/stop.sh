#!/bin/bash
set -eu
cd "$(dirname "$0")"
source ./env.sh
python - <<'PY'
from common import *
d=load('driver.json')
pid=d['pid']
assert d['root']==str(R) and d['start_ticks']==identity(pid) and os.getpgid(pid)==d['pgid'] and Path(f'/proc/{pid}/cwd').resolve()==R
os.kill(pid,signal.SIGTERM)
print('stop requested',pid)
PY
