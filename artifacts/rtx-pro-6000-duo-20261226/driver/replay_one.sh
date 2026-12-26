#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
source ./env.sh
exec 9>/tmp/duo-$GPU.lock
flock -n 9
export CODE=$(python -c 'import sys;from common import *; p=Path(sys.argv[1]);assert done_ok(p); assert info()["code_hash"]==load(p/"config.json")["manifest"];hw();print(load(p/"config.json")["code"])' "$1")
test "$CODE" = base || test "$CODE" = exp
source ./env.sh
dir=$(mktemp -d "$ROOT/repeat.XXXXXX")
cp "$1/config.json" "$dir"
echo "$dir"
python -u bench.py "$dir" > "$dir/log" 2>&1
