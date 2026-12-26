#!/bin/bash
set -eu
cd "$(dirname "$0")"
source ./env.sh
if ! flock -n "/tmp/duo-$GPU.lock" true; then echo "GPU lock held"; exit 1; fi
if command -v tmux >/dev/null; then
    session="duo_$(date +%Y%m%d_%H%M%S)"
    tmux new-session -d -s "$session" -c "$ROOT" "exec bash ./run_all.sh --resume $* >>driver.log 2>&1"
    echo "$session" >session.name
else
    nohup setsid bash ./run_all.sh --resume "$@" </dev/null >>driver.log 2>&1 &
    echo "$!" >launcher.pid
    echo "launcher $!"
fi
