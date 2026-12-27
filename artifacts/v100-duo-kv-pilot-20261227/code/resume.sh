#!/bin/bash
cd "$(dirname "$0")"
mkdir -p logs
nohup bash launch.sh </dev/null >> logs/driver 2>&1 &
echo $!
