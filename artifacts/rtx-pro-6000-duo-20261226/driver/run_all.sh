#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
source ./env.sh
exec python -u run.py "$@"
