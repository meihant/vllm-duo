#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
export CODE=exp
source env.sh
export PYTHONPATH="$PYTHONPATH:$ROOT/testdeps"
python -m pytest -q test_experiment.py -k test_switch_independence
