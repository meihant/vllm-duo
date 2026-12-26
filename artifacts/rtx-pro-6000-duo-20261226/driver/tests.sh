set -eu
export CODE=exp
source ./env.sh
export PYTHONPATH="$PYTHONPATH:$ROOT/testdeps"
exec 9>/tmp/duo-$GPU.lock
flock 9
python -m pytest -q test_experiment.py exp/tests/dual_model/test_{history,state_machine,queued_progress,kv_budget,canary_defaults}.py
