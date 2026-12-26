set -eu
source ./env.sh
exec 9>/tmp/duo-$GPU.lock
flock -n 9
python -u engine.py "$1"
