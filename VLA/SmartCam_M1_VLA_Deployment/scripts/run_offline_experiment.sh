#!/usr/bin/env bash
set -euo pipefail
kit="$(cd "$(dirname "$0")/.." && pwd)"
[[ $# -ge 2 ]] || { echo 'Usage: run_offline_experiment.sh {door|chair} NEW_OUTPUT [SECONDS]' >&2; exit 2; }
set +u
source /opt/ros/humble/setup.bash
set -u
/usr/bin/python3 -B "$kit/scripts/offline_continuous.py" --task "$1" --output "$2" --seconds "${3:-20}"
/usr/bin/python3 -B "$kit/scripts/export_offline_experiment.py" "$2"
