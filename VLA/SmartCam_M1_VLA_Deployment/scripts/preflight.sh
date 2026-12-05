#!/usr/bin/env bash
set -euo pipefail
kit="$(cd "$(dirname "$0")/.." && pwd)"
project="$(dirname "$kit")"
/usr/bin/python3 -B "$kit/scripts/verify_checkpoint.py" "$@"
env PYTHONPATH="$kit:$kit/deployment" /usr/bin/python3 -B -m unittest discover -s "$kit/tests" -v
"$project/scripts/model-env" -c 'import torch; torch.cuda.init(); print(torch.cuda.get_device_name(), torch.cuda.is_bf16_supported())'
/bin/bash "$kit/scripts/launch_simulation.sh" --inspect
