#!/usr/bin/env bash
set -euo pipefail
kit="$(cd "$(dirname "$0")/.." && pwd)"
exec /usr/bin/python3 -B "$kit/scripts/deployment_cli.py" diagnose "$@"
