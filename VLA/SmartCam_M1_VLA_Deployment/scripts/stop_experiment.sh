#!/usr/bin/env bash
set -euo pipefail
kit="$(cd "$(dirname "$0")/.." && pwd)"
for unit in production record shadow replay gazebo; do
    if systemctl --user is-active --quiet "smartcam-m1-operator-$unit.service"; then
        systemctl --user stop "smartcam-m1-operator-$unit.service"
    fi
done
if [[ "${1:-}" == --onboard ]]; then
    /usr/bin/python3 -B "$kit/scripts/deployment_cli.py" stop --apply
fi
printf 'Launcher-owned local experiments stopped. Independent onboard lease expiry remains active.\n'
