#!/usr/bin/env bash
set -euo pipefail
umask 077
kit="$(cd "$(dirname "$0")/.." && pwd)"
output="${1:-$kit/../results/m1_operator_runs/deployment-ready-$(date -u +%Y%m%dT%H%M%SZ)-$$}"
mkdir -m 700 "$output"
output="$(realpath "$output")"
exec > >(tee "$output/verification.log") 2>&1
printf 'OFFLINE ONLY: no SSH, no physical controller connection. Evidence: %s\n' "$output"
set +u
source /opt/ros/humble/setup.bash
set -u
/usr/bin/python3 -B "$kit/scripts/readiness_inventory.py" "$output/inventory.json"
/usr/bin/python3 -B "$kit/m1_onboard/scripts/manage_install.py" dry-run --root "$output/staged-target"
"$kit/scripts/deploy_m1.sh" --dry-run > "$output/deploy-dryrun.json"
colcon --log-base "$output/colcon-log" build --base-paths "$kit/m1_onboard" --build-base "$output/build" --install-base "$output/install" --executor sequential
export SMARTCAM_TEST_INSTALL="$output/install"
"$kit/scripts/isolated_production.sh" "$kit/m1_onboard/tests/test_runtime.py" > "$output/runtime-unit.log" 2>&1
"$kit/scripts/isolated_production.sh" "$kit/m1_onboard/tests/run_integration.py" --case fresh20 --output "$output/production20" > "$output/production20.log" 2>&1
"$kit/scripts/export_experiment.sh" "$output/production20/experiment"
/usr/bin/python3 -B "$kit/scripts/desktop_acceptance.py" "$output/desktop" > "$output/desktop.log" 2>&1
if [[ "${2:-}" == --full-gpu ]]; then
    for task in door chair; do
        "$kit/scripts/isolated_production.sh" "$kit/m1_onboard/tests/run_integration.py" --case real_cuda --task "$task" --output "$output/cuda-$task" > "$output/cuda-$task.log" 2>&1
    done
fi
/usr/bin/python3 -B - "$output" <<'RESULT'
import json,sys
from pathlib import Path
root=Path(sys.argv[1]);case=json.loads((root/'production20/validation.json').read_text())
assert case['status']=='PASS'
report=dict(status='OFFLINE_VALIDATED',production_20s=case['status'],physical_status='PHYSICAL_VALIDATION_PENDING',
    checks=['Python/ROS environment','GPU device inventory','two frozen checkpoint SHA-256','configuration/imports','colcon ament build',
            'deployment dry-run','production ROS feedback/PID/stop','video/CSV/figures','desktop task/preparation'],
    pending=['M1 Docker/systemd installation and rollback','actual DDS/current gateway and RF2O startup',
             'clock/axes/TF/RGB-D/IMU calibration','independent E-stop and measured onboard stopping',
             'exclusive authority, clear workspace and authorized range','target localization'],
    hardware_messages=0)
(root/'DEPLOYMENT_READINESS.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
RESULT
