#!/usr/bin/env bash
set -euo pipefail
umask 077
kit="$(cd "$(dirname "$0")/.." && pwd)"
if [[ "${1:-}" == --offline-preflight ]]; then
    shift
    if (($# == 0)); then set -- --manifest "$kit/CHECKPOINT_MANIFEST_FORMAL_3000.json"; fi
    exec "$kit/scripts/preflight.sh" "$@"
fi
manifest="$kit/CHECKPOINT_MANIFEST_FORMAL_3000.json"
profile="${XDG_CONFIG_HOME:-$HOME/.config}/smartcam-m1/robot.json"
control= output= forward= seconds=75 target=chair
inhibited=false
display_args=()
while (($#)); do
    case "$1" in
        --ssh-control) control="${2:?}"; shift 2 ;;
        --output) output="${2:?}"; shift 2 ;;
        --forward-deg) forward="${2:?}"; shift 2 ;;
        --manifest) manifest="${2:?}"; shift 2 ;;
        --profile) profile="${2:?}"; shift 2 ;;
        --seconds) seconds="${2:?}"; shift 2 ;;
        --target) target="${2:?}"; shift 2 ;;
        --confirm-inhibited) inhibited=true; shift ;;
        --headless) display_args=(--headless); shift ;;
        *) printf 'Usage: %s --confirm-inhibited --ssh-control SOCKET --output NEW_DIR [--forward-deg DEGREES] [--profile FILE] [--seconds 75] [--headless] [--manifest FILE] [--target OBJECT]\n' "$0" >&2; exit 2 ;;
    esac
done
: "${control:?Supply the verified SSH ControlMaster socket}"
: "${output:?Supply a new evidence directory}"
[[ "$inhibited" == true ]] || { echo 'Stationary Shadow requires onsite confirmation of hardware motor inhibition.' >&2; exit 1; }
for dependency in ip nmcli ssh ssh-keygen timeout flock; do
    command -v "$dependency" >/dev/null || { echo "Missing dependency: $dependency"; exit 1; }
done
[[ -r /opt/ros/humble/setup.bash && -x /usr/bin/python3 ]] || { echo 'ROS Humble or system Python unavailable'; exit 1; }
mkdir -m 700 "$output"
output="$(realpath "$output")"
exec > >(tee -a "$output/launcher.log") 2>&1
stage=identity
session= server=
cleanup() {
    local status=$?
    if [[ -n "$server" ]]; then
        kill "$server" 2>/dev/null || true
        wait "$server" 2>/dev/null || true
    fi
    if [[ -n "$session" ]]; then
        rm -f -- "$session/shadow.sock"
        rmdir -- "$session" || true
    fi
    if [[ ! -e "$output/PHYSICAL_SHADOW_RESULTS.json" ]]; then
        /usr/bin/python3 -B - "$output/PHYSICAL_SHADOW_RESULTS.json" "$stage" "$status" <<'PY'
import json, sys
from pathlib import Path
result, stage, status = sys.argv[1:]
record = dict(status="INCOMPLETE", stage=stage, exit_status=int(status), LIVE_PHYSICAL_SHADOW_READY=False,
              PHYSICAL_MOTION_READY=False, allow_closed_loop=False, watchdog_ms=500, applied_action=[0., 0.])
Path(result).write_text(json.dumps(record, indent=2) + "\n")
PY
    fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
source "$kit/scripts/m1_transport.sh"
read_robot_profile "$profile"
forward="${forward:-$forward_default}"
verify_robot_route > "$output/route.json"
verify_robot_master "$control" > "$output/robot_identity.txt"
timeout 12 ssh -F /dev/null -S "$control" -o ControlMaster=no -o BatchMode=yes \
    -o ProxyCommand=false "pi@$robot" bash -s < "$kit/scripts/audit_robot_host.sh" > "$output/robot_host.txt"
stage=ros_transport
domain="$(sed -n 's/^ROS_DOMAIN_ID=//p' "$output/robot_host.txt")"
localhost="$(sed -n 's/^ROS_LOCALHOST_ONLY=//p' "$output/robot_host.txt")"
[[ "$domain" =~ ^(0|[1-9][0-9]{0,2})$ && "$domain" -le 232 && "$localhost" == 0 ]] || {
    echo 'The verified controller must advertise a valid, remotely discoverable ROS domain.' >&2; exit 1;
}
export SMARTCAM_M1_ROS_DOMAIN_ID="$domain"
/usr/bin/python3 -B - "$kit/configs/physical_dds.xml.in" "$output" <<'PY'
from ipaddress import IPv4Address
import json, sys
from pathlib import Path
template, output = map(Path, sys.argv[1:])
address = IPv4Address(json.loads((output / "route.json").read_text())["prefsrc"])
(output / "dds_transport.xml").write_text(template.read_text().replace("@VERIFIED_LOCAL_IP@", str(address)))
PY
unset ROS_DISCOVERY_SERVER ROS_SUPER_CLIENT FASTDDS_DEFAULT_PROFILES_FILE
export FASTRTPS_DEFAULT_PROFILES_FILE="$output/dds_transport.xml" SKIP_DEFAULT_XML=1
exec 9>"${XDG_RUNTIME_DIR:-/tmp}/smartcam-indoor-physical-live.$UID.lock"
flock -n 9 || { echo 'A managed IndoorObjectNav physical observer is already running'; exit 1; }
stage=sensor_qualification
# Qualify the real inputs before allocating a second model on the workstation.
(
    set +u
    source /opt/ros/humble/setup.bash
    export ROS_DOMAIN_ID="$SMARTCAM_M1_ROS_DOMAIN_ID" ROS_LOCALHOST_ONLY=0 RMW_IMPLEMENTATION=rmw_fastrtps_cpp
    export ROS_LOG_DIR="$output/ros_logs"
    PYTHONPATH="$kit${PYTHONPATH:+:$PYTHONPATH}" /usr/bin/python3 -B "$kit/scripts/audit_physical_sensors.py" --ssh-control "$control" \
        --forward-deg "$forward" --robot "$robot" --output "$output/sensor_audit.json"
)
stage=model_warmup
session="$(mktemp -d "${XDG_RUNTIME_DIR:-/tmp}/m1-indoor-live.XXXXXX")"
"$kit/scripts/launch_physical_shadow.sh" --serve "$session/shadow.sock" --manifest "$manifest" > "$output/model.log" 2>&1 &
server=$!
for _ in $(seq 1 600); do
    [[ ! -S "$session/shadow.sock" ]] || break
    kill -0 "$server"
    sleep .1
done
[[ -S "$session/shadow.sock" ]] || { echo 'Frozen model server did not become ready'; exit 1; }
stage=stationary_capture
"$kit/scripts/launch_physical_shadow.sh" --observe --output "$output/observer" \
    --socket "$session/shadow.sock" --ssh-control "$control" --forward-deg "$forward" \
    --robot "$robot" --seconds "$seconds" --target "$target" "${display_args[@]}"

stage=acceptance
/usr/bin/python3 -B "$kit/scripts/analyze_experiment.py" shadow --run "$output" \
    --output "$output/PHYSICAL_SHADOW_RESULTS.json"
