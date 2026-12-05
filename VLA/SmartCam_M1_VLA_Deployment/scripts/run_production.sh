#!/usr/bin/env bash
set -euo pipefail
umask 077
kit="$(cd "$(dirname "$0")/.." && pwd)"
source "$kit/scripts/m1_transport.sh"
profile="${XDG_CONFIG_HOME:-$HOME/.config}/smartcam-m1/robot.json"
[[ -f "$profile" ]] || profile="$kit/configs/authorized_robot.json"
read_robot_profile "$profile"
route="$(verify_robot_route)"
control="$(readlink -f "${XDG_RUNTIME_DIR:?}/smartcam-m1/verified-control")"
verify_robot_master "$control"
host="$(timeout 15 ssh -F /dev/null -S "$control" -o BatchMode=yes -o ProxyCommand=false "pi@$robot" bash -s < "$kit/scripts/audit_robot_host.sh")"
domain="$(sed -n 's/^ROS_DOMAIN_ID=//p' <<< "$host")"
[[ "$domain" =~ ^[0-9]+$ && "$domain" -le 232 ]]
runtime="${XDG_RUNTIME_DIR:?}/smartcam-m1"
mkdir -p "$runtime"
exec 9>"$runtime/production.lock"
flock -n 9 || { echo 'A production workstation instance already owns the session'; exit 1; }
/usr/bin/python3 -B - "$kit/configs/physical_dds.xml.in" "$runtime/workstation-dds.xml" "$route" <<'PY'
import json,sys
from pathlib import Path
Path(sys.argv[2]).write_text(Path(sys.argv[1]).read_text().replace('@VERIFIED_LOCAL_IP@',json.loads(sys.argv[3])['prefsrc']))
PY
set +u
source /opt/ros/humble/setup.bash
set -u
export ROS_DOMAIN_ID="$domain" ROS_LOCALHOST_ONLY=0 RMW_IMPLEMENTATION=rmw_fastrtps_cpp
export FASTRTPS_DEFAULT_PROFILES_FILE="$runtime/workstation-dds.xml"
unset ROS_DISCOVERY_SERVER ROS_SUPER_CLIENT FASTDDS_DEFAULT_PROFILES_FILE CYCLONEDDS_URI
arguments=("$@")
output=
for ((index=0; index<${#arguments[@]}; index++)); do
    if [[ "${arguments[index]}" == --output ]]; then output="${arguments[index+1]}"; fi
done
child=
stop_child() { [[ -z "$child" ]] || kill -TERM "$child" 2>/dev/null || true; }
trap stop_child INT TERM HUP
/usr/bin/python3 -B "$kit/scripts/run_production.py" "$@" &
child=$!
status=0
wait "$child" || status=$?
if kill -0 "$child" 2>/dev/null; then wait "$child" || status=$?; fi
child=
if [[ -n "$output" && -s "$output/control.jsonl" && -s "$output/experiment_summary.json" ]]; then
    /usr/bin/python3 -B "$kit/scripts/export_production.py" "$output" || status=1
fi
exit "$status"
