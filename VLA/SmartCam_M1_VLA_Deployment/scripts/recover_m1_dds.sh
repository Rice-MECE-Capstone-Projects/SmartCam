#!/usr/bin/env bash
set -euo pipefail
umask 077
[[ "${1:-}" == --confirm-motors-inhibited ]] || { echo 'Requires explicit onsite independent motor inhibition.' >&2; exit 2; }
kit="$(cd "$(dirname "$0")/.." && pwd)"
"$kit/scripts/connect_m1.sh"
source "$kit/scripts/m1_transport.sh"
profile="${XDG_CONFIG_HOME:-$HOME/.config}/smartcam-m1/robot.json"
[[ -f "$profile" ]] || profile="$kit/configs/authorized_robot.json"
read_robot_profile "$profile"
control="$(readlink -f "${XDG_RUNTIME_DIR:?}/smartcam-m1/verified-control")"
verify_robot_route >/dev/null
verify_robot_master "$control"
output="$kit/../results/m1_operator_runs/dds-recovery-$(date -u +%Y%m%dT%H%M%SZ)-$$"
mkdir "$output"
remote=(ssh -F /dev/null -S "$control" -o BatchMode=yes -o ProxyCommand=false "pi@$robot")
timeout 12 "${remote[@]}" docker exec -i MentorPi python3 - \
    < "$kit/scripts/snapshot_factory_dds.py" > "$output/factory-dds.json"
payload="$(base64 -w0 "$output/factory-dds.json")"
timeout 25 "${remote[@]}" "docker exec -i MentorPi bash -lc 'source /opt/ros/humble/setup.bash; source /home/ubuntu/ros2_ws/install/setup.bash; exec python3 - --confirm-motors-inhibited $payload'" \
    < "$kit/scripts/recover_factory_dds.py" | tee "$output/recovery.json"
printf 'Remain DISARMED. Repeat the read-only ownership audit and sensor preparation. Evidence: %s\n' "$output"
