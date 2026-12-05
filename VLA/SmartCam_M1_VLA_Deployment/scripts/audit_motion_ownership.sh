#!/usr/bin/env bash
set -euo pipefail
kit="$(cd "$(dirname "$0")/.." && pwd)"
source "$kit/scripts/m1_transport.sh"
socket="$(readlink -f "${XDG_RUNTIME_DIR:-/run/user/$(id -u)}/smartcam-m1/verified-control")"
profile="${XDG_CONFIG_HOME:-$HOME/.config}/smartcam-m1/robot.json"
if [[ -f "${socket%/*}/config/smartcam-m1/robot.json" ]]; then
    profile="${socket%/*}/config/smartcam-m1/robot.json"
fi
[[ -f "$profile" ]] || profile="$kit/configs/authorized_robot.json"
read_robot_profile "$profile"
verify_robot_route >&2
verify_robot_master "$socket" >&2
remote=(ssh -F /dev/null -S "$socket" -o ControlMaster=no -o BatchMode=yes -o ProxyCommand=false "pi@$robot")
host="$(timeout 12 "${remote[@]}" bash -s < "$kit/scripts/audit_robot_host.sh")"
domain="$(sed -n 's/^ROS_DOMAIN_ID=//p' <<< "$host")"
dds_profile="$(sed -n 's/^FASTRTPS_DEFAULT_PROFILES_FILE=//p' <<< "$host")"
[[ "$domain" =~ ^(0|[1-9][0-9]{0,2})$ && "$domain" -le 232 ]] || { echo 'Chassis ROS Domain unavailable.' >&2; exit 1; }
environment=
if [[ -n "$dds_profile" ]]; then
    printf -v environment ' %q' -e "FASTRTPS_DEFAULT_PROFILES_FILE=$dds_profile"
fi
# OpenSSH passes a single command string. Quote every argument for the remote shell.
printf -v arguments ' %q' "$@"
if (($# == 0)); then arguments=; fi
timeout 18 "${remote[@]}" "docker exec -i$environment MentorPi bash -lc 'source /opt/ros/humble/setup.bash; export ROS_DOMAIN_ID=$domain; exec /usr/bin/python3 -B - \"\$@\"' smartcam-audit$arguments" \
    < "$kit/deployment/motion_ownership_audit.py"
