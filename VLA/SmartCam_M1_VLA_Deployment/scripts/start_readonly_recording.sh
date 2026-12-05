#!/usr/bin/env bash
set -euo pipefail
umask 077
kit="$(cd "$(dirname "$0")/.." && pwd)"
control= output= target=chair seconds=75 capture=
record_options=(--udp-only)
while (($#)); do
    case "$1" in
        --ssh-control) control="${2:?}"; shift 2 ;;
        --output) output="${2:?}"; shift 2 ;;
        --seconds) seconds="${2:?}"; shift 2 ;;
        --target) target="${2:?}"; shift 2 ;;
        --headless|--udp-only|--chair-grounding|--supervised) record_options+=("$1"); shift ;;
        *) echo 'Usage: start_readonly_recording.sh --ssh-control SOCKET --output DIRECTORY [--target chair] [--seconds 75] [--headless] [--udp-only]' >&2; exit 2 ;;
    esac
done
: "${control:?Supply a verified ControlMaster}"
: "${output:?Supply a new output directory}"
source "$kit/scripts/m1_transport.sh"
profile="${XDG_CONFIG_HOME:-$HOME/.config}/smartcam-m1/robot.json"
[[ -f "$profile" ]] || profile="$kit/configs/authorized_robot.json"
read_robot_profile "$profile"
verify_robot_route >/dev/null
identity="$(verify_robot_master "$control")"
host="$(timeout 12 ssh -F /dev/null -S "$control" -o ControlMaster=no -o BatchMode=yes \
    -o ProxyCommand=false "pi@$robot" bash -s < "$kit/scripts/audit_robot_host.sh")"
domain="$(sed -n 's/^ROS_DOMAIN_ID=//p' <<< "$host")"
[[ "$domain" =~ ^(0|[1-9][0-9]{0,2})$ && "$domain" -le 232 ]] || { echo 'Could not verify the chassis ROS Domain.' >&2; exit 1; }
if [[ "$target" == door || "$target" == chair ]]; then
    checkpoint="$(/usr/bin/python3 -B "$kit/deployment/task_registry.py" "$target")"
else
    checkpoint="$("$kit/scripts/verify_checkpoint.sh" --manifest "$kit/CHECKPOINT_MANIFEST_FORMAL_3000.json" --path-only)"
fi
set +u
source /opt/ros/humble/setup.bash
set -u
sync="$(date -u +%Y%m%dT%H%M%SZ)"
experiment_id="M1-$sync-$$"
stop_requested() {
    if [[ -n "$capture" ]]; then
        kill -TERM "$capture" 2>/dev/null || true
    fi
}
trap stop_requested INT TERM HUP
/usr/bin/python3 -B "$kit/scripts/record_readonly_m1.py" --ssh-control "$control" --robot "$robot" \
    --forward-deg "$forward_default" --domain "$domain" --checkpoint "$checkpoint" --output "$output" \
    --experiment-id "$experiment_id" --seconds "$seconds" --target "$target" "${record_options[@]}" &
capture=$!
status=0
wait "$capture" || status=$?
if kill -0 "$capture" 2>/dev/null; then
    status=0
    wait "$capture" || status=$?
fi
capture=
if [[ -d "$output" ]]; then
    printf '%s\n' "$identity" > "$output/verified_identity.txt"
    printf '%s\n' "$host" > "$output/verified_robot_host.txt"
fi
if [[ -s "$output/predictions.jsonl" && -s "$output/monitor_source.mp4" && -s "$output/summary.json" ]]; then
    /usr/bin/python3 -B "$kit/scripts/export_readonly_recording.py" "$output"
    printf 'Results: %s\n' "$output"
fi
exit "$status"
