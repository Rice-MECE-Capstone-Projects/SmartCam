#!/usr/bin/env bash
set -eo pipefail
kit="$(cd "$(dirname "$0")/.." && pwd)"
project="$(dirname "$kit")"
command="${1:-}"
if [[ $# -gt 0 ]]; then shift; fi
case "$command" in
  --serve|--serve-replay)
    mode=physical_live
    if [[ $command == --serve-replay ]]; then mode=gazebo_replay; fi
    socket="${1:?Supply a Unix socket path in a private, operator-owned parent directory}"
    shift
    checkpoint="$(/usr/bin/python3 -B "$kit/scripts/verify_checkpoint.py" --path-only "$@")"
    exec "$project/scripts/model-env" "$kit/deployment/physical_shadow_model.py" \
      --socket "$socket" --checkpoint "$checkpoint" --input-scope "$mode"
    ;;
  --observe)
    source /opt/ros/humble/setup.bash
    export ROS_DOMAIN_ID="${SMARTCAM_M1_ROS_DOMAIN_ID:-121}" ROS_LOCALHOST_ONLY=0 RMW_IMPLEMENTATION=rmw_fastrtps_cpp
    export PYTHONPATH="$kit${PYTHONPATH:+:$PYTHONPATH}"
    exec /usr/bin/python3 -B "$kit/deployment/physical_shadow_ros.py" "$@"
    ;;
  *)
    printf 'Usage: %s --serve SOCKET [--manifest FILE] [--checkpoint DIR]\n' "$0" >&2
    printf '       %s --observe --output DIR --socket SOCKET --ssh-control CONTROL --forward-deg DEGREES\n' "$0" >&2
    exit 2
    ;;
esac
