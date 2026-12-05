#!/usr/bin/env bash
set -euo pipefail
kit="$(cd "$(dirname "$0")/.." && pwd)"
worktree="$(dirname "$kit")"
cmp "$kit/src/policy.py" "$worktree/src/policy.py"
cd "$worktree"
case "${1:-}" in
  --inspect)
    exec scripts/indoor-isolate scripts/ros-env /usr/bin/python3 -B -c '
import json, os
print(json.dumps(dict(simulation_only=True, host_namespace=os.environ["SMARTCAM_INDOOR_HOST_NETNS"],
                      namespace=os.environ["SMARTCAM_INDOOR_NETNS"], ros_localhost=os.environ["ROS_LOCALHOST_ONLY"],
                      gazebo_ip=os.environ["GAZEBO_IP"])))'
    ;;
  --validation)
    shift
    group="${1:?Supply an independent validation group name}"
    shift
    [[ "$group" =~ ^[A-Za-z0-9][A-Za-z0-9_-]+$ ]]
    model="$(/usr/bin/python3 -B "$kit/scripts/verify_checkpoint.py" --path-only "$@")"
    study="$(realpath ../..)/sim_to_real_20261203"
    exec 9>"$study/workflow.lock"
    flock -n 9
    exec scripts/indoor-isolate scripts/ros-env xvfb-run -a -s '-screen 0 1440x900x24 -nolisten tcp' \
      /usr/bin/python3 -B src/indoor_transfer.py validate --film --group "$group" --checkpoint "$model"
    ;;
  *)
    printf 'Usage: %s --inspect | --validation NEW_GROUP [--manifest FILE] [--checkpoint DIR]\n' "$0" >&2
    exit 2
    ;;
esac
