#!/usr/bin/env bash
set -euo pipefail
kit="$(cd "$(dirname "$0")/.." && pwd)"
isolate="$kit/../scripts/indoor-isolate"
exec "$isolate" bash -c '
    set -eo pipefail
    source /opt/ros/humble/setup.bash
    source "${SMARTCAM_VENDOR_WS:?Set SMARTCAM_VENDOR_WS to the built MentorPi ROS workspace}/install/ros_robot_controller_msgs/share/ros_robot_controller_msgs/local_setup.bash"
    export ROS_DOMAIN_ID=89 ROS_LOCALHOST_ONLY=1 RMW_IMPLEMENTATION=rmw_fastrtps_cpp
    unset ROS_DISCOVERY_SERVER ROS_SUPER_CLIENT FASTDDS_DEFAULT_PROFILES_FILE CYCLONEDDS_URI
    export FASTRTPS_DEFAULT_PROFILES_FILE="$1"
    shift
    exec /usr/bin/python3 -B "$@"
' smartcam-isolated "$kit/configs/offline_udp.xml" "$@"
