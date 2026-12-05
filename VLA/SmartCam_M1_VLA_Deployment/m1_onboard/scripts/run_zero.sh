#!/usr/bin/env bash
set -eo pipefail
root="${SMARTCAM_M1_ROOT:-/home/ubuntu/smartcam-m1}"
source /opt/ros/humble/setup.bash
source "$root/current/install/local_setup.bash"
export ROS_DOMAIN_ID="$(cat "$root/config/ros_domain")" ROS_LOCALHOST_ONLY=0 RMW_IMPLEMENTATION=rmw_fastrtps_cpp
export FASTRTPS_DEFAULT_PROFILES_FILE="$root/config/udp.xml"
exec ros2 run smartcam_m1 zero
