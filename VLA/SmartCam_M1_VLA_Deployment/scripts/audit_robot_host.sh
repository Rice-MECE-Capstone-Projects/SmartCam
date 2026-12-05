#!/usr/bin/env bash
# Run through the already verified ControlMaster. This reads host and container state.
set -euo pipefail
date -Is
uname -srmo
ip -brief -4 addr
docker inspect --format 'container={{.Name}} state={{.State.Status}} network={{.HostConfig.NetworkMode}}' MentorPi
ls -l /dev/ldlidar /dev/rrc /dev/video* /dev/ttyACM* 2>/dev/null || true
docker exec -i MentorPi bash -s <<'CONTAINER'
set -euo pipefail
printf '\nInstalled ROS distributions\n'
ls /opt/ros
printf '\nPhysical sensor and controller processes\n'
ps -eo pid,stat,comm | awk '$3 ~ /^(ros_robot_contr|odom_publisher|ascamera_node|ldlidar_stl_ros|rf2o|robot_state_pub|joint_state_pub|ekf_node)/'
printf '\nLive chassis controller DDS settings\n'
mapfile -t controller < <(ps -eo pid=,stat=,args= | awk \
    -v entry='/home/ubuntu/ros2_ws/install/ros_robot_controller/lib/ros_robot_controller/ros_robot_controller' \
    '$2 !~ /^Z/ && ($3 == entry || (($3 == "/usr/bin/python3" || $3 == "/usr/bin/python3.10") && $4 == entry)) { print $1 }')
((${#controller[@]} == 1)) || { echo 'Expected one running original chassis controller' >&2; exit 1; }
tr '\0' '\n' < "/proc/${controller[0]}/environ" | awk -F= '
    BEGIN { domain="0"; localhost="0"; rmw="default"; dds="" }
    $1 == "ROS_DOMAIN_ID" { domain=$2 }
    $1 == "ROS_LOCALHOST_ONLY" { localhost=$2 }
    $1 == "RMW_IMPLEMENTATION" { rmw=$2 }
    $1 == "FASTRTPS_DEFAULT_PROFILES_FILE" { dds=$2 }
    END { printf "ROS_DOMAIN_ID=%s\nROS_LOCALHOST_ONLY=%s\nRMW_IMPLEMENTATION=%s\nFASTRTPS_DEFAULT_PROFILES_FILE=%s\n", domain, localhost, rmw, dds }
'
CONTAINER
