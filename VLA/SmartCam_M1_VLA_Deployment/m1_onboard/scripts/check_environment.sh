#!/usr/bin/env bash
set -eo pipefail
source /opt/ros/humble/setup.bash
[[ "${ROS_DISTRO:-}" == humble ]]
/usr/bin/python3 -c 'import sys,yaml,numpy,cv2,catkin_pkg,rclpy,geometry_msgs,sensor_msgs,nav_msgs,tf2_ros; print(sys.version)'
command -v colcon
[[ -x /home/ubuntu/ros2_ws/install/controller/lib/controller/odom_publisher ]] || {
    [[ "${1:-}" == --workstation ]] || { echo 'Original MentorPi controller missing'; exit 1; }
}
printf 'Dependencies checked. Nothing installed, started or armed.\n'
