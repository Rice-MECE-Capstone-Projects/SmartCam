#!/usr/bin/env bash
set -eo pipefail
root="${SMARTCAM_M1_ROOT:-/home/ubuntu/smartcam-m1}"
source /opt/ros/humble/setup.bash
[[ ! -f /home/ubuntu/ros2_ws/install/setup.bash ]] || source /home/ubuntu/ros2_ws/install/setup.bash
[[ ! -f /home/ubuntu/third_party_ros2/third_party_ws/install/setup.bash ]] || source /home/ubuntu/third_party_ros2/third_party_ws/install/setup.bash
source "$root/current/install/local_setup.bash"
[[ -z "${1:-}" || "$1" == --authorization ]]
authorization="${2:-}"
/usr/bin/python3 "$root/current/source/m1_onboard/scripts/render_environment.py" "$root"
if [[ -z "$authorization" && -f "$root/runtime/authorization.json" ]]; then authorization="$root/runtime/authorization.json"; fi
# The caller supplies the verified domain; the stock controller normally uses 0.
export ROS_DOMAIN_ID="$(cat "$root/config/ros_domain")" ROS_LOCALHOST_ONLY=0 RMW_IMPLEMENTATION=rmw_fastrtps_cpp
export FASTRTPS_DEFAULT_PROFILES_FILE="$root/config/udp.xml"
[[ -r "$FASTRTPS_DEFAULT_PROFILES_FILE" ]]
exec ros2 launch smartcam_m1 runtime.launch.py "config_path:=$root/config/runtime.yaml" "authorization:=$authorization"
