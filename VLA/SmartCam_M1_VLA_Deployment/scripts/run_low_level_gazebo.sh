#!/usr/bin/env bash
set -euo pipefail
kit="$(cd "$(dirname "$0")/.." && pwd)"
w="$(dirname "$kit")"
output="${1:?Supply a new results directory}"
shift
mkdir -p "$output/build"
output="$(realpath "$output")"
(
 set +u
 source /opt/ros/humble/setup.bash
 cmake -S "$kit/low_level/gazebo" -B "$output/build"
 cmake --build "$output/build" -j2
) >> "$output/build.log" 2>&1
export ROS_DOMAIN_ID=86
exec "$w/scripts/indoor-isolate" "$w/scripts/ros-env" xvfb-run -a -s '-screen 0 1280x720x24 -nolisten tcp' \
 /usr/bin/python3 -B "$kit/low_level/gazebo/run_suite.py" --plugin "$output/build/libsmartcam_low_level.so" --output "$output/trials" "$@"
