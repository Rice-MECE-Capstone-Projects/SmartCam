#!/usr/bin/env bash
set -euo pipefail
kit="$(cd "$(dirname "$0")/.." && pwd)"
tree="$(dirname "$kit")"
host_ipc="$(readlink /proc/self/ns/ipc)"
cd "$tree"
exec scripts/indoor-isolate scripts/ros-env /usr/bin/python3 -B -c '
import json, os, subprocess, sys
from pathlib import Path
cfg=json.loads(Path("configs/experiment.json").read_text())
links=json.loads(subprocess.check_output(["ip", "-j", "link", "show"]))
route=subprocess.run(["ip", "-4", "route", "get", "198.51.100.1"], capture_output=True)
assert [r["ifname"] for r in links] == ["lo"] and route.returncode != 0
assert os.environ["SMARTCAM_INDOOR_HOST_NETNS"] != os.environ["SMARTCAM_INDOOR_NETNS"]
assert os.readlink("/proc/self/ns/ipc") != sys.argv[1]
assert os.environ["ROS_LOCALHOST_ONLY"] == "1" and os.environ["GAZEBO_IP"] == "127.0.0.1"
assert cfg["domain"] != 121 and cfg["motion_topic"].startswith("/indoor_object_nav_sim/")
print(json.dumps(dict(status="PASS", private_network=True, private_ipc=True, loopback_only=True,
                      m1_route=False, gazebo_domain=cfg["domain"], physical_domain=121,
                      motion_topic=cfg["motion_topic"], mock_ros_endpoints=0), indent=2))' "$host_ipc"
