# Dependencies and environment inventory

No installation/upgrade is performed automatically.

Onboard: existing Ubuntu 22.04/Python 3.10, ROS2 Humble rclpy/geometry_msgs/sensor_msgs/nav_msgs/std_msgs/tf2_ros/launch_ros, colcon/ament_python/catkin_pkg, Python numpy/yaml/OpenCV, original MentorPi controller and serial SDK, installed RF2O third-party workspace. Actual saved vehicle DDS libraries were 2.6.7; profiles use the supported 2.6 UDPv4 XML schema. The optional Chair helper uses only the already installed vehicle yolov5 package and `/home/ubuntu/ros2_ws/src/yolov5_ros2/config/yolov5s.pt`; absence is BLOCKED, never a reason to download a new detector automatically.

Workstation: existing system ROS Python 3.10; CUDA worker is exec-spawned via scripts/model-env in the existing smartcam_smolvla Python 3.12 environment (LeRobot 0.6.1, torch 2.11.0+cu128, transformers 5.5.4, safetensors 0.8.0). Workstation Fast DDS is 2.6.12 and systemd is 249. Existing checkpoint/processors are pinned and remain outside the onboard archive. The original project installation and original robot SDK are retained.

The workstation has no Docker binary/service. ROS build, local source installation/rollback, actual ros2 launch and isolated production control are validated directly under Humble; Docker/systemd execution must be checked on the existing M1 host. Do not install a second Docker/network stack on the workstation to disguise that pending vehicle check.
