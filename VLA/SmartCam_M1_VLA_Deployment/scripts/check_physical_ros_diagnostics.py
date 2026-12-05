"""Exercise ROS subscriptions with synthetic stationary fixtures in the isolated simulator network."""
import argparse
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

KIT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(KIT), str(KIT / "deployment")]

from geometry_msgs.msg import TransformStamped, Twist
from nav_msgs.msg import Odometry
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image, Imu, LaserScan
from tf2_ros import StaticTransformBroadcaster

from physical_shadow_ros import (ClockBound, IMU_TOPIC, ODOM_TOPIC, RGB_TOPIC, SensorFeeds,
                                 pair_rf2o, rclpy, record_pose)
from physical_diagnostics import pid_preview


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    netns = os.readlink("/proc/self/ns/net")
    if (netns != os.environ.get("SMARTCAM_INDOOR_NETNS") or netns == os.environ.get("SMARTCAM_INDOOR_HOST_NETNS")
            or os.environ.get("ROS_DOMAIN_ID") != "86" or os.environ.get("ROS_LOCALHOST_ONLY") != "1"):
        parser.error("the isolated Gazebo ROS environment is required")
    args.output.mkdir()
    options = SimpleNamespace(rgb_topic=RGB_TOPIC, rgb_frame="ascamera_color_0", odom_topic=ODOM_TOPIC,
                              scan_topic="/scan_raw", scan_frame="lidar_frame", forward_deg=0.)
    rclpy.init()
    node = SensorFeeds(options, shadow=True)
    camera = rclpy.create_node("synthetic_camera")
    lidar = rclpy.create_node("synthetic_scan")
    rf2o = rclpy.create_node("rf2o_laser_odometry")
    imu = rclpy.create_node("synthetic_raw_imu")
    try:
        video = camera.create_publisher(Image, RGB_TOPIC, qos_profile_sensor_data)
        scan = lidar.create_publisher(LaserScan, options.scan_topic, qos_profile_sensor_data)
        odom = rf2o.create_publisher(Odometry, ODOM_TOPIC, qos_profile_sensor_data)
        gyro = imu.create_publisher(Imu, IMU_TOPIC, qos_profile_sensor_data)
        rf2o.create_subscription(LaserScan, options.scan_topic, lambda message: None, qos_profile_sensor_data)
        tf = StaticTransformBroadcaster(lidar)
        mounts = []
        for frame in (options.rgb_frame, options.scan_frame, "imu_link"):
            mount = TransformStamped()
            mount.header.frame_id, mount.child_frame_id = "base_footprint", frame
            mount.transform.rotation.w = 1.
            mounts.append(mount)
        tf.sendTransform(mounts)
        image = Image(height=480, width=640, encoding="rgb8", step=1920, data=bytes(921600))
        laser = LaserScan(angle_min=-1.57, angle_increment=.01, range_min=.12, range_max=8., ranges=[1.] * 315)
        pose = Odometry(child_frame_id="base_footprint")
        pose.pose.pose.orientation.w = 1.
        raw_imu = Imu()
        bound = ClockBound(time.time_ns(), time.monotonic_ns() - 1_000_000, time.monotonic_ns())
        for _ in range(12):
            stamp = rf2o.get_clock().now().to_msg()
            for message, frame, publisher in ((image, options.rgb_frame, video), (laser, options.scan_frame, scan),
                                              (pose, "odom", odom), (raw_imu, "imu_link", gyro)):
                message.header.stamp, message.header.frame_id = stamp, frame
                publisher.publish(message)
            deadline = time.monotonic() + .08
            while time.monotonic() < deadline:
                rclpy.spin_once(node, timeout_sec=.01)
        odom_inputs = node.validate_state_and_geometry(node.publishers(), options)
        matched = pair_rf2o(node.buffers["rgb"][-1], node.buffers["odom"], node.buffers["scan"])
        now = time.monotonic_ns()
        capture = bound.lower_capture(matched[1], now)
        preview = pid_preview(dict(action=[.05, .1], seq=1, capture_ns=capture, expires_ns=capture + 500_000_000),
                              matched[1].planar_motion, capture, now)
        assert node.imu_status(bound, now).startswith("Fresh")
        assert matched[1].header_ns == matched[2].header_ns and preview["applied_velocity_si"] == (0., 0., 0.)
        assert record_pose(args.output, node, bound, 0) > 0
        assert node.unexpected_motion_publishers() == {}
        command_endpoint = lidar.create_publisher(Twist, "/cmd_vel", qos_profile_sensor_data)
        for _ in range(20):
            rclpy.spin_once(node, timeout_sec=.05)
            if node.unexpected_motion_publishers():
                break
        external = node.unexpected_motion_publishers()
        assert external == {"/cmd_vel": ["/synthetic_scan"]}
        lidar.destroy_publisher(command_endpoint)
        result = dict(status="PASS", scope="synthetic sensor messages; isolated ROS 2, Gazebo domain 86",
                      counts=dict(node.counts), odometry_inputs=odom_inputs, pid_preview=preview,
                      detected_external_motion_publishers=external,
                      imu_status=node.imu_status(bound, now), LIVE_PHYSICAL_SHADOW_READY=False)
        (args.output / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        print(json.dumps(result))
    finally:
        for n in (node, camera, lidar, rf2o, imu):
            n.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
