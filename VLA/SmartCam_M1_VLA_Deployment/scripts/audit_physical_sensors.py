"""Qualify live physical inputs before starting local diagnostic inference."""
import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace
import subprocess
import sys
import time

KIT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KIT / "deployment"))
from physical_shadow_ros import (RGB_TOPIC, ODOM_TOPIC, SensorFeeds, clock_probe,
                                 IMU_TOPIC, MOTION_TOPICS, header_ns, pair_rf2o, require, rclpy)
from physical_adapter import Sample
from gateway import TTL_NS
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image, JointState
from tf2_ros import TransformException

DEPTH_TOPIC = "/ascamera/camera_publisher/depth0/image_raw"
JOINT_TOPIC = "/joint_states"


def timing(samples):
    stamps = [sample.header_ns for sample in samples]
    return dict(samples=len(stamps), first_header_ns=stamps[0] if stamps else None,
                last_header_ns=stamps[-1] if stamps else None,
                header_hz=(len(stamps) - 1) * 1e9 / (stamps[-1] - stamps[0]) if len(stamps) > 1 else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ssh-control", type=Path, required=True)
    parser.add_argument("--robot", required=True)
    parser.add_argument("--forward-deg", type=float, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not math.isfinite(args.forward_deg):
        parser.error("A finite, verified LiDAR forward angle is required")
    options = SimpleNamespace(rgb_topic=RGB_TOPIC, rgb_frame="ascamera_color_0",
                              odom_topic=ODOM_TOPIC, scan_topic="/scan_raw",
                              scan_frame="lidar_frame", forward_deg=args.forward_deg)
    rclpy.init()
    node = SensorFeeds(options, True)
    depth = []
    joint = []
    faults = Counter()
    paired = []
    paired_rgb = set()
    publishers = {}
    inputs = []
    started = time.monotonic()

    def depth_callback(msg):
        try:
            stamp = header_ns(msg.header.stamp)
            require(msg.header.frame_id == "ascamera_color_0", "unexpected_depth_frame")
            require((msg.height, msg.width, msg.encoding) == (480, 640, "16UC1"),
                    "unexpected_depth_format")
            require(msg.step >= msg.width * 2 and len(msg.data) == msg.height * msg.step,
                    "invalid_depth_layout")
            signal = any(bytes(msg.data))
            require(signal, "empty_depth_frame")
            require(not depth or stamp > depth[-1].header_ns, "nonincreasing_depth_stamp")
            depth.append(Sample(stamp, time.monotonic_ns(), msg.header.frame_id, True))
        except ValueError as error:
            faults[str(error)] += 1

    depth_subscription = node.create_subscription(Image, DEPTH_TOPIC, depth_callback,
                                                  qos_profile_sensor_data)

    def joint_callback(msg):
        try:
            stamp = header_ns(msg.header.stamp)
            require(not joint or stamp > joint[-1].header_ns, "nonincreasing_joint_stamp")
            require(all(math.isfinite(value) for value in msg.velocity), "nonfinite_joint_velocity")
            joint.append(Sample(stamp, time.monotonic_ns(), msg.header.frame_id,
                                dict(names=list(msg.name), velocities_rad_s=list(msg.velocity))))
        except ValueError as error:
            faults[str(error)] += 1

    joint_subscription = node.create_subscription(JointState, JOINT_TOPIC, joint_callback,
                                                  qos_profile_sensor_data)

    def transform(child):
        try:
            tf = node.tf_buffer.lookup_transform("base_footprint", child, rclpy.time.Time()).transform
        except TransformException:
            return None
        return dict(translation_m=[getattr(tf.translation, a) for a in "xyz"],
                    quaternion_xyzw=[getattr(tf.rotation, a) for a in "xyzw"])

    bounds = None
    try:
        bounds = clock_probe(args.ssh_control, args.robot)
        while rclpy.ok() and time.monotonic() - started < 8:
            rclpy.spin_once(node, timeout_sec=.05)
            rgb_feed = node.buffers["rgb"]
            if not rgb_feed or rgb_feed[-1].header_ns in paired_rgb:
                continue
            try:
                publishers = node.publishers()
                inputs = node.validate_state_and_geometry(publishers, options)
                rgb = rgb_feed[-1]
                samples = pair_rf2o(rgb, node.buffers["odom"], node.buffers["scan"])
                now = time.monotonic_ns()
                ages = [(now - bounds.lower_capture(s, now)) / 1e6 for s in samples]
                require(all(0 <= age <= TTL_NS / 1e6 for age in ages), "sample_outside_watchdog")
                paired_rgb.add(rgb.header_ns)
                paired.append(dict(headers_ns=[sample.header_ns for sample in samples],
                                   conservative_ages_ms=ages, measured_state=samples[1].value,
                                   rf2o_motion=samples[1].planar_motion,
                                   front_clearance_m=samples[2].value, sampled_ns=now))
            except ValueError as error:
                faults[str(error)] += 1
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        faults[type(error).__name__] += 1
    finally:
        depth_publishers = node.publisher_names(DEPTH_TOPIC)
        publishers = node.publishers()
        now = time.monotonic_ns()
        fresh_depth = False
        if depth and bounds:
            try:
                fresh_depth = 0 <= now - bounds.lower_capture(depth[-1], now) <= TTL_NS
            except ValueError as error:
                faults[str(error)] += 1
        latest_pair_fresh = bool(paired) and max(paired[-1]["conservative_ages_ms"]) + (
            now - paired[-1]["sampled_ns"]) / 1e6 <= TTL_NS / 1e6
        imu_status = node.imu_status(bounds, now)
        transforms = {frame: transform(frame) for frame in ("lidar_frame", "ascamera_color_0", "imu_link")}
        motion_publishers = {topic: node.publisher_names(topic) for topic in MOTION_TOPICS}
        unexpected_motion_publishers = node.unexpected_motion_publishers()
        motion_graph_clear = not unexpected_motion_publishers
        passed = (len(paired) >= 3 and latest_pair_fresh and len(depth_publishers) == 1
                  and paired[-1]["rf2o_motion"] is not None and fresh_depth
                  and all(len(nodes) == 1 for nodes in publishers.values())
                  and imu_status.startswith("Fresh") and all(transforms.values())
                  and motion_graph_clear)
        report = dict(status="PASS" if passed else "BLOCKED", scope="live read-only physical ROS subscriptions",
                      ros_domain_id=int(os.environ.get("ROS_DOMAIN_ID", "0")),
                      latest_pair_fresh=latest_pair_fresh, sample_counts=dict(node.counts), depth_samples=len(depth), depth_fresh=fresh_depth,
                      publishers=dict(publishers, depth=depth_publishers, imu=node.publisher_names(IMU_TOPIC),
                                      joint_states=node.publisher_names(JOINT_TOPIC)), odometry_subscriptions=inputs,
                      motion_publishers=motion_publishers, motion_graph_clear=motion_graph_clear,
                      unexpected_motion_publishers=unexpected_motion_publishers,
                      imu_status=imu_status, transforms=transforms,
                      timing={key: timing(list(feed)) for key, feed in
                              dict(node.buffers, depth=depth, imu=node.imu, joint_states=joint).items()},
                      last_imu_sample=node.imu[-1].value if node.imu else None,
                      joint_state_example=joint[-1].value if joint else None,
                      four_independent_encoders="UNVERIFIED",
                      topics=node.get_topic_names_and_types(), services=node.get_service_names_and_types(),
                      exact_scan_odom_pairs=paired, sensor_errors=dict(node.problems), rejects=dict(faults),
                      clock_bound=dict(vars(bounds)) if bounds else None)
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        node.destroy_subscription(depth_subscription)
        node.destroy_subscription(joint_subscription)
        node.destroy_node()
        rclpy.try_shutdown()
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
