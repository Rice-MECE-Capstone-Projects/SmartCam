#!/usr/bin/env python3
"""Read M1 sensors and show a local-only Shadow dashboard."""
import argparse
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import socket
import subprocess
import time

import cv2
import numpy as np
import rclpy
from nav_msgs.msg import Odometry
from rclpy._rclpy_pybind11 import NodeNameNonExistentError
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image, Imu, LaserScan
from tf2_ros import Buffer, TransformException, TransformListener

from gateway import FRAME, TTL_NS, require
from monitor import monitor
from indoor_contract import COMMAND_INPUTS, LIVE, ODOM_TOPIC, RF2O_NODES, STATE_SOURCE, TASKS
from physical_adapter import (ClockBound, Sample, front_clearance, header_ns,
                              measured_state, observation, pair_rf2o, rgb_image)
from physical_diagnostics import pid_preview, planar_odometry


RGB_TOPIC = "/ascamera/camera_publisher/rgb0/image"
IMU_TOPIC = "/ros_robot_controller/imu_raw"
MOTION_TOPICS = ("/cmd_vel", "/controller/cmd_vel", "/ros_robot_controller/set_motor")
KEY_TASKS = {ord(str(index)): name for index, name in enumerate(TASKS, 1)}
PERIOD_NS = 250_000_000


def append(path, value):
    with path.open("a", encoding="utf-8") as log:
        log.write(json.dumps(value, allow_nan=False) + "\n")


def record_pose(run, node, bound, last_header):
    if not bound or not node.buffers["odom"] or not node.buffers["scan"]:
        return last_header
    odom = node.buffers["odom"][-1]
    scan = next((sample for sample in reversed(node.buffers["scan"]) if sample.header_ns == odom.header_ns), None)
    if odom.header_ns <= last_header or odom.planar_motion is None or scan is None:
        return last_header
    now = time.monotonic_ns()
    try:
        ages = [now - bound.lower_capture(sample, now) for sample in (odom, scan)]
        require(all(0 <= age <= TTL_NS for age in ages), "stale_rf2o_recording")
    except ValueError:
        return last_header
    append(run / "measured_pose.jsonl", dict(odom_stamp_ns=odom.header_ns, scan_stamp_ns=scan.header_ns,
                                             age_ms=max(ages) / 1e6, front_clearance_m=scan.value,
                                             state_source=STATE_SOURCE, **odom.planar_motion))
    return odom.header_ns


def request(path, message):
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
        client.settimeout(15)
        client.connect(str(path))
        client.sendall(json.dumps(message, allow_nan=False, separators=(",", ":")).encode() + b"\n")
        with client.makefile("rb") as reply:
            data = reply.readline(32_768)
    require(data.endswith(b"\n"), "incomplete_shadow_response")
    return json.loads(data)


def clock_probe(control, robot):
    # The verified master carries a single read-only clock query. ProxyCommand=false
    # prevents a second SSH connection if the master disappeared.
    before = time.monotonic_ns()
    result = subprocess.run(["ssh", "-F", "/dev/null", "-S", str(control), "-o", "ControlMaster=no", "-o", "BatchMode=yes",
                             "-o", "StrictHostKeyChecking=yes", "-o", "HostKeyAlgorithms=ssh-ed25519",
                             "-o", "UpdateHostKeys=no",
                             "-o", "ProxyCommand=false", f"pi@{robot}", "date +%s%N"],
                            capture_output=True, text=True, timeout=2, check=True)
    after = time.monotonic_ns()
    return ClockBound(int(result.stdout.strip()), before, after)


class SensorFeeds(Node):
    def __init__(self, args, shadow):
        super().__init__("smartcam_m1_physical_shadow", enable_rosout=False,
                         start_parameter_services=False, use_global_arguments=False)
        self.buffers = {key: deque(maxlen=size) for key, size in (("rgb", 2), ("odom", 25), ("scan", 25))}
        self.problems, self.counts = Counter(), Counter()
        self.imu = deque(maxlen=250)
        self.sources = {"rgb": (args.rgb_topic, Image, args.rgb_frame, rgb_image)}
        if shadow:
            self.tf_buffer = Buffer(node=self)
            self.tf = TransformListener(self.tf_buffer, self)
            self.sources.update(
                odom=(args.odom_topic, Odometry, "odom", measured_state),
                scan=(args.scan_topic, LaserScan, args.scan_frame, lambda msg: front_clearance(msg, args.forward_deg)))
            self.create_subscription(Imu, IMU_TOPIC, self.receive_imu, qos_profile_sensor_data)
        # These are the only ROS application endpoints. There are no publishers or actuation clients.
        for name, (topic, kind, frame, convert) in self.sources.items():
            self.create_subscription(kind, topic, lambda msg, n=name: self.receive(n, msg), qos_profile_sensor_data)

    def receive(self, name, msg):
        received = time.monotonic_ns()
        self.counts[name] += 1
        _, _, frame, convert = self.sources[name]
        try:
            stamp = header_ns(msg.header.stamp)
            require(frame is None or msg.header.frame_id == frame, "unexpected_sensor_frame")
            latest = self.buffers[name]
            require(not latest or stamp > latest[-1].header_ns, "nonincreasing_sensor_header")
            value = convert(msg)
            motion = None
            if name == "odom":
                try:
                    motion = planar_odometry(msg)
                except ValueError as error:
                    self.problems[f"odom_pose:{error}"] += 1
            latest.append(Sample(stamp, received, msg.header.frame_id, value, motion))
        except ValueError as error:
            self.problems[f"{name}:{error}"] += 1

    def receive_imu(self, msg):
        self.counts["imu_raw"] += 1
        try:
            stamp = header_ns(msg.header.stamp)
            gyro = tuple(getattr(msg.angular_velocity, axis) for axis in "xyz")
            accel = tuple(getattr(msg.linear_acceleration, axis) for axis in "xyz")
            require(msg.header.frame_id == "imu_link", "unexpected_imu_frame")
            require(all(math.isfinite(value) for value in (*gyro, *accel)), "nonfinite_imu_sample")
            require(not self.imu or stamp > self.imu[-1].header_ns, "nonincreasing_imu_header")
            self.imu.append(Sample(stamp, time.monotonic_ns(), msg.header.frame_id,
                                   dict(gyro_rad_s=gyro, acceleration_m_s2=accel)))
        except ValueError as error:
            self.problems[f"imu:{error}"] += 1

    def imu_status(self, bound, now):
        sources = self.get_publishers_info_by_topic(IMU_TOPIC)
        try:
            return ("Fresh raw IMU (fusion unverified)"
                    if len(sources) == 1 and self.imu and bound
                    and 0 <= now - bound.lower_capture(self.imu[-1], now) <= TTL_NS
                    else "Unverified or unavailable")
        except ValueError:
            return "Unverified or unavailable"

    def publishers(self):
        return {key: self.publisher_names(topic) for key, (topic, _, _, _) in self.sources.items()}

    def publisher_names(self, topic):
        return [p.node_namespace.rstrip("/") + "/" + p.node_name
                for p in self.get_publishers_info_by_topic(topic)]

    def unexpected_motion_publishers(self):
        allowed = {"/ros_robot_controller/set_motor": {"/odom_publisher"}}
        unexpected = {topic: sorted(set(self.publisher_names(topic)) - allowed.get(topic, set()))
                      for topic in MOTION_TOPICS}
        return {topic: publishers for topic, publishers in unexpected.items() if publishers}

    def validate_state_and_geometry(self, sources, args):
        require(len(sources) == 3 and all(len(feed) == 1 for feed in sources.values()),
                "expected_unique_sensor_publishers")
        odom_node = sources["odom"][0]
        require(odom_node in RF2O_NODES, "unverified_rf2o_publisher")
        namespace, name = odom_node.rsplit("/", 1)
        try:
            subscriptions = {topic for topic, _ in self.get_subscriber_names_and_types_by_node(name, namespace or "/")}
        except NodeNameNonExistentError as error:
            raise ValueError("rf2o_publisher_disappeared") from error
        require(args.scan_topic in subscriptions and not COMMAND_INPUTS & subscriptions,
                "rf2o_input_provenance")
        try:
            rotation = self.tf_buffer.lookup_transform(FRAME, args.scan_frame,
                                                       rclpy.time.Time()).transform.rotation
        except TransformException as error:
            raise ValueError("lidar_mount_tf_unavailable") from error
        values = [rotation.x, rotation.y, rotation.z, rotation.w]
        require(all(math.isfinite(value) for value in values)
                and abs(sum(value * value for value in values) - 1.) < .01
                and math.hypot(rotation.x, rotation.y) < .03, "lidar_mount_tf_unverified")
        yaw = math.degrees(math.atan2(2 * rotation.w * rotation.z, 1 - 2 * rotation.z ** 2))
        require(abs(math.remainder(args.forward_deg + yaw, 360.)) <= 1., "lidar_forward_tf_mismatch")
        return sorted(subscriptions)


def dashboard(rgb, label, result, reason, imu, elapsed, recording, connection, scan=None):
    prediction = result.get("diagnostic_prediction") or {}
    pid = result.get("pid_preview") or {}
    if pid and time.monotonic_ns() >= pid["expires_ns"]:
        pid = {}
    measured = result.get("rf2o_motion") or {}
    return monitor(rgb.value if rgb is not None else None, dict(
        mode="Physical Shadow", instruction=TASKS[label], predicted=prediction.get("model_action"),
        latency_ms=prediction["inference_ns"]/1e6 if prediction else None,
        age_ms=result.get("oldest_bound_age_ms"),
        clearance_m=result.get("front_clearance_m", scan),
        rf2o="Verified paired /odom_rf2o" if result.get("clock_source") == "ssh_bracket" else "Unverified or unavailable",
        safety=result.get("reason", reason),
        pid_reference=pid.get("reference_pose_m_rad"), measured_pose=measured.get("pose_m_rad"),
        imu=imu, elapsed=elapsed, recording=recording, connection=connection))

def png(path, frame):
    if not cv2.imwrite(str(path), frame):
        raise OSError(f"Could not write {path}")


def start_video(run, canvas):
    stream = cv2.VideoWriter(str(run / "live_shadow.avi"), cv2.VideoWriter_fourcc(*"MJPG"),
                             8., (canvas.shape[1], canvas.shape[0]))
    if not stream.isOpened():
        stream.release()
        return None
    return stream


def complete_request(run, pending):
    future, detail = pending
    try:
        report = future.result()
    except (OSError, ValueError) as error:
        report = dict(status="REJECTED", reason=str(error), allow_closed_loop=False,
                      executed=False, applied_action=[0., 0.])
    received = time.monotonic_ns()
    report.update(seq=detail["seq"], clock_source=detail["clock_source"],
                  front_clearance_m=detail["front_obstacle_m"],
                  oldest_bound_age_ms=(received - min(detail["capture_lower_bounds_ns"])) / 1e6)
    require(report.get("allow_closed_loop") is False and report.get("executed") is False
            and report.get("applied_action") == [0., 0.], "unexpected_shadow_verdict")
    report["rf2o_motion"] = detail["rf2o_motion"]
    try:
        report["pid_preview"] = pid_preview(report.get("candidate"), detail["rf2o_motion"],
                                            detail["capture_lower_bounds_ns"][1], received)
    except ValueError as error:
        report["pid_preview_rejection"] = str(error)
    append(run / "inferences.jsonl", dict(detail, result=report, response_ns=received))
    return report


def save_inference_stats(run):
    path = run / "inferences.jsonl"
    if not path.is_file():
        return
    by_scene = {}
    timely_responses = []
    for line in path.read_text().splitlines():
        event = json.loads(line)
        by_scene.setdefault(event["scene"], []).append(event)
    summary = {}

    def quantiles(values):
        return {name: float(np.percentile(values, point)) for name, point in
                (("median", 50), ("p95", 95), ("p99", 99), ("max", 100))} if values else None

    for scene, events in by_scene.items():
        results = [event["result"] for event in events]
        predictions = [r["diagnostic_prediction"] for r in results if r.get("diagnostic_prediction")]
        timely = [event for event in events if event["result"].get("candidate")
                  and event["response_ns"] <= event["result"]["candidate"]["expires_ns"]]
        timely_responses.extend(event["response_ns"] for event in timely)
        values = [p["model_action"] for p in predictions]
        summary[scene] = dict(
            requests=len(results), predictions=len(predictions), timely_predictions=len(timely),
            timely_fraction=len(timely) / len(results),
            pid_previews=sum(bool(r.get("pid_preview")) for r in results),
            safety=dict(Counter(r.get("reason", r["status"]) for r in results)),
            latency_ms=quantiles([p["inference_ns"] / 1e6 for p in predictions]),
            round_trip_ms=quantiles([(event["response_ns"] - event["requested_ns"]) / 1e6 for event in events]),
            age_bound_ms=quantiles([r["oldest_bound_age_ms"] for r in results]),
            native_pair_skew_ms=quantiles([(max(e["native_headers_ns"]) - min(e["native_headers_ns"])) / 1e6
                                           for e in timely]),
            mean_vx_wz=np.mean(values, axis=0).tolist() if values else None)
    (run / "inference_statistics.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    times = sorted(timely_responses)
    gap = max(((b-a) / 1e9 for a, b in zip(times, times[1:])), default=None)
    span = (times[-1] - times[0]) / 1e9 if times else 0.
    return dict(timely_predictions=len(times), timely_span_s=span, maximum_response_gap_s=gap,
                pid_previews=sum(s["pid_previews"] for s in summary.values()),
                nonzero_applied_actions=sum(any(e["result"]["applied_action"])
                                            for events in by_scene.values() for e in events))


def run_capture(args):
    shadow = args.socket is not None
    run = args.output.resolve()
    run.mkdir(parents=True, exist_ok=False)
    frames = run / "rgb"
    frames.mkdir()
    health = request(args.socket, {"operation": "health"}) if shadow else None
    if shadow:
        require(health.get("allow_closed_loop") is False and health.get("freshness_ns") == TTL_NS
                and health.get("input_scope") == LIVE and health.get("approved_tasks") == list(TASKS.values()),
                "unexpected_shadow_controls")
    rclpy.init()
    node = SensorFeeds(args, shadow)
    pending = calibration = bound = video = canvas = None
    last_seq = last_header = last_recorded = last_pose_header = 0
    last_event = last_probe = last_video = last_publisher_check = 0.
    last_feed_warning = 0.
    label, reason = args.target, "waiting_for_live_sensors"
    report, sources = {}, {}
    abort_reason = None
    start = time.monotonic()
    last_request_ns = 0
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            while rclpy.ok() and (not args.seconds or time.monotonic() - start < args.seconds):
                rclpy.spin_once(node, timeout_sec=.03)
                now = time.monotonic()
                rgb = node.buffers["rgb"][-1] if node.buffers["rgb"] else None
                if now - last_publisher_check >= 1:
                    sources = node.publishers()
                    last_publisher_check = now
                    if shadow and (external := node.unexpected_motion_publishers()):
                        abort_reason = "unexpected_motion_publishers"
                        append(run / "input_rejections.jsonl", dict(reason=abort_reason, publishers=external,
                                                                   monotonic_ns=time.monotonic_ns()))
                        raise RuntimeError(abort_reason)
                if args.ssh_control and calibration is None and now - last_probe >= 8:
                    calibration = pool.submit(clock_probe, args.ssh_control, args.robot)
                    last_probe = now
                if calibration is not None and calibration.done():
                    try:
                        found = calibration.result()
                        bound = found if found.after_ns - found.before_ns <= 100_000_000 else None
                        append(run / "clock_probes.jsonl", dict(vars(found), accepted=bound is found))
                    except (ValueError, OSError, subprocess.SubprocessError) as error:
                        bound = None
                        append(run / "clock_probes.jsonl", {"probe_failed": type(error).__name__})
                    calibration = None
                if bound and time.monotonic_ns() - bound.after_ns > 20_000_000_000:
                    bound = None
                if (bound and node.buffers["odom"] and node.buffers["odom"][-1].header_ns > last_pose_header
                        and len(sources.get("odom", ())) == 1 and len(sources.get("scan", ())) == 1):
                    try:
                        node.validate_state_and_geometry(sources, args)
                    except ValueError:
                        pass
                    else:
                        last_pose_header = record_pose(run, node, bound, last_pose_header)
                if pending is not None and pending[0].done():
                    ready, pending = pending, None
                    report = complete_request(run, ready)
                if (shadow and pending is None and rgb and rgb.header_ns > last_header
                        and time.monotonic_ns() - last_request_ns >= PERIOD_NS):
                    try:
                        require(bound is not None, "verified_robot_clock_unavailable")
                        odom_inputs = node.validate_state_and_geometry(sources, args)
                        matched = pair_rf2o(rgb, node.buffers["odom"], node.buffers["scan"])
                        resized = cv2.resize(rgb.value, (320, 240), interpolation=cv2.INTER_AREA)
                        stamp = time.monotonic_ns()
                        obs = observation(health, last_seq + 1, matched, resized, stamp, bound,
                                          task=TASKS[label], input_scope=LIVE)
                        obs["state_source"] = STATE_SOURCE
                        last_request_ns = stamp
                        last_seq += 1
                        last_header = rgb.header_ns
                        path = frames / f"{last_seq:06d}.png"
                        detail = dict(seq=last_seq, scene=label, image=str(path.relative_to(run)), task=TASKS[label],
                                      odom_inputs=odom_inputs, state_source=STATE_SOURCE,
                                      publishers=sources, native_headers_ns=[sample.header_ns for sample in matched],
                                      receipt_times_ns=[sample.receipt_ns for sample in matched],
                                      capture_lower_bounds_ns=[obs[key]["capture_ns"] for key in ("rgb", "odom", "scan")],
                                      measured_state=matched[1].value, rf2o_motion=matched[1].planar_motion,
                                      front_obstacle_m=matched[2].value,
                                      requested_ns=stamp, clock_source=obs["physical_clock"])
                        pending = pool.submit(request, args.socket, {"operation": "observe", "observation": obs}), detail
                        png(path, cv2.cvtColor(rgb.value, cv2.COLOR_RGB2BGR))
                        reason = "inference_running"
                    except ValueError as error:
                        reason = str(error)
                        if now - last_event >= 1:
                            append(run / "input_rejections.jsonl", dict(scene=label, reason=reason, monotonic_ns=time.monotonic_ns(),
                                                                       sensor_errors=dict(node.problems)))
                            last_event = now
                if not shadow and rgb and rgb.header_ns > last_recorded:
                    reason = "physical_RGB_live"
                    if not last_recorded:
                        png(frames / "first.png", cv2.cvtColor(rgb.value, cv2.COLOR_RGB2BGR))
                    last_recorded = rgb.header_ns
                if shadow:
                    receipt_now = time.monotonic_ns()
                    missing = [name for name, feed in node.buffers.items()
                               if not feed or receipt_now - feed[-1].receipt_ns > TTL_NS]
                    expiry = (report.get("candidate") or {}).get("expires_ns")
                    if missing or not bound or (expiry is not None and expiry < receipt_now):
                        report = {}
                    if missing:
                        reason = "unavailable_or_stale: " + ",".join(missing)
                        if now - last_feed_warning >= 1:
                            append(run / "input_rejections.jsonl",
                                   dict(scene=label, reason=reason, monotonic_ns=receipt_now))
                            last_feed_warning = now
                if now - last_video >= .125:
                    receipt_now = time.monotonic_ns()
                    display_rgb = rgb if rgb and receipt_now - rgb.receipt_ns <= TTL_NS else None
                    scan = node.buffers["scan"][-1] if shadow and node.buffers["scan"] else None
                    fresh_scan = scan.value if scan and receipt_now - scan.receipt_ns <= TTL_NS else None
                    connection = "SSH clock verified" if bound else "SSH clock unavailable"
                    canvas = dashboard(display_rgb, label, report, reason, node.imu_status(bound, receipt_now),
                                       now - start, "Recording" if video else "Video unavailable", connection,
                                       fresh_scan)
                    if not args.headless:
                        cv2.imshow("SmartCam Physical M1 Shadow", canvas)
                    if video is None and last_video == 0:
                        video = start_video(run, canvas)
                    if video is not None:
                        video.write(canvas)
                    last_video = now
                if not args.headless:
                    key = cv2.waitKey(1) & 255
                    if key in KEY_TASKS:
                        label = KEY_TASKS[key]
                        append(run / "scene_labels.jsonl", dict(scene=label, monotonic_ns=time.monotonic_ns()))
                        report = {}
                    elif key == ord("s") and canvas is not None:
                        png(run / f"screenshot_{time.monotonic_ns()}.png", canvas)
                    elif key == ord("q"):
                        break
    except ExternalShutdownException:
        abort_reason = "ros_context_shutdown"
    finally:
        try:
            if pending is not None:
                complete_request(run, pending)
            reliability = save_inference_stats(run) or dict(timely_predictions=0, timely_span_s=0.,
                                                           maximum_response_gap_s=None, pid_previews=0,
                                                           nonzero_applied_actions=0)
            if canvas is not None:
                png(run / "last_view.png", canvas)
            (run / "capture_summary.json").write_text(json.dumps(dict(mode="shadow" if shadow else "preview",
                                                                     counts=dict(node.counts), problems=dict(node.problems),
                                                                     publishers=sources, requests=last_seq,
                                                                     measured_wall_seconds=time.monotonic() - start,
                                                                     abort_reason=abort_reason,
                                                                     allow_closed_loop=False, watchdog_ms=TTL_NS // 1_000_000,
                                                                     **reliability), indent=2) + "\n")
        finally:
            if video is not None:
                video.release()
            node.destroy_node()
            rclpy.try_shutdown()
            if not args.headless:
                cv2.destroyAllWindows()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--socket", type=Path)
    p.add_argument("--ssh-control", type=Path)
    p.add_argument("--robot", required=True)
    p.add_argument("--rgb-topic", default=RGB_TOPIC)
    p.add_argument("--rgb-frame", default="ascamera_color_0")
    p.add_argument("--odom-topic", default=ODOM_TOPIC)
    p.add_argument("--scan-topic", default="/scan_raw")
    p.add_argument("--scan-frame", default="lidar_frame")
    p.add_argument("--forward-deg", type=float)
    p.add_argument("--seconds", type=float, default=0.)
    p.add_argument("--headless", action="store_true")
    p.add_argument("--target", choices=TASKS, default="chair")
    args = p.parse_args()
    if args.socket and (args.odom_topic != ODOM_TOPIC or args.forward_deg is None or not args.ssh_control):
        p.error("Live Shadow requires /odom_rf2o, the verified scan-forward bearing, and a current SSH ControlMaster.")
    if args.ssh_control and (not args.ssh_control.is_socket() or args.ssh_control.stat().st_uid != os.getuid()):
        p.error("Use the verified operator-owned ControlMaster socket.")
    run_capture(args)


if __name__ == "__main__":
    main()
