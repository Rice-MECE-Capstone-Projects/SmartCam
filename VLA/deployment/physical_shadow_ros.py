#!/usr/bin/env python3
"""Read M1 sensors and show a local-only Shadow dashboard."""
import argparse
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import socket
import subprocess
import time

import cv2
import numpy as np
import rclpy
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image, LaserScan

from gateway import TTL_NS, require
from physical_adapter import (TASK, ClockBound, Sample, front_clearance, header_ns,
                              measured_state, observation, pair, rgb_image)


RGB_TOPIC = "/ascamera/camera_publisher/rgb0/image"
SCENES = {ord(str(i)): name for i, name in enumerate(
    ("door_front", "door_left", "door_right", "closed_door", "no_door"), 1)}


def append(path, value):
    with path.open("a", encoding="utf-8") as log:
        log.write(json.dumps(value, allow_nan=False) + "\n")


def request(path, message):
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
        client.settimeout(15)
        client.connect(str(path))
        client.sendall(json.dumps(message, allow_nan=False, separators=(",", ":")).encode() + b"\n")
        with client.makefile("rb") as reply:
            data = reply.readline(32_768)
    require(data.endswith(b"\n"), "incomplete_shadow_response")
    return json.loads(data)


def clock_probe(control):
    robot = os.environ["SMARTCAM_M1_ADDRESS"]
    # The verified master carries a single read-only clock query. ProxyCommand=false
    # prevents a second SSH connection if the master disappeared.
    before = time.monotonic_ns()
    result = subprocess.run(["ssh", "-S", str(control), "-o", "ControlMaster=no", "-o", "BatchMode=yes",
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
        self.sources = {"rgb": (args.rgb_topic, Image, args.rgb_frame, rgb_image)}
        if shadow:
            self.sources.update(
                odom=(args.odom_topic, Odometry, None, lambda msg: measured_state(msg, args.verified_odom_child)),
                scan=(args.scan_topic, LaserScan, args.scan_frame, lambda msg: front_clearance(msg, args.forward_deg)))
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
            latest.append(Sample(stamp, received, msg.header.frame_id, convert(msg)))
        except ValueError as error:
            self.problems[f"{name}:{error}"] += 1

    def publishers(self):
        result = {}
        for key, (topic, _, _, _) in self.sources.items():
            result[key] = [p.node_namespace.rstrip("/") + "/" + p.node_name
                           for p in self.get_publishers_info_by_topic(topic)]
        return result


def text(canvas, row, value, color=(220, 225, 230)):
    cv2.putText(canvas, value, (14, row), cv2.FONT_HERSHEY_SIMPLEX, .54, color, 1, cv2.LINE_AA)


def dashboard(rgb, label, result, reason):
    canvas = np.full((655, 768, 3), (20, 25, 33), np.uint8)
    if rgb is not None:
        canvas[48:528, 64:704] = cv2.cvtColor(rgb.value, cv2.COLOR_RGB2BGR)
    text(canvas, 30, f"MentorPi M1  |  read-only Shadow  |  scene: {label}")
    text(canvas, 551, TASK)
    model = result.get("diagnostic_prediction") or {}
    if model:
        linear, angular = model["model_action"]
        gpu = model["gpu"]["allocated_bytes"] / 2**20
        text(canvas, 577, f"Last #{result['seq']}: v {linear:+.4f} m/s  w {angular:+.4f} rad/s  AI {model['inference_ns']/1e6:.1f} ms  GPU {gpu:.0f} MiB")
    else:
        text(canvas, 577, "Prediction pending")
    age = f"RGB receipt age >= {(time.monotonic_ns()-rgb.receipt_ns)/1e6:.0f} ms" if rgb else "No RGB frame"
    status = result.get("reason", reason)
    clock = result.get("physical_clock_status", result.get("clock_source", ""))
    if result.get("clock_source") == "ssh_bracket" and result.get("oldest_bound_age_ms") is not None:
        clock = f"oldest at reply <= {result['oldest_bound_age_ms']:.0f} ms under SSH bounds"
    text(canvas, 601, f"{age}    {status} {clock}"[:105], color=(90, 185, 250))
    text(canvas, 628, "Applied: 0, 0   CONTROL DISABLED    1-5: label scene    S: screenshot    Q: close")
    return canvas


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
                  oldest_bound_age_ms=(received - min(detail["capture_lower_bounds_ns"])) / 1e6)
    require(report.get("allow_closed_loop") is False and report.get("executed") is False
            and report.get("applied_action") == [0., 0.], "unexpected_shadow_verdict")
    append(run / "inferences.jsonl", dict(detail, result=report, response_ns=received))
    return report


def save_inference_stats(run):
    path = run / "inferences.jsonl"
    if not path.is_file():
        return
    by_scene = {}
    for line in path.read_text().splitlines():
        event = json.loads(line)
        by_scene.setdefault(event["scene"], []).append(event["result"])
    summary = {}
    for scene, results in by_scene.items():
        predictions = [r["diagnostic_prediction"] for r in results if r.get("diagnostic_prediction")]
        latency = [p["inference_ns"] / 1e6 for p in predictions]
        values = [p["model_action"] for p in predictions]
        summary[scene] = dict(requests=len(results), predictions=len(predictions),
                              safety=dict(Counter(r.get("reason", r["status"]) for r in results)),
                              latency_ms={q: float(np.percentile(latency, n)) for q, n in
                                          (("median", 50), ("p95", 95), ("max", 100))} if latency else None,
                              mean_vx_wz=np.mean(values, axis=0).tolist() if values else None)
    (run / "inference_statistics.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


def run_capture(args):
    shadow = args.socket is not None
    run = args.output.resolve()
    run.mkdir(parents=True, exist_ok=False)
    frames = run / "rgb"
    frames.mkdir()
    health = request(args.socket, {"operation": "health"}) if shadow else None
    if shadow:
        require(health.get("allow_closed_loop") is False and health.get("freshness_ns") == TTL_NS,
                "unexpected_shadow_controls")
    rclpy.init()
    node = SensorFeeds(args, shadow)
    pending = calibration = bound = video = canvas = None
    last_seq = last_header = last_recorded = 0
    last_event = last_probe = last_video = last_publisher_check = 0.
    label, reason = "unlabeled", "waiting_for_live_sensors"
    report, sources = {}, {}
    start = time.monotonic()
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            while rclpy.ok() and (not args.seconds or time.monotonic() - start < args.seconds):
                rclpy.spin_once(node, timeout_sec=.03)
                now = time.monotonic()
                rgb = node.buffers["rgb"][-1] if node.buffers["rgb"] else None
                if now - last_publisher_check >= 1:
                    sources = node.publishers()
                    last_publisher_check = now
                if args.ssh_control and calibration is None and now - last_probe >= 8:
                    calibration = pool.submit(clock_probe, args.ssh_control)
                    last_probe = now
                if calibration is not None and calibration.done():
                    try:
                        found = calibration.result()
                        if found.after_ns - found.before_ns <= 100_000_000:
                            bound = found
                        append(run / "clock_probes.jsonl", dict(vars(found), accepted=bound is found))
                    except (ValueError, OSError, subprocess.SubprocessError) as error:
                        append(run / "clock_probes.jsonl", {"probe_failed": type(error).__name__})
                    calibration = None
                if bound and time.monotonic_ns() - bound.after_ns > 20_000_000_000:
                    bound = None
                if pending is not None and pending[0].done():
                    ready, pending = pending, None
                    report = complete_request(run, ready)
                if shadow and pending is None and rgb and rgb.header_ns > last_header:
                    try:
                        require(len(sources) == 3 and all(len(v) == 1 for v in sources.values()),
                                "expected_unique_sensor_publishers")
                        matched = pair(rgb, node.buffers["odom"], node.buffers["scan"])
                        resized = cv2.resize(rgb.value, (320, 240), interpolation=cv2.INTER_AREA)
                        stamp = time.monotonic_ns()
                        obs = observation(health, last_seq + 1, matched, resized, stamp, bound)
                        last_seq += 1
                        last_header = rgb.header_ns
                        path = frames / f"{last_seq:06d}.png"
                        detail = dict(seq=last_seq, scene=label, image=str(path.relative_to(run)), task=TASK,
                                      publishers=sources, native_headers_ns=[sample.header_ns for sample in matched],
                                      receipt_times_ns=[sample.receipt_ns for sample in matched],
                                      capture_lower_bounds_ns=[obs[key]["capture_ns"] for key in ("rgb", "odom", "scan")],
                                      measured_state=matched[1].value, front_obstacle_m=matched[2].value,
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
                if rgb and now - last_video >= .125:
                    canvas = dashboard(rgb, label, report, reason)
                    if not args.headless:
                        cv2.imshow("SmartCam Physical M1 Shadow", canvas)
                    if video is None and last_video == 0:
                        video = start_video(run, canvas)
                    if video is not None:
                        video.write(canvas)
                    last_video = now
                if not args.headless:
                    key = cv2.waitKey(1) & 255
                    if key in SCENES:
                        label = SCENES[key]
                        append(run / "scene_labels.jsonl", dict(scene=label, monotonic_ns=time.monotonic_ns()))
                        report = {}
                    elif key == ord("s") and canvas is not None:
                        png(run / f"screenshot_{time.monotonic_ns()}.png", canvas)
                    elif key == ord("q"):
                        break
    finally:
        try:
            if pending is not None:
                complete_request(run, pending)
            save_inference_stats(run)
            if canvas is not None:
                png(run / "last_view.png", canvas)
            (run / "capture_summary.json").write_text(json.dumps(dict(mode="shadow" if shadow else "preview",
                                                                     counts=dict(node.counts), problems=dict(node.problems),
                                                                     publishers=sources, requests=last_seq), indent=2) + "\n")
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
    p.add_argument("--rgb-topic", default=RGB_TOPIC)
    p.add_argument("--rgb-frame", default="ascamera_color_0")
    p.add_argument("--odom-topic")
    p.add_argument("--verified-odom-child")
    p.add_argument("--scan-topic", default="/scan_raw")
    p.add_argument("--scan-frame", default="lidar_frame")
    p.add_argument("--forward-deg", type=float)
    p.add_argument("--seconds", type=float, default=0.)
    p.add_argument("--headless", action="store_true")
    args = p.parse_args()
    if args.socket and (not args.odom_topic or args.forward_deg is None):
        p.error("Provide the observed odometry topic and verified scan-forward bearing for Shadow.")
    if args.ssh_control and (not args.ssh_control.is_socket() or args.ssh_control.stat().st_uid != os.getuid()):
        p.error("Use the verified operator-owned ControlMaster socket.")
    run_capture(args)


if __name__ == "__main__":
    main()
