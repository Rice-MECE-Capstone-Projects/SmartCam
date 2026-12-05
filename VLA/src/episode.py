"""Fresh Gazebo instance per episode. This module is the only motion publisher."""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import math
import sys
import os
from pathlib import Path
import queue
import shutil
import signal
import socket
import struct
import subprocess
from tempfile import TemporaryDirectory
import threading
import time
import uuid

import cv2
import numpy as np

from common import BASELINE, CFG, DRIVE, NS, ROBOT, ROOT, SAFETY_FAULTS, TASK, append_event, atomic_json, digest, limited, wrap
from indoor import distances
from isolation import check_graph, select_environment
from recording import FrameWriter
from screenshot import capture_gazebo
from shutdown import instance_state
from swept_guard import swept_reason
from world import Grid, distance_to_piece, robot_xml, world_xml

TTL = int(CFG["freshness_s"] * 1e9)
PERIOD = int(1e9 / CFG["policy_hz"])
CLOCK_PUBLISH_HZ = 20.0
CLOCK_TICK = int(1e9 / CLOCK_PUBLISH_HZ)
LEASE_INTERVAL = 25_000_000
PAUSE_DWELL = 350_000_000


def cadence_slot(due, sim, ready):
    """Leave a due slot open for one clock tick while waiting for its sensors."""
    if sim < due or (not ready and sim - due < CLOCK_TICK):
        return due, False
    return due + ((sim - due) // PERIOD + 1) * PERIOD, True


def scan_at(history, sim, now):
    for message, received in reversed(history):
        if 0 <= sim - ns(message.header.stamp) <= TTL and 0 <= now - received <= TTL:
            return message, received
    return None


def freeze_sample(previous, status, now, ros_clock, initial_pause=False):
    """Require fresh, stable physics and ROS clock samples during a latched stop."""
    if (not status or status["reason"] != "stop_requested" or not status["paused"]
            or not 0 <= now - status["monotonic_ns"] <= TTL):
        return None, False
    aligned = 0 < ros_clock <= status["sim_ns"] < ros_clock + CLOCK_TICK
    if not aligned and not (initial_pause and ros_clock == status["sim_ns"] == 0):
        return None, False
    pair = (status["sim_ns"], ros_clock)
    if previous is None or previous[0] != pair:
        return (pair, status["monotonic_ns"]), False
    return previous, status["monotonic_ns"] - previous[1] >= PAUSE_DWELL


def ns(stamp):
    return stamp.sec * 10**9 + stamp.nanosec


def read(path):
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        return None


def teacher_control(scene, truth, rgb, progress):
    x, y, yaw = truth["x"], truth["y"], truth["yaw"]
    if scene["difficulty"] == "hard" and not progress["seen"]:
        # All search labels have the same sign. Geometry admits a plausible projection;
        # the sensed jamb colors in both projected strips confirm actual RGB visibility.
        jambs = [p for p in scene["pieces"] if p["name"].startswith("jamb_")]
        columns = []
        for jamb in jambs:
            dx, dy = jamb["xyz"][0] - x, jamb["xyz"][1] - y
            angle = wrap(math.atan2(dy, dx) - yaw)
            if abs(angle) < .59:
                columns.append(round(160 - 160 * math.tan(angle) / math.tan(.6)))
        color = np.array(scene["door"]["color"], np.float32)
        color = color / color.sum()
        visible = []
        for col in columns:
            patch = rgb[24:145, max(0, col - 10):min(320, col + 11)].astype(np.float32)
            chroma = patch / np.maximum(1, patch.sum(axis=2, keepdims=True))
            visible.append(np.count_nonzero(np.linalg.norm(chroma - color, axis=2) < .09) > 16)
        if len(visible) != 2 or not all(visible):
            return [0., .36]
        progress["seen"] = True
    path = scene["planner_waypoints"]
    if not path:
        return [0., 0.]
    i = progress["waypoint"]
    points = (x, y)
    if i < len(path) - 1 and math.dist(points, path[i]) <= .075:
        progress["waypoint"] = i = i + 1
    tx, ty = path[i]
    final = i == len(path) - 1 and math.dist(points, (tx, ty)) <= .09
    angle = scene["door"]["yaw"] if final else math.atan2(ty - y, tx - x)
    error = wrap(angle - yaw)
    w = max(-.55, min(.55, 2.1 * error))
    if final:
        return [0., 0. if abs(error) < .045 else w]
    distance = math.dist(points, (tx, ty))
    v = min(.142, 1.5 * distance) * max(0., math.cos(error))
    if scene.get("teacher_profile") == "progressive_braking" and i == len(path) - 1:
        v = min(v, .040 + .42 * max(0., distance - .09))
    return [v if abs(error) < .34 else 0., w]


class Worker:
    def __init__(self, directory, session, checkpoint, task):
        self.session, self.task = session, task
        self.responses = queue.Queue()
        self.requests = queue.Queue(maxsize=1)
        self.pending = None
        with open(directory / "model.log", "xb") as log:
            self.process = subprocess.Popen([str(ROOT / "scripts/model-env"), str(ROOT / "src/policy.py"),
                                             "worker", "--checkpoint", str(checkpoint), "--session", session,
                                             "--seed", str(CFG["train_seed"])], stdin=subprocess.PIPE,
                                            stdout=subprocess.PIPE, stderr=log, start_new_session=True)
        for method in (self.receive, self.send):
            threading.Thread(target=method, daemon=True).start()

    def receive(self):
        for line in self.process.stdout:
            try:
                self.responses.put(json.loads(line))
            except ValueError:
                self.responses.put({"reject": "invalid_worker_json"})

    def send(self):
        try:
            while (packet := self.requests.get()) is not None:
                self.process.stdin.write(packet)
                self.process.stdin.flush()
        except (OSError, ValueError):
            return

    def submit(self, observation, seq):
        if self.pending is not None:
            raise RuntimeError("one in-flight prediction allowed")
        envelope = dict(session=self.session, seq=seq, receive_ns=observation["receive_ns"],
                        state=observation["state"], task=self.task)
        header = json.dumps(envelope, allow_nan=False).encode()
        self.requests.put_nowait(struct.pack("!I", len(header)) + header + observation["rgb"].tobytes())
        self.pending = observation, seq

    def get(self):
        try:
            return self.responses.get_nowait()
        except queue.Empty:
            return None

    def close(self):
        try:
            self.requests.put_nowait(None)
        except queue.Full:
            pass
        stop_child(self.process)


def stop_child(process):
    if process is None or process.poll() is not None:
        return
    process.send_signal(signal.SIGTERM)
    try:
        process.wait(timeout=6)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=3)


def process_group_gone(pid):
    try:
        os.killpg(pid, 0)
    except ProcessLookupError:
        return True
    except PermissionError:
        return False
    return False


def candidate(response, session, seq, observation, now_ns, now_sim_ns):
    if response.get("session") != session or response.get("seq") != seq:
        raise ValueError("candidate_session_sequence")
    if "reject" in response:
        raise ValueError(response["reject"])
    started, done = response.get("started_ns"), response.get("completed_ns")
    if (type(started) is not int or type(done) is not int
            or not observation["receive_ns"] <= started <= done <= now_ns):
        raise ValueError("candidate_timestamp")
    if not 0 <= now_ns - observation["receive_ns"] <= TTL or not 0 <= now_sim_ns - observation["stamp_ns"] <= TTL:
        raise ValueError("stale_candidate")
    if response.get("units") != ["m/s", "rad/s"] or response.get("frame") != "base_footprint":
        raise ValueError("candidate_units_frame")
    return limited(response.get("action"))


class Runtime:
    def __init__(self, directory, scene, source, checkpoint, domain, master, instance, stop_marker):
        import rclpy
        from geometry_msgs.msg import Twist
        from nav_msgs.msg import Odometry
        from rosgraph_msgs.msg import Clock
        from rclpy.signals import SignalHandlerOptions
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy, qos_profile_sensor_data
        from sensor_msgs.msg import Image, LaserScan, CameraInfo
        from tf2_msgs.msg import TFMessage

        self.directory, self.scene, self.source = directory, scene, source
        self.instance = instance
        self.stop_marker = stop_marker
        self.checkpoint = checkpoint
        self.session = uuid.uuid4().hex
        self.volatile = TemporaryDirectory(prefix="smartcam-doornav-", dir="/dev/shm")
        self.buffer = Path(self.volatile.name)
        self.instance["volatile_evidence_dir"] = str(self.buffer)
        os.environ.update(ROS_DOMAIN_ID=str(domain), GAZEBO_MASTER_URI=f"http://127.0.0.1:{master}")
        self.rclpy, self.Twist = rclpy, Twist
        rclpy.init(args=[], signal_handler_options=SignalHandlerOptions.NO)
        self.node = rclpy.create_node("door_nav_supervisor", namespace=NS, enable_rosout=False)
        self.executor = SingleThreadedExecutor()
        self.executor.add_node(self.node)
        self.processes, self.worker, self.publisher = [], None, None
        self.last_clock, self.clock_wall = 0, 0
        self.clock_count, self.started = 0, 0
        self.received, self.counts, self.odom_history = {}, {}, deque(maxlen=40)
        self.scan_history = deque(maxlen=8)
        self.late_sensors = {}
        self.closing = False
        self.advance_started = False
        self.drop_clock = False
        self.withheld_clock = None
        self.lease_mode, self.lease_wall = None, 0
        self.command, self.outcome, self.released = [0., 0.], "initializing", False
        self.truth = None
        self.recorder = None
        self.sensor_times = {}
        latest = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.node.create_subscription(Clock, "/clock", self.clock_cb, latest)
        transient = QoSProfile(depth=5, reliability=ReliabilityPolicy.RELIABLE,
                               durability=DurabilityPolicy.TRANSIENT_LOCAL)
        for typ, topic, key, qos in [
            (Image, NS + "/front/image_raw", "rgb", latest),
            (LaserScan, NS + "/scan", "scan", latest),
            (Odometry, NS + "/odom", "odom", qos_profile_sensor_data),
            (CameraInfo, NS + "/front/camera_info", "camera_info", qos_profile_sensor_data),
            (TFMessage, "/tf", "tf", qos_profile_sensor_data),
            (TFMessage, "/tf_static", "tf_static", transient),
        ]:
            self.node.create_subscription(typ, topic, lambda msg, k=key: self.sensor(k, msg), qos)

    def sensor(self, key, message):
        received = time.monotonic_ns()
        if self.closing:
            self.late_sensors[key] = self.late_sensors.get(key, 0) + 1
            return
        stamp = message.transforms[0].header.stamp if key in ("tf", "tf_static") and message.transforms else getattr(getattr(message, "header", None), "stamp", None)
        times = self.sensor_times.setdefault(key, [])
        if key in ("rgb", "scan", "odom") and times and stamp is not None and ns(stamp) <= times[-1][0]:
            return
        self.counts[key] = self.counts.get(key, 0) + 1
        self.received[key] = message, received
        if stamp is not None:
            times.append((ns(stamp), received))
        if key == "odom":
            self.odom_history.append((message, received))
        elif key == "scan":
            self.scan_history.append((message, received))

    def clock_cb(self, message):
        stamp, received = ns(message.clock), time.monotonic_ns()
        if self.drop_clock:
            self.withheld_clock = stamp, received
            return
        self.accept_clock(stamp, received)

    def accept_clock(self, stamp, received):
        if stamp < self.last_clock and not self.closing:
            raise RuntimeError("sim_clock_reset")
        if stamp > self.last_clock:
            self.last_clock, self.clock_wall = stamp, received
            self.clock_count += 1
            self.sensor_times.setdefault("clock", []).append((stamp, self.clock_wall))

    def sensor_evidence(self):
        return {key: times for key, times in self.sensor_times.items()}

    def event(self, state, **details):
        append_event(self.buffer / "supervisor_events.jsonl",
                     dict(state=state, session=self.session, wall_ns=time.monotonic_ns(),
                          sim_ns=self.last_clock, **details))

    def lease(self, mode):
        now = time.monotonic_ns()
        if mode == self.lease_mode and now - self.lease_wall < LEASE_INTERVAL:
            return
        path = self.buffer / "lease.tmp"
        path.write_text(f"{self.session} {mode} {now}\n")
        path.replace(self.buffer / "lease")
        self.lease_mode, self.lease_wall = mode, now

    def guard_stop_request(self):
        if (self.directory / "STOP").exists() or (self.stop_marker and self.stop_marker.exists()):
            (self.buffer / "STOP").touch()
            raise RuntimeError("external_stop")

    def spin(self, advance=False):
        self.guard_stop_request()
        if any(process.poll() is not None for process in self.processes):
            raise RuntimeError("Gazebo_or_TF_process_exit")
        if self.worker and self.worker.process.poll() is not None:
            raise RuntimeError("model_process_exit")
        self.lease("advance" if advance else "pause")
        self.executor.spin_once(timeout_sec=.008)
        # A ready RGB/TF callback can precede the clock or scan in the executor.
        # Drain a small bounded ready batch before deciding whether a stream stalled.
        for _ in range(6):
            self.executor.spin_once(timeout_sec=0)
        if advance:
            status = read(self.buffer / "watchdog.json")
            if status and status["paused"] and status["reason"] != "requested_pause":
                raise RuntimeError(f"Gazebo_watchdog_{status['reason']}")
            if self.clock_wall and time.monotonic_ns() - self.clock_wall > TTL:
                self.event("clock_deadline", clock_receive_ns=self.clock_wall, watchdog=status,
                           truth_clock_ns=(read(self.buffer / "truth.json") or {}).get("sim_ns"))
                raise RuntimeError("sim_clock_stalled")
        self.truth = read(self.buffer / "truth.json")
        if advance and self.truth and self.last_clock - self.truth["sim_ns"] > TTL:
            raise RuntimeError("Gazebo_truth_audit_stalled")

    def wait(self, condition, timeout, advance=False):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            self.spin(advance)
            result = condition()
            if result:
                return result
        raise TimeoutError(f"startup deadline ({timeout}s)")

    def spawn(self, command, name, **options):
        self.guard_stop_request()
        with open(self.directory / f"{name}.log", "xb") as log:
            if name == "gazebo":
                self.instance.update(launch="starting", session=self.session)
                atomic_json(self.directory / "instance.json", self.instance)
            try:
                self.guard_stop_request()
                process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                           start_new_session=True, **options)
            except (OSError, RuntimeError) as exc:
                if name == "gazebo":
                    self.instance.update(launch="not_started", spawn_error=str(exc))
                    atomic_json(self.directory / "instance.json", self.instance)
                raise
        self.processes.append(process)
        if name == "gazebo":
            self.instance.update(launch="spawned", gazebo_pid=process.pid)
            atomic_json(self.directory / "instance.json", self.instance)
        self.event("child_started", child=name, pid=process.pid)
        return process

    def begin(self, world, gui=False):
        from gazebo_msgs.srv import SpawnEntity
        from geometry_msgs.msg import Pose

        self.event("isolated_probe")
        check_graph(self.node)
        until = time.monotonic() + 3
        while time.monotonic() < until:
            self.spin()
            check_graph(self.node)
        self.event("supervisor_initializing", graph=check_graph(self.node), guard_enabled=False)
        log_dir = self.directory / "gazebo_logs"
        log_dir.mkdir()
        params = self.directory / "gazebo_ros.yaml"
        params.write_text(f"/gazebo:\n  ros__parameters:\n    publish_rate: {CLOCK_PUBLISH_HZ:.1f}\n")
        env = dict(os.environ, DOOR_NAV_EPISODE=str(self.directory), DOOR_NAV_SESSION=self.session,
                   DOOR_NAV_BUFFER=str(self.buffer),
                   GAZEBO_LOG_PATH=str(log_dir), LIBGL_ALWAYS_SOFTWARE=os.environ.get("LIBGL_ALWAYS_SOFTWARE", "1"))
        self.spawn(["gzserver", "--verbose", "--pause", "--seed", str(self.scene["seed"]),
                    "-s", "libgazebo_ros_init.so", "-s", "libgazebo_ros_factory.so", str(world),
                    "--ros-args", "--params-file", str(params), "--"],
                   "gazebo", env=env)
        self.wait(lambda: read(self.buffer / "watchdog.json"), 30)
        status = read(self.buffer / "watchdog.json")
        physics = read(self.directory / "physics.json")
        if not status["paused"] or not physics or (physics["type"], physics["solver"], physics["iters"],
                physics["step"], physics["update_rate"]) != ("ode", "quick", 500, .001, 1000):
            raise RuntimeError(f"physics or paused init audit failed {physics}, {status}")
        robot = robot_xml(self.scene.get("wheel_traction_scale", 1.0))
        self.spawn(["/opt/ros/humble/lib/robot_state_publisher/robot_state_publisher", "--ros-args",
                    "-r", "__node:=m1_frames", "-r", f"__ns:={NS}", "-p", f"robot_description:={robot}"],
                   "frames")
        client = self.node.create_client(SpawnEntity, "/spawn_entity")
        self.wait(client.service_is_ready, 15)
        req = SpawnEntity.Request()
        req.name, req.xml, req.reference_frame = ROBOT, robot, "world"
        req.initial_pose = Pose()
        x, y, yaw = self.scene["spawn"]
        req.initial_pose.position.x, req.initial_pose.position.y, req.initial_pose.position.z = x, y, .04
        req.initial_pose.orientation.z, req.initial_pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        future = client.call_async(req)
        self.wait(future.done, 30)
        if not future.result().success:
            raise RuntimeError(future.result().status_message)
        self.wait(lambda: self.node.count_subscribers(DRIVE), 15)
        self.event("drive_disabled_graph_audit", graph=check_graph(self.node, armed=True))
        # No publisher while the paused model loads or the stationary sensors warm up.
        if self.source in ("baseline", "student"):
            self.worker = Worker(self.directory, self.session, self.checkpoint, self.scene["task"])
            welcome = self.wait(self.worker.get, 120)
            if welcome != {"status": "loaded"}:
                raise RuntimeError("worker initialization failed")
        gui_client = self.spawn(["gzclient"], "gazebo_gui", env=env) if gui else None
        self.event("sensor_advance_requested")
        self.advance_started = True
        self.wait(lambda: self.clock_count > 2, 20, True)
        self.wait(lambda: self.observation() and {"tf", "tf_static", "camera_info"} <= self.received.keys(), 20, True)
        stationary = self.truth
        start_sim, start_wall = self.last_clock, time.monotonic_ns()
        self.wait(lambda: self.last_clock - start_sim >= 12_000_000_000, 60, True)
        end = self.truth
        obs = self.observation()
        if obs is None or end["collision"]:
            raise RuntimeError("invalid sensor or non-floor contact during stationary checks")
        clock_stamps = [stamp for stamp, _ in self.sensor_times["clock"] if stamp >= start_sim]
        clock_period_s = float(np.median(np.diff(clock_stamps)) / 1e9)
        if not math.isclose(clock_period_s, 1 / CLOCK_PUBLISH_HZ, abs_tol=.005):
            raise RuntimeError(f"unexpected Gazebo /clock publish period: {clock_period_s:.3f}s")
        drift = math.hypot(end["x"] - stationary["x"], end["y"] - stationary["y"])
        yaw_drift = abs(wrap(end["yaw"] - stationary["yaw"]))
        scan = self.received["scan"][0]
        info = self.received["camera_info"][0]
        tf = {(item.header.frame_id, item.child_frame_id) for item in self.received["tf"][0].transforms}
        static_tf = {(item.header.frame_id, item.child_frame_id) for item in self.received["tf_static"][0].transforms}
        valid_scan = any(math.isfinite(value) and scan.range_min <= value <= scan.range_max for value in scan.ranges)
        if (not valid_scan or scan.header.frame_id != "lidar_frame" or info.width != 320 or info.height != 240
                or info.header.frame_id != "depth_cam_optical"
                or ("depth_cam", "depth_cam_optical") not in static_tf
                or ("odom", "base_footprint") not in tf or ("base_footprint", "base_link") not in static_tf):
            raise RuntimeError("LiDAR, camera_info or M1 TF validation failed")
        if not cv2.imwrite(str(self.directory / "sensor_rgb.png"), cv2.cvtColor(obs["rgb"], cv2.COLOR_RGB2BGR)):
            raise RuntimeError("RGB evidence write failed")
        atomic_json(self.directory / "scene_validation.json",
                    dict(physics=physics, spawn=self.scene["spawn"], stationary=stationary, end=end,
                         drift_m=drift, yaw_drift_rad=yaw_drift, sensor_counts=self.counts,
                         clock_count=self.clock_count, clock_median_sim_period_s=clock_period_s,
                         tf=sorted(tf), static_tf=sorted(static_tf),
                         ros_graph={topic: dict(types=types, publishers=[
                             [endpoint.node_namespace, endpoint.node_name]
                             for endpoint in self.node.get_publishers_info_by_topic(topic)])
                             for topic, types in self.node.get_topic_names_and_types()
                             if topic.startswith(NS + "/") or topic in ("/clock", "/tf", "/tf_static")},
                         stationary_rtf=(self.last_clock - start_sim) / (time.monotonic_ns() - start_wall),
                         odom_state=obs["state"], truth_state=[end["v"], end["w"]],
                         lidar=dict(ranges=[v if math.isfinite(v) else None for v in scan.ranges],
                                    angle_min=scan.angle_min, angle_increment=scan.angle_increment,
                                    frame=scan.header.frame_id, stamp_ns=ns(scan.header.stamp))))
        if drift > .03 or yaw_drift > .05 or np.std(obs["rgb"]) < 4:
            raise RuntimeError("stationary drift or RGB audit failed")
        if len(end.get("wheel_floor_contact_steps", [])) != 4 or not all(end["wheel_floor_contact_steps"]):
            raise RuntimeError("one or more wheel collisions never contacted the floor")
        if gui_client:
            with ThreadPoolExecutor(max_workers=1) as executor:
                screenshot = self.directory / "scene.png"
                future = executor.submit(capture_gazebo, gui_client.pid, screenshot)
                self.wait(future.done, 20, True)
                evidence = future.result()
                if cv2.imread(str(screenshot)) is None:
                    raise RuntimeError("Gazebo screenshot decode failed")
                self.event("gazebo_screenshot_saved", image=screenshot.name, **evidence)
            if os.environ.get("SMARTCAM_REQUIRE_VIDEO_PROBE") == "1":
                video_probe = self.wait(lambda: read(self.directory / "video_preflight.json"), 15, True)
                if video_probe.get("passed") is not True:
                    raise RuntimeError("independent continuous video preflight failed")
                self.event("continuous_video_preflight", **video_probe)
        if self.worker:
            # Each warm-up uses a live RGB/odom pair. There is no publisher yet.
            for seq in range(3):
                obs = self.wait(self.observation, 2, True)
                self.worker.submit(obs, seq)
                response = self.wait(self.worker.get, 10, True)
                self.worker.pending = None
                self.event("warmup_result", response=response)
                if seq == 2:
                    candidate(response, self.session, seq, obs, time.monotonic_ns(), self.last_clock)
        check_graph(self.node, armed=True)

    def observation(self):
        if self.truth is None or "rgb" not in self.received or not self.odom_history:
            return None
        rgb, rgb_wall = self.received["rgb"]
        stamp = ns(rgb.header.stamp)
        odom, odom_wall = min(self.odom_history, key=lambda entry: abs(ns(entry[0].header.stamp) - stamp))
        odom_stamp = ns(odom.header.stamp)
        scan = scan_at(self.scan_history, self.last_clock, time.monotonic_ns())
        if scan is None:
            return None
        _, scan_wall = scan
        wall = min(rgb_wall, odom_wall)
        if (not 0 < stamp or not 0 <= time.monotonic_ns() - min(wall, scan_wall, self.clock_wall) <= TTL
                or not 0 <= self.last_clock - stamp <= TTL
                or abs(stamp - odom_stamp) > int(CFG["sync_tolerance_s"] * 1e9)
                or abs(self.truth["sim_ns"] - stamp) > int(CFG["sync_tolerance_s"] * 1e9)):
            return None
        if ((rgb.width, rgb.height, rgb.step) != (320, 240, 960) or rgb.encoding.lower() not in ("rgb8", "bgr8")
                or rgb.header.frame_id != "depth_cam_optical" or odom.child_frame_id != "base_footprint"):
            raise ValueError("unexpected_sensor_contract")
        pixels = np.frombuffer(rgb.data, dtype=np.uint8).reshape(240, 320, 3)
        if rgb.encoding.lower() == "bgr8":
            pixels = pixels[:, :, ::-1].copy()
        state = [odom.twist.twist.linear.x, odom.twist.twist.angular.z]
        if not all(math.isfinite(value) for value in state):
            raise ValueError("nonfinite_odometry_state")
        pose = odom.pose.pose
        return dict(rgb=pixels, state=state, stamp_ns=stamp, odom_stamp_ns=odom_stamp, rgb_receive_ns=rgb_wall,
                    odom_pose=[pose.position.x, pose.position.y, pose.position.z, pose.orientation.x,
                               pose.orientation.y, pose.orientation.z, pose.orientation.w],
                    odom_receive_ns=odom_wall, receive_ns=wall, sampled_ns=time.monotonic_ns())

    def exercise_watchdog(self, fault):
        if self.publisher is not None:
            raise RuntimeError("fault exercise must start with publisher disabled")
        self.event("fault_injected", fault=fault)
        if fault == "clock_delivery_stalled":
            self.drop_clock = True
            try:
                self.wait(lambda: False, 3, True)
            except RuntimeError as exc:
                if str(exc) != SAFETY_FAULTS[fault]:
                    raise
                self.event("fault_detected_no_motion", reason=str(exc))
                return str(exc)
            finally:
                self.drop_clock = False
                if self.withheld_clock is not None:
                    # The probe withheld a real callback from the supervisor.
                    # Replay its original stamp only after the fault was detected.
                    self.accept_clock(*self.withheld_clock)
                    self.event("fault_clock_callback_released", received_ns=self.clock_wall)
        if fault == "heartbeat_missing":
            (self.buffer / "lease").unlink()
        elif fault == "heartbeat_invalid":
            path = self.buffer / "lease.tmp"
            path.write_text("malformed heartbeat")
            path.replace(self.buffer / "lease")
        elif fault == "heartbeat_expired":
            pass
        else:
            raise ValueError(fault)
        expected = SAFETY_FAULTS[fault]
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            self.executor.spin_once(timeout_sec=.04)
            status = read(self.buffer / "watchdog.json")
            if status and status["paused"] and status["reason"] == expected:
                self.event("fault_pause_detected", watchdog=status)
                return expected
        raise RuntimeError(f"watchdog did not confirm {fault}")

    def publish(self, action, source=None):
        message = self.Twist()
        bounded = limited(action)
        message.linear.x, message.angular.z = bounded
        wall, sim = time.monotonic_ns(), self.last_clock
        self.publisher.publish(message)
        append_event(self.buffer / "actions.jsonl", dict(
            source=source or self.source, action=bounded, sim_ns=sim, monotonic_ns=wall,
            session=self.session,
        ))
        return wall, sim

    def rollout(self):
        control_mode = os.environ.get("SMARTCAM_VLA_CONTROL_MODE", "direct")
        adapter = None
        if control_mode != "direct":
            if self.source != "student":
                raise ValueError("VLA comparison adapters require a simulated student episode")
            sys.path.insert(0, str(ROOT / "SmartCam_M1_VLA_Deployment"))
            from low_level.vla_experiment import DifferentialComparisonAdapter
            from low_level.state_estimator import State
            adapter = DifferentialComparisonAdapter(control_mode)
        self.event("vla_control_configuration", mode=control_mode)
        obstacles = Grid(self.scene["pieces"]).pieces
        self.recorder = FrameWriter(self.buffer)
        self.publisher = self.node.create_publisher(self.Twist, DRIVE, 1)
        self.wait(lambda: self.node.count_subscribers(DRIVE) == 1, 2, True)
        self.event("simulation_only_release", graph=check_graph(self.node, armed=True))
        self.released = True
        self.started = self.last_clock
        start_wall = time.monotonic_ns()
        next_tick, next_guard, seq, misses = self.started, start_wall, 3, 0
        last_rgb, hold, dwell, stale, prediction_count, cycles, frames = 0, None, None, 0, 0, 0, 0
        interventions = 0
        intervention_reason = None
        stats, ages, sim_ages = [], [], []
        path_length, last_truth, next_path = 0., self.truth, self.started
        progress = dict(waypoint=1, seen=False)
        path = self.buffer
        min_clearance = math.inf
        last_guard_scan = None

        def sweep(sample, now, sim, action):
            if sample is None:
                return "scan_stale"
            scan, received = sample
            age = max(now - received, sim - ns(scan.header.stamp)) / 1e9
            odom = next((message for message, receipt in reversed(self.odom_history)
                         if 0 <= now - receipt <= TTL and 0 <= sim - ns(message.header.stamp) <= TTL), None)
            if odom is None:
                return "swept_stale_odometry"
            twist = odom.twist.twist
            return swept_reason(scan, age, action, [twist.linear.x, twist.angular.z], self.command)

        def record(obs, scan_sample, raw, bounded, applied, reason, submit_wall, submit_sim, reply=None):
            nonlocal frames
            if obs is None:
                return
            filename = f"{frames:06d}.png"
            metadata = {k: v for k, v in obs.items() if k != "rgb"}
            decision = dict(metadata, episode_id=self.session, frame_id=frames,
                         image="rgb/" + filename, action_source=self.source, task=self.scene["task"],
                         scene_id=self.scene["scene"], target_category=self.scene["target_category"],
                         raw_action=raw, limited_action=bounded, applied_action=applied, rejection=reason,
                         collision=self.truth["collision"], inference=reply,
                         action_submit_mono_ns=submit_wall, action_submit_sim_ns=submit_sim)
            scan, scan_wall = scan_sample or self.scan_history[-1]
            self.recorder.submit(obs["rgb"], decision, dict(
                frame_id=frames, scan_stamp_ns=ns(scan.header.stamp), scan_receive_ns=scan_wall,
                scan_frame=scan.header.frame_id, angle_min=scan.angle_min, angle_increment=scan.angle_increment,
                ranges=[v if math.isfinite(v) else None for v in scan.ranges],
                odom_stamp_ns=obs["odom_stamp_ns"], odom_pose=obs["odom_pose"], odom_twist=obs["state"],
                truth=self.truth))
            frames += 1

        while True:
            self.spin(True)
            self.recorder.check()
            now = time.monotonic_ns()
            sim = self.last_clock
            if not self.truth or now - start_wall > int(CFG["episode_wall_s"] * 1e9):
                self.outcome = "wall_deadline"
                break
            if self.truth["collision"]:
                self.outcome = "collision"
                break
            if sim >= next_path:
                path_length += math.dist((last_truth["x"], last_truth["y"]), (self.truth["x"], self.truth["y"]))
                last_truth = self.truth
                clearance = min(distance_to_piece((self.truth["x"], self.truth["y"]), part)
                                for part in obstacles) - CFG["footprint_radius_m"]
                min_clearance = min(min_clearance, clearance)
                append_event(path / "trajectory.jsonl", dict(self.truth, elapsed_sim_s=(sim - self.started) / 1e9,
                             estimated_footprint_clearance_m=clearance))
                next_path += 100_000_000
            elapsed = (sim - self.started) / 1e9
            if elapsed >= CFG["episode_sim_s"]:
                self.outcome = "timeout"
                break
            if now >= next_guard:
                check_graph(self.node, armed=True)
                next_guard = now + int(1e9 / CFG["supervisor_hz"])
            if hold and (now - hold["receive_ns"] > TTL or sim - hold["stamp_ns"] > TTL
                         or scan_at(self.scan_history, sim, now) is None):
                if self.command != [0., 0.]:
                    interventions += 1
                    self.publish([0., 0.], "expired_command_stop")
                    self.event("expired_command_stop", held_wall_age_s=(now - hold["receive_ns"]) / 1e9,
                               held_sim_age_s=(sim - hold["stamp_ns"]) / 1e9)
                    if self.source == "student":
                        self.outcome, intervention_reason = "safety_intervention", "expired_command_stop"
                        break
                self.command, hold, dwell = [0., 0.], None, None
            if self.safety_profile == "swept" and hold and self.command != [0., 0.]:
                fresh_scan = scan_at(self.scan_history, sim, now)
                if fresh_scan is not None and fresh_scan[1] != last_guard_scan:
                    last_guard_scan = fresh_scan[1]
                    held_reason = sweep(fresh_scan, now, sim, self.command)
                    if held_reason:
                        interventions += 1
                        self.publish([0., 0.], "safety_stop")
                        self.event("swept_hold_rejected", reason=held_reason, candidate=self.command)
                        self.command, hold, dwell = [0., 0.], None, None
                        if self.source == "student":
                            self.outcome, intervention_reason = "safety_intervention", held_reason
                            break

            if adapter is not None and hold and adapter.expired(sim):
                self.publish([0., 0.], "vla_reference_expired")
                self.command, hold = [0., 0.], None
                adapter.cancel()
            obs, reply, raw, bounded, reason = None, None, None, None, None
            if self.worker and self.worker.pending:
                if (now - self.worker.pending[0]["receive_ns"] > 5 * TTL and self.worker.responses.empty()):
                    raise RuntimeError("model_inference_heartbeat_timeout")
                reply = self.worker.get()
                if reply is not None:
                    obs, request_seq = self.worker.pending
                    self.worker.pending = None
                    prediction_count += 1
                    raw = reply.get("action")
                    if type(reply.get("completed_ns")) is int and type(reply.get("started_ns")) is int:
                        stats.append((reply["completed_ns"] - reply["started_ns"]) / 1e9)
                        ages.append((reply["completed_ns"] - obs["receive_ns"]) / 1e9)
                        sim_ages.append((sim - obs["stamp_ns"]) / 1e9)
                    try:
                        bounded = candidate(reply, self.session, request_seq, obs, time.monotonic_ns(), sim)
                    except ValueError as exc:
                        reason = str(exc)
                        stale += int(reason.startswith("stale"))
            latest = self.observation() if sim >= next_tick else None
            ready = bool(latest and latest["stamp_ns"] > last_rgb)
            next_tick, tick = cadence_slot(next_tick, sim, ready)
            if tick:
                cycles += 1
                if ready:
                    if self.worker is None:
                        obs = latest
                        raw = teacher_control(self.scene, self.truth, obs["rgb"], progress)
                        bounded = limited(raw)
                        last_rgb = obs["stamp_ns"]
                    elif self.worker.pending is None:
                        self.worker.submit(latest, seq)
                        seq += 1
                        last_rgb = latest["stamp_ns"]
                    else:
                        misses += 1
                else:
                    misses += 1
            if obs is not None:
                now = time.monotonic_ns()
                scan_sample = scan_at(self.scan_history, sim, now)
                if reason is None and (not 0 <= now - obs["receive_ns"] <= TTL
                                      or not 0 <= sim - obs["stamp_ns"] <= TTL
                                      or not 0 <= now - self.clock_wall <= TTL):
                    reason = "stale_at_submission"
                if reason is None and self.source == "student" and raw != bounded:
                    reason = "candidate_action_limit"
                if reason is None and adapter is not None:
                    measured = next((msg for msg, arrival in reversed(self.odom_history)
                                     if 0 <= now-arrival <= TTL and 0 <= sim-ns(msg.header.stamp) <= TTL), None)
                    if measured is None:
                        reason = "low_level_feedback_stale"
                    else:
                        pose, twist = measured.pose.pose, measured.twist.twist
                        q = pose.orientation
                        heading = math.atan2(2*(q.w*q.z+q.x*q.y), 1-2*(q.y*q.y+q.z*q.z))
                        state = State(ns(measured.header.stamp), (pose.position.x, pose.position.y, heading),
                                      (twist.linear.x, twist.linear.y, twist.angular.z), "MEASURED_GAZEBO")
                        try:
                            bounded = adapter.step(bounded, state, obs["stamp_ns"], sim)
                        except ValueError as error:
                            reason = str(error)
                if reason is None:
                    if scan_sample is None:
                        reason = "scan_stale"
                    else:
                        scan = scan_sample[0]
                        ahead = [value for i, value in enumerate(scan.ranges)
                                 if abs(scan.angle_min + i * scan.angle_increment) < .35
                                 and math.isfinite(value) and value >= scan.range_min]
                        if bounded[0] > .001 and min(ahead, default=scan.range_max) < .19:
                            reason = "lidar_stop"
                        if reason is None and self.safety_profile == "swept":
                            reason = sweep(scan_sample, now, sim, bounded)
                            last_guard_scan = scan_sample[1]
                self.command = bounded if reason is None else [0., 0.]
                submit_wall, submit_sim = self.publish(self.command, "safety_stop" if reason else None)
                if reason:
                    interventions += 1
                hold = obs if reason is None else None
                record(obs, scan_sample, raw, bounded, self.command, reason, submit_wall, submit_sim, reply)
                if reason in ("invalid_action", "candidate_units_frame", "candidate_timestamp",
                              "candidate_session_sequence", "invalid_worker_json"):
                    raise RuntimeError(reason)
                if reason and self.source == "student":
                    self.outcome, intervention_reason = "safety_intervention", reason
                    break
                stopped = (raw is not None and reason is None and abs(raw[0]) < CFG["stop_v_m_s"]
                           and abs(raw[1]) < CFG["stop_w_rad_s"])
                if hold is not None:
                    hold["policy_stopped"] = stopped
                    hold["submit_mono_ns"], hold["submit_sim_ns"] = submit_wall, submit_sim
            distance, target_heading, nearest = distances(self.scene, self.truth)
            heading_error = abs(wrap(self.truth["yaw"] - target_heading))
            aligned = heading_error <= math.radians(CFG["yaw_tolerance_deg"])
            stationary = abs(self.truth["v"]) < CFG["stop_v_m_s"] and abs(self.truth["w"]) < CFG["stop_w_rad_s"]
            if hold and hold["policy_stopped"] and .30 <= distance <= .60 and nearest == self.scene["target_category"] and aligned and stationary:
                if dwell is None:
                    dwell = sim
                if (sim - dwell) / 1e9 >= CFG["stop_dwell_s"]:
                    self.outcome = "assisted_arrival" if interventions else "success"
                    break
            else:
                dwell = None
        wall_s = (time.monotonic_ns() - start_wall) / 1e9
        sim_s = (self.last_clock - self.started) / 1e9
        pct = lambda values: dict(p50=float(np.percentile(values, 50)), p95=float(np.percentile(values, 95)),
                                  p99=float(np.percentile(values, 99)), max=max(values)) if values else None
        return dict(source=self.source, outcome=self.outcome, path_m=path_length, frame_count=frames,
                    wall_s=wall_s, sim_s=sim_s, rtf=sim_s / wall_s, interventions=interventions,
                    collision=self.truth["collision"], intervention_reason=intervention_reason,
                    vla_control_mode=control_mode,
                    predictions=prediction_count, stale_predictions=stale,
                    cycles=cycles, missed_cycles=misses, inference_s=pct(stats), completed_receive_age_s=pct(ages),
                    goal_distance_m=distances(self.scene, self.truth)[0],
                    goal_yaw_error_deg=math.degrees(abs(wrap(self.truth["yaw"] - distances(self.scene, self.truth)[1]))),
                    nearest_target_category=distances(self.scene, self.truth)[2],
                    min_estimated_footprint_clearance_m=min_clearance if math.isfinite(min_clearance) else None,
                    stop_dwell_s=(sim - dwell) / 1e9 if dwell is not None else 0.,
                    sim_age_on_result_delivery_s=pct(sim_ages), sensor_counts=self.counts, final_truth=self.truth)

    def close(self):
        paused = False
        errors = {}
        self.closing = True
        try:
            (self.buffer / "STOP").touch()
        except OSError as exc:
            errors["volatile_stop_marker"] = str(exc)
        try:
            if self.released and self.processes and self.processes[0].poll() is None:
                check_graph(self.node, armed=True)
                self.publish([0., 0.], "shutdown_stop")
        except Exception as exc:
            errors["shutdown_command"] = str(exc)
        try:
            (self.directory / "STOP").touch()
            self.event("pause_requested", termination=self.outcome)
            self.lease("pause")
            if self.processes and self.processes[0].poll() is None:
                deadline = time.monotonic() + 2
                previous = None
                while time.monotonic() < deadline:
                    self.executor.spin_once(timeout_sec=.04)
                    status = read(self.buffer / "watchdog.json")
                    previous, paused = freeze_sample(previous, status, time.monotonic_ns(), self.last_clock,
                                                    initial_pause=not self.advance_started and not self.released)
                    if paused:
                        break
                self.event("pause_ack", frozen_clock=paused, watchdog=status, late_sensors=self.late_sensors,
                           pause_basis="advanced_clock" if self.advance_started else "startup_at_zero")
        except Exception as exc:
            errors["pause"] = str(exc)
        finally:
            if self.worker:
                try:
                    self.worker.close()
                except Exception as exc:
                    errors["worker_cleanup"] = str(exc)
            for process in reversed(self.processes):
                try:
                    stop_child(process)
                except Exception as exc:
                    errors[f"cleanup_{process.pid}"] = str(exc)
            children = {str(p.pid): p.poll() for p in self.processes}
            if self.worker:
                children[str(self.worker.process.pid)] = self.worker.process.poll()
            groups = {pid: process_group_gone(int(pid)) for pid in children}
            self.instance.update(child_returncodes=children, clock_freeze_confirmed=paused,
                                 cleanup_errors=errors, process_groups_gone=groups)
            atomic_json(self.directory / "instance.json", self.instance)
            self.event("process_cleanup", children=children, cleanup_errors=errors,
                       stop_status=instance_state(self.instance))
            try:
                self.executor.shutdown(timeout_sec=1)
                self.node.destroy_node()
            finally:
                self.rclpy.try_shutdown()
        return paused

    def persist_evidence(self):
        """Publish complete buffered logs and frames after simulator cleanup."""
        for name in ("watchdog.json", "truth.json", "collision.json", "lease", "supervisor_events.jsonl",
                     "actions.jsonl", "trajectory.jsonl", "sensor_samples.jsonl", "decisions.jsonl", "rgb"):
            source = self.buffer / name
            if not source.exists():
                continue
            staged = self.directory / f".{name}.from_buffer"
            if source.is_dir():
                shutil.copytree(source, staged)
            else:
                shutil.copy2(source, staged)
            staged.rename(self.directory / name)
        self.volatile.cleanup()


def main():
    cv2.setNumThreads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("world", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--source", choices=["probe", "teacher", "baseline", "student"], default="probe")
    parser.add_argument("--checkpoint", type=Path, default=BASELINE)
    parser.add_argument("--simulation-only", action="store_true")
    parser.add_argument("--safety-profile", choices=("swept", "legacy"), default="swept")
    parser.add_argument("--gui", action="store_true")
    parser.add_argument("--fault", choices=SAFETY_FAULTS)
    parser.add_argument("--startup-evidence", type=Path)
    parser.add_argument("--stop-marker", type=Path)
    args = parser.parse_args()
    netns = Path("/proc/self/ns/net").readlink().as_posix()
    if (set(name for _, name in socket.if_nameindex()) != {"lo"}
            or netns != os.environ.get("SMARTCAM_INDOOR_NETNS")
            or netns == os.environ.get("SMARTCAM_INDOOR_HOST_NETNS")):
        parser.error("a loopback-only network namespace is required")
    if args.source != "probe" and not args.simulation_only:
        parser.error("explicit --simulation-only is required to release the simulation guard")
    if args.fault and args.source != "probe":
        parser.error("fault exercise requires probe source with the publisher disabled")
    if args.source != "probe":
        if (not args.startup_evidence
                or args.startup_evidence.resolve() != args.directory.resolve().parent.parent / "startup_evidence.json"):
            parser.error("live heartbeat fault checks required before motion")
        evidence = read(args.startup_evidence)
        expected = set(SAFETY_FAULTS)
        if (not evidence or set(evidence["faults"]) != expected or not all(evidence["faults"].values())
                or evidence["audit_source_sha256"] != digest(ROOT / "src/audit.cc")
                or evidence["runtime_source_sha256"] != digest(__file__)
                or evidence.get("swept_source_sha256") != digest(ROOT / "src/swept_guard.py")
                or evidence.get("netns") != netns
                or evidence["boot_id"] != Path("/proc/sys/kernel/random/boot_id").read_text().strip()):
            parser.error("fault startup evidence is missing or stale")
    args.directory = args.directory.resolve()
    if args.stop_marker:
        args.stop_marker = args.stop_marker.resolve()
        if args.stop_marker != args.directory.parent.parent / "STOP_PIPELINE":
            parser.error("stop marker must belong to the episode's run")
    args.directory.mkdir(parents=True, exist_ok=False)
    instance = {"launch": "not_started", "supervisor_pid": os.getpid()}
    atomic_json(args.directory / "instance.json", instance)
    report = {"source": args.source, "world": str(args.world), "outcome": "blocked", "paused": None,
              "boot_id": Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
              "runtime_sha256": digest(__file__), "safety_profile": args.safety_profile}
    runtime = None

    def interrupted(*_):
        (args.directory / "STOP").touch()

    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    with open(ROOT / "build/episode.lock", "a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if os.environ.get("ROS_LOCALHOST_ONLY") != "1" or os.environ.get("GAZEBO_IP") != "127.0.0.1":
                raise RuntimeError("expected scripts/ros-env isolation")
            if not args.world.resolve().is_relative_to(ROOT / "worlds"):
                raise RuntimeError("expected a DoorNav-generated world")
            scene = read(args.world.parent / "scene.json")
            if digest(args.world) != scene["source_sha256"]["world"] or args.world.read_text() != world_xml(scene):
                raise RuntimeError("world_sha256_mismatch")
            if args.world.parent.name == "demo_easy_0":
                grid = Grid(scene["pieces"])
                door, path = scene["door"], scene["planner_waypoints"]
                nx, ny = door["normal"]
                obstacles = grid.pieces
                opening_clear = all(
                    distance_to_piece((door["center"][0] - ny * offset, door["center"][1] + nx * offset), part) > 0
                    for part in obstacles for offset in (-.59, 0., .59)
                )
                spawn_clear = grid.clear(scene["spawn"][:2])
                path_clear = len(path) > 1 and all(grid.segment(a, b) for a, b in zip(path, path[1:]))
                atomic_json(args.directory / "geometry_validation.json",
                            dict(opening_clear=opening_clear, spawn_clear=spawn_clear, footprint_path_clear=path_clear))
                if not (opening_clear and spawn_clear and path_clear):
                    raise RuntimeError("Easy collision geometry failed")
            domain, master, checks = select_environment()
            report.update(domain=domain, master=master, scene=args.world.parent.name,
                          difficulty=scene["difficulty"], reachable=scene["reachable"],
                          geometry_sha256=scene["geometry_sha256"], netns=netns,
                          task=scene["task"], target_category=scene["target_category"])
            atomic_json(args.directory / "isolation.json", checks)
            runtime = Runtime(args.directory, scene, args.source, args.checkpoint.resolve(), domain, master,
                              instance, args.stop_marker)
            runtime.safety_profile = args.safety_profile
            runtime.begin(args.world.resolve(), args.gui)
            if args.source != "probe":
                report.update(runtime.rollout())
            else:
                if args.fault:
                    report["fault"] = args.fault
                    report["watchdog_reason"] = runtime.exercise_watchdog(args.fault)
                runtime.outcome = report["outcome"] = "scene_probe_pass"
        except Exception as exc:
            report["error"] = f"{type(exc).__name__}: {exc}"
            if runtime:
                runtime.outcome = "runtime_fault"
                report.update(outcome=runtime.outcome)
                runtime.event("fault_detected", error=report["error"])
            raise
        finally:
            try:
                if runtime is not None:
                    try:
                        report["paused"] = runtime.close()
                    finally:
                        report["motion_released"] = runtime.released
                        try:
                            if runtime.recorder:
                                runtime.recorder.close()
                        except RuntimeError as exc:
                            report.update(outcome="runtime_fault", recorder_error=str(exc))
                            if "error" not in report:
                                report["error"] = str(exc)
                                raise
                        finally:
                            runtime.persist_evidence()
                            atomic_json(args.directory / "sensor_timing.json", runtime.sensor_evidence())
                else:
                    report["motion_released"] = False
            finally:
                report["stop_status"] = instance_state(instance)
                if "error" not in report and (report["paused"] is not True or report["stop_status"] != "STOP_CONFIRMED"):
                    reason = "Gazebo clock freeze was not confirmed" if report["paused"] is not True else "Gazebo child process exit was not confirmed"
                    report.update(outcome="runtime_fault", error=f"RuntimeError: {reason}")
                atomic_json(args.directory / "episode.json", report)
    if report["paused"] is not True:
        raise RuntimeError("Gazebo clock freeze was not confirmed")
    if report["stop_status"] != "STOP_CONFIRMED":
        raise RuntimeError("Gazebo child process exit was not confirmed")


if __name__ == "__main__":
    main()
