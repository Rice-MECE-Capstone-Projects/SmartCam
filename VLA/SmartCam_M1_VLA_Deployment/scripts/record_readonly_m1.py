"""Collect verified M1 sensor data and record a disarmed workstation monitor."""
import argparse
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from queue import Empty, Queue
import select
import shutil
import signal
import statistics
import struct
import subprocess
import sys
from threading import Thread
import time
import zlib

import cv2
from nav_msgs.msg import Odometry
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import Image, Imu, LaserScan

KIT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(KIT), str(KIT / "deployment")]
from gateway import TTL_NS, fresh
from monitor import monitor
from indoor_contract import TASKS
from physical_adapter import Sample, header_ns, pair_rf2o, rgb_image, front_clearance, measured_state
from physical_diagnostics import planar_odometry
from physical_shadow_ros import append, clock_probe
from low_level.pose_pid_controller import Limits, PosePID
from low_level.state_estimator import State

WIRE = struct.Struct("!cI")
TYPES = {b"R": Image, b"L": LaserScan, b"I": Imu, b"O": Odometry}
FPS = 8
MAX_SENSOR_PACKET = 1_500_000
MAX_CLOCK_RTT_NS = 100_000_000
PROJECT = KIT.parent
ISOLATE = (PROJECT / "scripts/indoor-isolate")


def board_messages(stream, packets):
    try:
        while prefix := stream.read(WIRE.size):
            kind, length = WIRE.unpack(prefix)
            if kind not in {*TYPES, b"M", b"Z", b"G"} or not 0 < length <= MAX_SENSOR_PACKET:
                raise ValueError("invalid sensor stream framing")
            data = stream.read(length)
            if len(data) != length:
                raise ValueError("truncated sensor packet")
            packets.put((kind, data, time.monotonic_ns()))
    except (OSError, ValueError, struct.error) as error:
        packets.put((b"X", str(error), time.monotonic_ns()))
    finally:
        packets.put((None, None, time.monotonic_ns()))


def model_responses(stream, replies):
    for line in stream:
        try:
            replies.put(json.loads(line))
        except (ValueError, TypeError):
            replies.put(None)
            return
    replies.put(None)


def close_child(child, graceful=False):
    if child is None or child.poll() is not None:
        return
    if graceful:
        try:
            child.wait(timeout=4)
            return
        except subprocess.TimeoutExpired:
            pass
    child.terminate()
    try:
        child.wait(timeout=3)
    except subprocess.TimeoutExpired:
        child.kill()
        child.wait()


def write_status(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def video_writer(path):
    command = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-y", "-f", "rawvideo",
               "-pixel_format", "bgr24", "-video_size", "1180x720", "-framerate", str(FPS), "-i", "pipe:0",
               "-vf", "scale=1770:1080,pad=1920:1080:75:0:color=0x12171d,fps=30",
               "-c:v", "libx264", "-preset", "ultrafast", "-crf", "20", "-pix_fmt", "yuv420p",
               "-movflags", "+faststart", str(path)]
    return subprocess.Popen(command, stdin=subprocess.PIPE)


def summarize(root, stop_reason, duration, packets, rejected, frames, wire_bytes, decoded_camera):
    def jsonl(name):
        path = root / name
        return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []

    requests = jsonl("observations.jsonl")
    responses = jsonl("predictions.jsonl")
    measurements = [r for r in responses if r["inference"] is not None]
    latencies = [r["inference"]["inference_ms"] for r in measurements]
    assert all(r["verdict"]["applied_action"] == [0., 0.] and not r["verdict"]["executed"] for r in responses)
    actuations = len([r for r in responses if any(r["verdict"]["applied_action"])])
    write_status(root / "summary.json", dict(
        status="RECORDED_DISARMED" if responses else "INCOMPLETE",
        stop_reason=stop_reason, scenario="real sensor stream and isolated model diagnostic",
        formal_live_shadow_passed=False, physical_motion_ready=False, allow_closed_loop=False, watchdog_ms=500,
        capture_wall_s=duration, sensor_packets=dict(packets), rejected_samples=dict(rejected),
        model_submitted=len(requests), model_responses=len(responses), predictions=len(measurements),
        timely_predictions=sum(row["timely_candidate"] for row in responses),
        pid_previews=sum(bool(row["pid_preview"]) for row in responses), actual_applied_nonzero=actuations,
        gate_reasons=dict(Counter(row["verdict"].get("reason", row["verdict"]["status"]) for row in responses)),
        inference_median_ms=statistics.median(latencies) if latencies else None,
        inference_p95_ms=statistics.quantiles(latencies, n=20, method="inclusive")[18] if len(latencies)>1 else (
            latencies[0] if latencies else None),
        video_frames=frames, video_fps=FPS, camera_transport="verified SSH CDR, losslessly compressed when smaller",
        ssh_sensor_payload_bytes=sum(wire_bytes.values()), camera_wire_bytes=wire_bytes["R"] + wire_bytes["Z"],
        camera_original_cdr_bytes=decoded_camera))


def record(args):
    root = args.output.resolve()
    if shutil.disk_usage(root.parent).free < 20 * 1024**3:
        raise RuntimeError("disk_space_below_20_GiB")
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    (root / "rgb").mkdir()
    stopped = False

    def stopping(*_):
        nonlocal stopped
        stopped = True

    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, stopping)

    template = KIT / "deployment/readonly_board_capture.py"
    model_log = (root / "model.log").open("w")
    board_log = (root / "board.log").open("w")
    model = board = video = None
    begin = 0.
    frames = 0
    stop_reason = "startup_failure"
    rejected, totals, wire_bytes = Counter(), Counter(), Counter()
    decoded_camera = 0
    try:
        model = subprocess.Popen([str(ISOLATE), str(PROJECT / "scripts/model-env"),
                                  str(KIT / "deployment/recording_model.py"), str(args.checkpoint),
                                  str(root), args.target], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                 stderr=model_log, text=True, bufsize=1)
        warmup_deadline = time.monotonic() + 45
        while not select.select([model.stdout], [], [], .3)[0]:
            if stopped or model.poll() is not None or time.monotonic() >= warmup_deadline:
                raise RuntimeError("Model stopped before warm-up.")
        health = json.loads(model.stdout.readline())
        if not health["ready"] or health["watchdog_ms"] != 500:
            raise RuntimeError("Model warm-up or watchdog check failed.")
        write_status(root / "model_health.json", health)
        replies, packets = Queue(), Queue()
        Thread(target=model_responses, args=(model.stdout, replies), daemon=True).start()

        transport_arg = " --udp-only" if args.udp_only else ""
        if args.chair_grounding:
            transport_arg += " --chair-grounding"
        remote = ("source /opt/ros/humble/setup.bash && source "
                  "/home/ubuntu/third_party_ros2/third_party_ws/install/setup.bash && "
                  f"ROS_DOMAIN_ID={args.domain} ROS_LOCALHOST_ONLY=0 RMW_IMPLEMENTATION=rmw_fastrtps_cpp "
                  f"timeout {args.seconds+10} python3 -B - {args.seconds}{transport_arg}")
        ssh = ["ssh", "-F", "/dev/null", "-S", str(args.ssh_control), "-o", "ControlMaster=no",
               "-o", "BatchMode=yes", "-o", "ProxyCommand=false", f"pi@{args.robot}"]
        bound = clock_probe(args.ssh_control, args.robot)
        write_status(root / "sync.json", dict(experiment_id=args.experiment_id, utc_epoch_ns=time.time_ns(),
                     utc_iso=datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
                     local_monotonic_ns=time.monotonic_ns(), initial_ssh_clock_bound=vars(bound),
                     instruction=health["task"], robot_address=args.robot, ros_domain_id=args.domain,
                     sensor_dds_transport="udp_only" if args.udp_only else "default",
                     experiment_name="VLA + Visual Grounding + PID" if args.chair_grounding else "Live Read-only Recording",
                     grounding_detector="stock YOLOv5s" if args.chair_grounding else None,
                     external_camera_capture="not supplied", actuator_authority="DISARMED",
                     supervised=args.supervised))
        with template.open("rb") as source:
            board_user = ["-u", "ubuntu"] if args.chair_grounding else []
            board = subprocess.Popen(ssh + ["docker", "exec", "-i", *board_user, "MentorPi", "bash", "-c", "'" + remote + "'"],
                                     stdin=subprocess.PIPE if args.chair_grounding else source,
                                     stdout=subprocess.PIPE, stderr=board_log)
            if args.chair_grounding:
                board.stdin.write((KIT / "deployment/chair_grounding.py").read_bytes() + b"\n" + source.read())
                board.stdin.close()
        Thread(target=board_messages, args=(board.stdout, packets), daemon=True).start()
        video = video_writer(root / "monitor_source.mp4")
        sync = json.loads((root / "sync.json").read_text())
        next_frame = begin = time.monotonic()
        next_probe, last_submit = begin + 7, 0.
        calibrate = None
        feeds = {k: deque(maxlen=35) for k in TYPES}
        ultimo = None
        grounded = None
        request_seq = last_rgb = 0
        busy = over = False
        row_for_reply = None
        graph_unknown = True
        stop_reason = "capture_failure"

        with ThreadPoolExecutor(max_workers=1) as clocks:
            while not stopped and not over:
                try:
                    kind, raw, received = packets.get(timeout=.035)
                except Empty:
                    kind = b""
                if kind is None:
                    over = True
                elif kind == b"X":
                    raise RuntimeError(raw)
                elif kind == b"M":
                    graph = json.loads(raw)
                    graph_unknown = False
                    append(root / "motion_publishers.jsonl", dict(graph, observed_mono_ns=received))
                elif kind == b"G":
                    goal = json.loads(raw)
                    matched_rgb = next((s for s in reversed(feeds[b"R"]) if s.header_ns == goal["rgb_stamp_ns"]), None)
                    goal.update(received_mono_ns=received, allow_closed_loop=False, applied=[0., 0., 0.])
                    if (matched_rgb and bound and goal.get("base_xyz_m") and not goal["clipped"]
                            and goal["alternatives"] == 1 and feeds[b"O"] and feeds[b"I"]):
                        try:
                            stamp = time.monotonic_ns()
                            _, odom_pair, scan_pair = pair_rf2o(matched_rgb, feeds[b"O"], feeds[b"L"])
                            imu_pair = min(feeds[b"I"], key=lambda s: abs(s.header_ns - matched_rgb.header_ns))
                            if abs(imu_pair.header_ns - matched_rgb.header_ns) > 150_000_000:
                                raise ValueError("IMU and RGB time mismatch")
                            for sample in (matched_rgb, odom_pair, scan_pair, imu_pair):
                                fresh(bound.lower_capture(sample, stamp), stamp)
                            if scan_pair.value >= .60:
                                x,y,_ = goal["base_xyz_m"]
                                distance = math.hypot(x,y)
                                if x > 0 and distance > .60:
                                    factor = 1. - .60/distance
                                    odometry = odom_pair.planar_motion
                                    state = State(bound.lower_capture(odom_pair, stamp), odometry["pose_m_rad"],
                                                  (*odometry["body_velocity_si"][:2], imu_pair.value), "rf2o_imu")
                                    pid = PosePID(bounds=Limits(speed=.08, yaw_rate=.25))
                                    pid.set_goal((x*factor,y*factor,math.atan2(y,x)),
                                                 stamp-50_000_000, timeout=.50, relative_to=state.pose)
                                    goal.update(pid_reference_odom=list(pid.goal),
                                                pid_preview=list(pid.step(state, stamp)))
                        except ValueError as error:
                            goal["pid_unavailable"] = str(error)
                    append(root / "chair_grounding.jsonl", goal)
                    if matched_rgb is not None:
                        grounded = (matched_rgb, goal)
                elif kind in {*TYPES, b"Z"}:
                    wire_bytes[kind.decode()] += len(raw)
                    if kind == b"Z":
                        decoder = zlib.decompressobj()
                        raw = decoder.decompress(raw, MAX_SENSOR_PACKET + 1)
                        if not decoder.eof or decoder.unused_data or len(raw) > MAX_SENSOR_PACKET:
                            raise RuntimeError("Invalid compressed camera frame.")
                        kind = b"R"
                    if kind == b"R":
                        decoded_camera += len(raw)
                    totals[kind.decode()] += 1
                    msg = deserialize_message(raw, TYPES[kind])
                    try:
                        stamp = header_ns(msg.header.stamp)
                        if feeds[kind] and stamp <= feeds[kind][-1].header_ns:
                            raise ValueError("nonincreasing native timestamp")
                        pose = None
                        if kind == b"R":
                            if msg.header.frame_id != "ascamera_color_0":
                                raise ValueError("unexpected RGB frame")
                            value = rgb_image(msg)
                        elif kind == b"L":
                            if msg.header.frame_id != "lidar_frame":
                                raise ValueError("unexpected LiDAR frame")
                            value = front_clearance(msg, args.forward_deg)
                            raw_ranges = [float(x) if math.isfinite(x) else None for x in msg.ranges]
                            append(root / "lidar.jsonl", dict(stamp_ns=stamp, received_mono_ns=received,
                                   angle_min=msg.angle_min, angle_increment=msg.angle_increment,
                                   frame=msg.header.frame_id, clearance_m=value, ranges_m=raw_ranges))
                        elif kind == b"O":
                            pose, value = planar_odometry(msg), measured_state(msg)
                            append(root / "rf2o.jsonl", dict(stamp_ns=stamp, received_mono_ns=received, **pose))
                        else:
                            if msg.header.frame_id != "imu_link":
                                raise ValueError("unexpected IMU frame")
                            gyro = [float(getattr(msg.angular_velocity, a)) for a in "xyz"]
                            acceleration = [float(getattr(msg.linear_acceleration, a)) for a in "xyz"]
                            if not all(map(math.isfinite, gyro + acceleration)):
                                raise ValueError("nonfinite IMU data")
                            value = gyro[2]
                            append(root / "imu.jsonl", dict(stamp_ns=stamp, received_mono_ns=received,
                                   gyro_rad_s=gyro, acceleration_m_s2=acceleration, frame=msg.header.frame_id))
                        feeds[kind].append(Sample(stamp, received, msg.header.frame_id, value, pose))
                    except ValueError as error:
                        rejected[str(error)] += 1

                now = time.monotonic()
                if now >= next_probe and calibrate is None:
                    calibrate = clocks.submit(clock_probe, args.ssh_control, args.robot)
                if calibrate and calibrate.done():
                    try:
                        measured = calibrate.result()
                        rtt = measured.after_ns - measured.before_ns
                        bound = measured if 0 <= rtt <= MAX_CLOCK_RTT_NS else None
                        append(root / "clock.jsonl", dict(vars(measured), qualified=bound is not None,
                                                          round_trip_ms=rtt / 1e6))
                        if not bound:
                            rejected["SSH clock round trip above 100 ms"] += 1
                    except (ValueError, OSError, subprocess.SubprocessError):
                        bound = None
                        rejected["SSH clock refresh failed"] += 1
                        append(root / "clock.jsonl", {"qualified":False, "reason":"SSH probe failed"})
                    next_probe = now + (7 if bound else .8)
                    calibrate = None
                if not bound and feeds[b"R"] and feeds[b"R"][-1].header_ns > last_rgb:
                    append(root / "clock_unqualified_frames.jsonl",
                           {"camera_stamp_ns":feeds[b"R"][-1].header_ns, "reason":"SSH clock unqualified"})
                    last_rgb = feeds[b"R"][-1].header_ns
                if busy and not replies.empty():
                    response = replies.get()
                    if response is None:
                        raise RuntimeError("Isolated VLA stopped delivering results.")
                    append(root / "predictions.jsonl", response)
                    ultimo = (row_for_reply, response)
                    busy = False
                if busy and time.monotonic_ns() - row_for_reply["sent_mono_ns"] > TTL_NS:
                    raise RuntimeError("Model inference timed out; recording remains DISARMED.")
                if video.poll() is not None:
                    raise RuntimeError("Video encoder exited; recording is unavailable.")
                if not busy and bound and not graph_unknown and feeds[b"R"] and now - last_submit >= .25:
                    rgb = feeds[b"R"][-1]
                    if rgb.header_ns > last_rgb:
                        try:
                            matched = pair_rf2o(rgb, feeds[b"O"], feeds[b"L"])
                            stamp_now = time.monotonic_ns()
                            times = [bound.lower_capture(sample, stamp_now) for sample in matched]
                            for stamp in times:
                                fresh(stamp, stamp_now)
                            request_seq += 1
                            last_rgb, last_submit = rgb.header_ns, now
                            image = f"rgb/{request_seq:05d}.png"
                            thumbnail = cv2.resize(rgb.value, (320, 240), interpolation=cv2.INTER_AREA)
                            if not cv2.imwrite(str(root / image), cv2.cvtColor(thumbnail, cv2.COLOR_RGB2BGR)):
                                raise OSError("could not save model input")
                            row_for_reply = dict(seq=request_seq, image=image, sent_mono_ns=stamp_now,
                                lower_capture_ns=times, native_headers_ns=[m.header_ns for m in matched],
                                measured=matched[1].planar_motion, measured_state=matched[1].value,
                                clearance_m=matched[2].value)
                            append(root / "observations.jsonl", row_for_reply)
                            model.stdin.write(json.dumps(row_for_reply, allow_nan=False) + "\n")
                            model.stdin.flush()
                            busy = True
                        except ValueError as error:
                            rejected[str(error)] += 1

                if now >= next_frame:
                    frame_mono_ns = time.monotonic_ns()
                    frame_utc_ns = time.time_ns()
                    frame_utc = datetime.fromtimestamp(frame_utc_ns / 1e9, timezone.utc).isoformat(timespec="milliseconds")
                    rgb = feeds[b"R"][-1] if feeds[b"R"] else None
                    imu = feeds[b"I"][-1] if feeds[b"I"] else None
                    scan = feeds[b"L"][-1] if feeds[b"L"] else None
                    odom = feeds[b"O"][-1] if feeds[b"O"] else None
                    p, result = ultimo or ({}, {})
                    diag = result.get("inference") or {}
                    reference = result.get("pid_preview") or {}
                    def visible(sample):
                        return sample is not None and time.monotonic_ns() - sample.receipt_ns <= TTL_NS
                    if p and time.monotonic_ns() - min(p["lower_capture_ns"]) > TTL_NS:
                        diag, reference = {}, {}
                    pose = odom.planar_motion if visible(odom) else {}
                    frame = rgb.value if visible(rgb) else None
                    grounded_goal = None
                    if args.chair_grounding and grounded:
                        camera, grounded_goal = grounded
                        if time.monotonic_ns() - camera.receipt_ns <= 1_000_000_000:
                            frame = camera.value.copy()
                            box = grounded_goal.get("box")
                            color = (42, 227, 144)
                            if box:
                                x0,y0,x1,y1 = map(round, box)
                                cv2.rectangle(frame,(x0,y0),(x1,y1),color,2)
                                u,v = map(round, grounded_goal["center"])
                                cv2.drawMarker(frame,(u,v),color,cv2.MARKER_CROSS,16,2)
                            label = grounded_goal["status"]
                            if "distance_m" in grounded_goal:
                                label = (f"Chair {grounded_goal['distance_m']:.2f} m  "
                                         f"{grounded_goal['bearing_deg']:+.1f} deg  [{grounded_goal['direction_frame']}]")
                            cv2.rectangle(frame,(0,0),(frame.shape[1],32),(12,24,22),-1)
                            cv2.putText(frame,label,(8,22),cv2.FONT_HERSHEY_SIMPLEX,.58,color,2,cv2.LINE_AA)
                            rgb = camera
                        else:
                            grounded_goal = None
                    mode = ("Supervised M1 telemetry" if args.supervised else
                            "VLA + Visual Grounding + PID" if args.chair_grounding else "Live Read-only Recording")
                    canvas = monitor(frame,
                        dict(mode=mode, instruction=health["task"], applied=None if args.supervised else [0., 0.],
                             predicted=None if args.chair_grounding else diag.get("action"), latency_ms=diag.get("inference_ms"),
                             age_ms=result.get("age_on_completion_ms") if diag else None,
                             pid_reference=((grounded_goal or {}).get("pid_reference_odom")
                                            if args.chair_grounding else reference.get("reference_pose_m_rad")),
                             measured_pose=pose.get("pose_m_rad"), clearance_m=scan.value if visible(scan) else None,
                             rf2o="Independent scan matching" if visible(odom) else "Waiting",
                             imu=f"z gyro {imu.value:+.3f} rad/s" if visible(imu) else "Waiting",
                             safety=("Onsite controller / separate motion log" if args.supervised else
                                     "DISARMED / " + result.get("verdict", {}).get("reason", "read-only").replace("_", " ")),
                             connection="Authenticated SSH stream" if bound else "SSH clock unqualified",
                             elapsed=now - begin, recording="REC",
                             sync_marker=f"{sync['experiment_id']}  /  {frame_utc}"))
                    video.stdin.write(canvas.tobytes())
                    append(root / "video_sync.jsonl", dict(frame=frames, video_time_s=frames/FPS,
                           workstation_mono_ns=frame_mono_ns, utc_epoch_ns=frame_utc_ns,
                           prediction_seq=result.get("seq") if diag else None,
                           native_camera_ns=rgb.header_ns if visible(rgb) else None))
                    frames += 1
                    next_frame += 1/FPS
                    if not args.headless:
                        cv2.imshow("SmartCam M1 / live recording", canvas)
                        if cv2.waitKey(1) & 255 in (ord("q"), 27):
                            stopped = True
            if busy and not stopped:
                try:
                    response = replies.get(timeout=2)
                    if response is not None:
                        append(root / "predictions.jsonl", response)
                except Empty:
                    rejected["last model response missing"] += 1
        if stopped:
            stop_reason = "manual_stop"
        elif board.wait(timeout=3) != 0:
            stop_reason = "sensor_source_failed"
        else:
            stop_reason = "duration_complete"
        if stop_reason == "sensor_source_failed":
            raise RuntimeError("The robot-side read-only source stopped early.")
    finally:
        close_child(board, graceful=not stopped)
        if model and model.stdin and not model.stdin.closed:
            try:
                model.stdin.close()
            except BrokenPipeError:
                pass
        close_child(model, graceful=True)
        if video and video.stdin and not video.stdin.closed:
            try:
                video.stdin.close()
            except BrokenPipeError:
                pass
        close_child(video, graceful=True)
        if not args.headless:
            cv2.destroyAllWindows()
        model_log.close()
        board_log.close()
        summarize(root, stop_reason, time.monotonic()-begin if begin else 0., totals, rejected,
                  frames, wire_bytes, decoded_camera)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--ssh-control", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--experiment-id", required=True)
    parser.add_argument("--robot", required=True)
    parser.add_argument("--domain", required=True, type=int)
    parser.add_argument("--forward-deg", required=True, type=float)
    parser.add_argument("--seconds", type=int, default=75)
    parser.add_argument("--target", choices=TASKS, default="chair")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--udp-only", action="store_true", help="Use UDP DDS for the onboard read-only relay and RF2O")
    parser.add_argument("--chair-grounding", action="store_true")
    parser.add_argument("--supervised", action="store_true", help="Label the monitor for a separate onsite controller")
    args = parser.parse_args()
    if args.chair_grounding and args.target != "chair":
        parser.error("Chair grounding requires the chair instruction")
    if not 2 <= args.seconds <= 600 or not 0 <= args.domain <= 232 or not args.ssh_control.is_socket():
        parser.error("A valid duration, ROS domain and verified control socket are required.")
    record(args)


if __name__ == "__main__":
    main()
