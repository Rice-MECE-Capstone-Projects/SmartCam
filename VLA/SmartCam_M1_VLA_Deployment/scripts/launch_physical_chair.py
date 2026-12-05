#!/usr/bin/python3
"""Run one measured SmolVLA/PID motion pulse after onsite phone authorization."""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from onsite_phone_sync import (CHAIR_LAUNCH, CHAIR_OWNER, KIT, SUPERVISED_VIDEO,
                               active_recording, approved_entry, interactive_entry, read_json, write_json)

WATCHDOG_NS = 500_000_000
INSTRUCTION = "Move to the chair."


def require(condition, explanation):
    if not condition:
        raise ValueError(explanation)


def authorize(args):
    directory = args.result_file.parent
    session = read_json(directory / "phone-sync.json")
    checks = read_json(directory / "sync-preflight.json")
    approved = checks.get("approved_launch") or {}
    if session.get("operator_approval") is not None:
        require(session["operator_approval"] == checks.get("operator_approval")
                and interactive_entry(session["operator_approval"]) == approved,
                "The interactive stop and launcher approval does not match this run")
    require(session.get("state") == "RUNNING" and session.get("experiment") == "chair"
            and session.get("experiment_id") == args.experiment_id
            and session.get("recording") == str(args.recording_dir)
            and session.get("phone_confirmed_utc") and session.get("motion_authorized_by")
            and session.get("approved_launch") == approved
            and checks.get("blockers") == [] and checks.get("motion_owner") == CHAIR_OWNER
            and approved.get("path") == str(CHAIR_LAUNCH)
            and approved_entry({"physical_launch": str(CHAIR_LAUNCH)}, approved.get("sha256")) == approved,
            "Missing matching onsite authorization for this launcher and recording")
    active_recording(args.recording_dir, args.experiment_id)
    sync = read_json(args.recording_dir / "sync.json")
    require(sync.get("instruction") == INSTRUCTION and sync.get("supervised") is True,
            "Start the synchronized supervised Chair recording first")
    return sync, checks["graph"]["snapshots"][-1]


def configure_dds(sync, directory):
    transport = KIT / "scripts/m1_transport.sh"
    fallback = KIT / "configs/authorized_robot.json"
    route = json.loads(subprocess.check_output([
        "bash", "-ec", 'source "$1"; p="${XDG_CONFIG_HOME:-$HOME/.config}/smartcam-m1/robot.json"; '
        's=$(readlink -f "${XDG_RUNTIME_DIR:-/run/user/$(id -u)}/smartcam-m1/verified-control"); '
        'if [[ -f "${s%/*}/config/smartcam-m1/robot.json" ]]; then p="${s%/*}/config/smartcam-m1/robot.json"; fi; '
        '[[ -f "$p" ]] || p="$2"; read_robot_profile "$p"; '
        'test "$robot" = "$3"; verify_robot_route', "smartcam", str(transport), str(fallback),
        sync["robot_address"],
    ], text=True, timeout=5))
    profile = directory / "controller-dds.xml"
    template = (KIT / "configs/physical_dds.xml.in").read_text()
    profile.write_text(template.replace("@VERIFIED_LOCAL_IP@", route["prefsrc"]))
    for setting in ("ROS_DISCOVERY_SERVER", "ROS_SUPER_CLIENT", "FASTDDS_DEFAULT_PROFILES_FILE",
                    "CYCLONEDDS_URI"):
        os.environ.pop(setting, None)
    domain = sync["ros_domain_id"]
    require(type(domain) is int and 0 <= domain <= 232, "Invalid recorder ROS domain")
    os.environ.update(ROS_DOMAIN_ID=str(domain), ROS_LOCALHOST_ONLY="0",
                      RMW_IMPLEMENTATION="rmw_fastrtps_cpp", SKIP_DEFAULT_XML="1",
                      FASTRTPS_DEFAULT_PROFILES_FILE=str(profile))


def tail_rows(path, size=65536):
    try:
        with path.open("rb") as stream:
            start = max(0, stream.seek(0, os.SEEK_END) - size)
            stream.seek(start)
            if start:
                stream.readline()
            data = stream.read()
    except FileNotFoundError:
        return []
    return [json.loads(line) for line in data.split(b"\n")[:-1]]


def clock_bound(root, sync):
    from physical_adapter import ClockBound

    rows = tail_rows(root / "clock.jsonl", 4096)
    if rows and rows[-1].get("qualified") is not True:
        return None
    bracket = rows[-1] if rows else sync["initial_ssh_clock_bound"]
    return ClockBound(bracket["remote_ns"], bracket["before_ns"], bracket["after_ns"])


def qualified_capture(row, bound, now_ns):
    from physical_adapter import Sample

    if bound is None:
        return None
    try:
        stamp = bound.lower_capture(Sample(row["stamp_ns"], row["received_mono_ns"], "", None), now_ns)
    except ValueError:
        return None
    return stamp if 0 <= now_ns - stamp < WATCHDOG_NS else None


def recording_alive(root, now_ns):
    frames = tail_rows(root / "video_sync.jsonl", 2048)
    return bool(frames and not (root / "summary.json").exists()
                and 0 <= now_ns - frames[-1]["workstation_mono_ns"] < WATCHDOG_NS)


def latest_command(root, after_ns, adapter_type):
    predictions = tail_rows(root / "predictions.jsonl")
    observations = {row["seq"]: row for row in tail_rows(root / "observations.jsonl")}
    for prediction in reversed(predictions):
        candidate = prediction["verdict"].get("candidate")
        observation = observations.get(prediction["seq"])
        if (candidate and observation and after_ns <= prediction["completed_mono_ns"]
                and prediction["timely_candidate"]):
            adapter = adapter_type(candidate["session"], candidate["clock_domain"])
            now_ns = time.monotonic_ns()
            # The on-site authorization includes the supervisor's release of the independent stop.
            plan = adapter.plan(candidate, observation, now_ns, estop=False)
            return candidate, observation, plan
    return None


def write_csv(path, header, rows):
    with path.open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def measure_stop(root, sync, baseline, command, sent_ns, zero_ns):
    scans = set()
    seen = set()
    trace = []
    motion = False
    dwell_start = last_receipt = None
    deadline = time.monotonic() + 4
    x0, y0, yaw0 = baseline
    while time.monotonic() < deadline:
        now_ns = time.monotonic_ns()
        bound = clock_bound(root, sync)
        scans.update(row["stamp_ns"] for row in tail_rows(root / "lidar.jsonl", 524288))
        for sample in tail_rows(root / "rf2o.jsonl"):
            stamp = sample["stamp_ns"]
            if stamp in seen or stamp not in scans:
                continue
            capture = qualified_capture(sample, bound, now_ns)
            if capture is None or capture < sent_ns:
                continue
            seen.add(stamp)
            x, y, yaw = sample["pose_m_rad"]
            vx, vy, omega = sample["body_velocity_si"]
            trace.append((stamp, capture, sample["received_mono_ns"], x, y, yaw, vx, vy, omega))
            along = (x-x0) * math.cos(yaw0) + (y-y0) * math.sin(yaw0)
            heading = math.remainder(yaw-yaw0, math.tau)
            motion |= ((command.linear.x > 0 and along >= .005)
                       or (abs(heading) >= math.radians(1) and heading * command.angular.z > 0))
            if capture < zero_ns or math.hypot(vx, vy) > .015 or abs(omega) > .04:
                dwell_start = None
            elif dwell_start is None or capture - last_receipt >= WATCHDOG_NS:
                dwell_start = capture
            elif capture - dwell_start >= 2_000_000_000:
                return trace, motion, True
            last_receipt = capture
        time.sleep(.04)
    return trace, motion, False


def run_pulse(args, sync, graph, interrupted, result):
    import rclpy
    from geometry_msgs.msg import Twist
    from rclpy.duration import Duration
    from rclpy.signals import SignalHandlerOptions

    sys.path[:0] = [str(KIT / "deployment"), str(KIT)]
    from hiwonder_chassis import COMMAND_TOPIC, ChairChassisAdapter
    from motion_ownership_audit import MOTOR_TOPIC, VELOCITY_TOPICS, audit, endpoints

    rclpy.init(args=[], signal_handler_options=SignalHandlerOptions.NO)
    node = rclpy.create_node(CHAIR_OWNER[1:], enable_rosout=False, start_parameter_services=False)
    publisher = None
    sent_ns = zero_ns = 0
    zero_sent = False
    log = None
    root = args.recording_dir

    def owns_motion():
        observed = {topic: dict(publishers=endpoints(node.get_publishers_info_by_topic(topic)),
                                subscribers=endpoints(node.get_subscriptions_info_by_topic(topic)))
                    for topic in (*VELOCITY_TOPICS, MOTOR_TOPIC)}
        return (not audit(observed, CHAIR_OWNER, COMMAND_TOPIC)
                and observed[COMMAND_TOPIC]["subscribers"] == graph[COMMAND_TOPIC]["subscribers"]
                and len(observed[COMMAND_TOPIC]["subscribers"]) == 1
                and observed[MOTOR_TOPIC] == graph[MOTOR_TOPIC]
                and publisher.get_subscription_count() == 1)

    def live_clearance(now_ns):
        rows = tail_rows(root / "lidar.jsonl", 32768)
        return bool(rows and rows[-1]["clearance_m"] >= .60
                    and qualified_capture(rows[-1], clock_bound(root, sync), now_ns) is not None)

    try:
        publisher = node.create_publisher(Twist, COMMAND_TOPIC, 1)
        discover_until = time.monotonic() + 5
        while not interrupted() and not owns_motion() and time.monotonic() < discover_until:
            rclpy.spin_once(node, timeout_sec=.03)
        require(not interrupted() and owns_motion(), "The pinned stock controller is not the exclusive DDS peer")
        after_ns = time.monotonic_ns()
        while not interrupted() and time.monotonic_ns() - after_ns < 2_000_000_000:
            selection = latest_command(root, after_ns, ChairChassisAdapter)
            if selection is not None and selection[2].reason == "bounded_reference":
                break
            rclpy.spin_once(node, timeout_sec=.015)
        else:
            raise ValueError("No fresh in-limit SmolVLA reference became available before motion")
        candidate, observation, plan = selection
        require(owns_motion() and not interrupted(), "Motion ownership or authorization lost before pulse")
        now_ns = time.monotonic_ns()
        require(recording_alive(root, now_ns) and live_clearance(now_ns), "Live recording or clearance lost")
        sent_ns = time.monotonic_ns()
        command = plan.twist_at(sent_ns, estop=False)
        if not (command.linear.x or command.angular.z):
            sent_ns = 0
            raise ValueError("Selected PID command was zero or expired before dispatch")
        publisher.publish(command)
        log = (candidate, plan, sent_ns, command)
        result["command_sent"] = True
        result["reason"] = "reference_expired"
        while not interrupted() and time.monotonic_ns() < plan.expires_ns:
            now_ns = time.monotonic_ns()
            if not owns_motion() or not recording_alive(root, now_ns) or not live_clearance(now_ns):
                result["reason"] = "ownership_recording_or_clearance_lost"
                break
            rclpy.spin_once(node, timeout_sec=.01)
        if interrupted():
            result["reason"] = "operator_interrupt"
    except (ValueError, OSError, RuntimeError) as error:
        result["reason"] = str(error)
    finally:
        try:
            if sent_ns and publisher is not None:
                zero_ns = time.monotonic_ns()
                publisher.publish(Twist())
                zero_sent = True
                result["zero_acknowledged"] = publisher.wait_for_all_acked(Duration(seconds=.15))
        except (ValueError, OSError, RuntimeError) as error:
            result["zero_dispatch_error"] = str(error)
        finally:
            node.destroy_node()
            rclpy.shutdown()

    if log is not None:
        candidate, plan, sent_ns, command = log
        control = root / "physical_pid_control.csv"
        rows = [(sent_ns, candidate["seq"], *candidate["action"], *plan.reference_pose_m_rad,
                 *plan.pid_body_velocity_si, command.linear.x, command.linear.y, command.angular.z)]
        if zero_sent:
            rows.append((zero_ns, candidate["seq"], *candidate["action"], *plan.reference_pose_m_rad, *(0.,) * 6))
        write_csv(control, ("monotonic_ns", "seq", "vla_vx", "vla_omega", "reference_x", "reference_y", "reference_yaw",
                            "pid_vx", "pid_vy", "pid_omega", "published_vx", "published_vy", "published_omega"), rows)
        result["pid_control_csv"] = str(control)
        trace, motion, stopped = measure_stop(root, sync, observation["measured"]["pose_m_rad"], command, sent_ns, zero_ns)
        trajectory = root / "physical_trajectory.csv"
        write_csv(trajectory, ("native_stamp_ns", "capture_mono_ns", "receipt_mono_ns", "x", "y", "yaw", "vx", "vy", "omega"),
                  trace)
        result.update(trajectory_csv=str(trajectory), motion_started=motion, stop_confirmed=stopped)


def main():
    if os.environ.get("ROS_DISTRO") != "humble":
        os.execv("/bin/bash", ["bash", "-ec", 'source /opt/ros/humble/setup.bash; exec /usr/bin/python3 -B "$@"',
                               "smartcam", str(CHAIR_LAUNCH), *sys.argv[1:]])
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-id", required=True)
    parser.add_argument("--recording-dir", type=lambda value: Path(value).resolve(), required=True)
    parser.add_argument("--result-file", type=lambda value: Path(value).resolve(), required=True)
    args = parser.parse_args()
    try:
        sync, graph = authorize(args)
        with args.result_file.open("x"):
            pass
    except (ValueError, OSError, subprocess.SubprocessError) as error:
        print(str(error), file=sys.stderr)
        return 2

    interrupted = False

    def stop(*_):
        nonlocal interrupted
        interrupted = True

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    result = dict(experiment_id=args.experiment_id, scope="single supervised SmolVLA motion pulse",
                  physical_motion="DISARMED", allow_closed_loop=False, motion_started=False,
                  command_sent=False, stop_confirmed=False, workstation_video=SUPERVISED_VIDEO)
    try:
        configure_dds(sync, args.result_file.parent)
        run_pulse(args, sync, graph, lambda: interrupted, result)
    except (ValueError, OSError, subprocess.SubprocessError, RuntimeError) as error:
        result["reason"] = str(error)
    finally:
        write_json(args.result_file, result)
        write_json(args.recording_dir / "physical-demo-result.json", result)
    return 0 if result["motion_started"] and result["stop_confirmed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
