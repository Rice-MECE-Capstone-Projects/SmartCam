"""Replay frozen-model outputs from the read-only M1 recorder in Gazebo."""
from collections import Counter
import csv
import hashlib
import json
import math
import os
import signal
import subprocess
import time

import rclpy
from geometry_msgs.msg import TwistStamped

from low_level.mecanum_kinematics import vector
from low_level.pose_pid_controller import Limits, PosePID, ZERO
from low_level.sim_gate import guard
from low_level.state_estimator import TTL, wrap
from low_level.vla_reference_generator import VLAReference
from run_suite import Harness, NS, ns, world

BOUNDS = Limits(speed=.08, yaw_rate=.25)
TICK_NS = 25_000_000


def constrain(action):
    vx, yaw = vector(action, 2)
    if not 0 <= vx <= .15 or abs(yaw) > .60:
        raise ValueError("outside frozen model action contract")
    scale = max(1., vx / BOUNDS.speed, abs(yaw) / BOUNDS.yaw_rate)
    return (vx / scale, yaw / scale)


def recorded_events(recording):
    source = recording / "predictions.jsonl"
    observations = {
        row["seq"]: row for row in map(json.loads, (recording / "observations.jsonl").read_text().splitlines())
    }
    raw = source.read_bytes()
    rows = list(map(json.loads, raw.splitlines()))
    if not rows:
        raise ValueError("no recorded predictions")
    first = rows[0]["completed_mono_ns"]
    previous = (-1, -1)
    events = []
    for row in rows:
        sequence = row["seq"]
        offset = row["completed_mono_ns"] - first
        if sequence <= previous[0] or offset <= previous[1]:
            raise ValueError("recorded sequences and completion times must be strictly increasing")
        previous = sequence, offset
        observation = observations[sequence]
        age = row["completed_mono_ns"] - min(observation["lower_capture_ns"])
        inference = row.get("inference") or {}
        events.append((sequence, offset, age, inference.get("action"),
                       row["timely_candidate"], row["verdict"]["reason"]))
    return events, hashlib.sha256(raw).hexdigest()


def run_replay(recording, directory, plugin, method):
    events, source_sha = recorded_events(recording)
    directory.mkdir()
    sdf = directory / "room.world"
    sdf.write_text(world("forward_02", "nominal"))
    clock_config = directory / "gazebo-clock.yaml"
    clock_config.write_text("/gazebo:\n  ros__parameters:\n    publish_rate: 100.0\n")
    env = dict(os.environ, GAZEBO_PLUGIN_PATH=f"{plugin.parent}:/opt/ros/humble/lib",
               GAZEBO_MASTER_URI="http://127.0.0.1:11477", GAZEBO_IP="127.0.0.1")
    harness = Harness()
    log = (directory / "gazebo.log").open("w")
    server = subprocess.Popen(["gzserver", "--seed", "6973", "-s", "libgazebo_ros_init.so", str(sdf),
                               "--ros-args", "--params-file", str(clock_config)],
                              env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    references = VLAReference()
    pid = PosePID(bounds=BOUNDS)
    decisions = []
    trace = []
    try:
        startup = time.monotonic() + 24
        while (not harness.odom or not harness.scan or not harness.imu or not harness.contacts_frames
               or harness.endpoint() != ([(NS, "low_level_drive")], [])):
            rclpy.spin_once(harness.node, timeout_sec=.025)
            if time.monotonic() >= startup or server.poll() is not None:
                raise RuntimeError("isolated Gazebo drive or sensor unavailable")
        harness.pub = harness.node.create_publisher(
            TwistStamped, NS + "/drive", 1)
        start = harness.now + 250_000_000
        next_tick = start - 150_000_000
        wall_deadline = time.monotonic() + 120
        event_index = 0
        active_seq = None
        wall_expiry = 0
        reason = None
        stop_since = None
        previous_command = ZERO
        previous_tick = 0
        while time.monotonic() < wall_deadline and server.poll() is None:
            rclpy.spin_once(harness.node, timeout_sec=.01)
            now = harness.now
            wall = time.monotonic_ns()
            if harness.endpoint() != ([(NS, "low_level_drive")], [(NS, "experiment_driver")]):
                reason = "actuator_authority_conflict"
                break
            if previous_tick and wall - previous_tick >= TTL:
                reason = "control_clock_or_input_timeout"
                break
            if now < next_tick:
                continue
            next_tick = now + TICK_NS
            previous_tick = wall
            odom, scan_packet = harness.coherent("odom"), harness.coherent("scan")
            if odom is None or scan_packet is None:
                reason = "missing_coherent_feedback"
                break
            state = harness.measure(odom)
            scan, scan_receipt = scan_packet
            elapsed = now - start
            while event_index < len(events) and events[event_index][1] <= elapsed:
                seq, offset, age, raw, timely, original_gate = events[event_index]
                event_index += 1
                capture = start + offset - age
                references.cancel()
                pid.cancel()
                active_seq = None
                bounded = None
                status = "stale_or_untimely_recording"
                if timely and 0 <= now - capture < TTL:
                    try:
                        bounded = constrain(raw)
                        target = references.update(bounded, state.pose, capture, now, seq)
                        status = ("zero" if target is None else
                                  "projected" if tuple(raw) != bounded else "within_bounds")
                        if target is not None:
                            active_seq = seq
                            wall_expiry = wall + references.expiry - now
                            pid.set_goal(target[0], now - TICK_NS, timeout=.30, tolerance=(0., 0.))
                            pid.command = previous_command
                    except ValueError:
                        status = "invalid_raw_action"
                        references.cancel()
                        pid.cancel()
                decisions.append(dict(sequence=seq, t_s=elapsed / 1e9, raw=raw, constrained=bounded,
                                      original_gate=original_gate, simulated_age_ms=(now - capture) / 1e6,
                                      status=status))
            reference = references.active(now) if wall < wall_expiry else None
            goal, feedforward = reference if reference is not None else (state.pose, ZERO)
            if reference is None:
                references.cancel()
                pid.cancel()
                active_seq = None
            try:
                command = pid.step(state, now, feedforward=feedforward) if method == "PID" else feedforward
            except ValueError as exc:
                reason = str(exc)
                break
            particles = [(r * math.cos(scan.angle_min + i * scan.angle_increment),
                          r * math.sin(scan.angle_min + i * scan.angle_increment))
                         for i, r in enumerate(scan.ranges) if math.isfinite(r) and scan.range_min <= r <= scan.range_max]
            reason = guard(command, particles, now - ns(scan.header.stamp), wall - scan_receipt,
                           max(wall - odom[1], now - state.stamp, wall - harness.imu[1],
                               now - ns(harness.imu[0].header.stamp)))
            if harness.collisions:
                reason = "contact"
            if any(abs(v) > limit + 1e-12 for v, limit in
                   [(math.hypot(*command[:2]), BOUNDS.speed), (command[2], BOUNDS.yaw_rate)]):
                reason = "constrained_command_limit"
            if reason:
                break
            harness.apply(command)
            previous_command = command
            trace.append(dict(t_s=elapsed / 1e9, sequence=active_seq, x=state.pose[0], y=state.pose[1],
                              yaw=state.pose[2], vx=state.velocity[0], vy=state.velocity[1], omega=state.velocity[2],
                              goal_x=goal[0], goal_y=goal[1], goal_yaw=goal[2],
                              ref_vx=feedforward[0], ref_omega=feedforward[2],
                              cmd_vx=command[0], cmd_vy=command[1], cmd_omega=command[2]))
            if event_index == len(events) and reference is None:
                stopped = math.hypot(*state.velocity[:2]) <= .015 and abs(state.velocity[2]) <= .04
                stop_since = (stop_since if stop_since is not None else now) if stopped else None
                if stop_since is not None and now - stop_since >= 2_000_000_000:
                    break
        dwell = (harness.now - stop_since) / 1e9 if stop_since is not None else 0.
        reason = reason or (None if dwell >= 2 and len(events) == len(decisions) else "replay_incomplete")
    finally:
        if harness.pub is not None and harness.now:
            harness.apply(ZERO)
        if server.poll() is None:
            os.killpg(server.pid, signal.SIGINT)
            try:
                server.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(server.pid, signal.SIGKILL)
                server.wait()
        harness.node.destroy_node()
        log.close()
    (directory / "decisions.jsonl").write_text("".join(json.dumps(row) + "\n" for row in decisions))
    if trace:
        with (directory / "trajectory.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=trace[0])
            writer.writeheader()
            writer.writerows(trace)
    active = [row for row in trace if row["sequence"] is not None]
    endpoint = {row["sequence"]: row for row in active}.values()
    def rmse(errors):
        errors = list(errors)
        return math.sqrt(sum(error ** 2 for error in errors) / len(errors)) if errors else None

    summary = dict(method=method, scope="Recorded physical inference replay in isolated Gazebo",
                   reason=reason, input_sha256=source_sha, input_rows=len(events), processed=len(decisions),
                   recorded_gate_counts=Counter(d["original_gate"] for d in decisions),
                   replay_decisions=Counter(d["status"] for d in decisions),
                   max_replay_time_step_ms=max(
                       ((b["t_s"] - a["t_s"]) * 1000 for a, b in zip(trace, trace[1:])), default=None),
                   forward_limit_m_s=BOUNDS.speed, yaw_limit_rad_s=BOUNDS.yaw_rate, watchdog_ms=TTL // 1_000_000,
                   peak_command_planar_m_s=max((math.hypot(r["cmd_vx"], r["cmd_vy"]) for r in trace), default=0),
                   peak_command_yaw_rad_s=max((abs(r["cmd_omega"]) for r in trace), default=0),
                   yaw_tracking_rmse_rad_s=rmse(r["omega"] - r["ref_omega"] for r in active),
                   forward_tracking_rmse_m_s=rmse(r["vx"] - r["ref_vx"] for r in active),
                   slot_end_yaw_rmse_deg=rmse(math.degrees(wrap(r["yaw"] - r["goal_yaw"])) for r in endpoint),
                   slot_end_position_rmse_m=rmse(math.hypot(r["x"] - r["goal_x"], r["y"] - r["goal_y"]) for r in endpoint),
                   simulated_stop_dwell_s=dwell, non_ground_contacts=harness.collisions,
                   allow_closed_loop=False, physical_motion="DISARMED", accepted=reason is None)
    (directory / "result.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary), flush=True)
    return summary["accepted"]
