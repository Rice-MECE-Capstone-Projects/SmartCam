"""Exercise the deployed CUDA socket with recorded Gazebo RGB, odometry and scan."""

import argparse
import base64
from collections import Counter
import json
import math
from pathlib import Path
import socket
import statistics
import sys
import time

import cv2

KIT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KIT / "deployment"))
from gateway import FRAME, TTL_NS, UNITS
from indoor_contract import REPLAY, TASKS


def read_lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def request(socket_path, data, *, terminate=True):
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
        client.settimeout(12)
        client.connect(str(socket_path))
        client.sendall(json.dumps(data, separators=(",", ":"), allow_nan=False).encode()
                       + (b"\n" if terminate else b""))
        with client.makefile("rb") as stream:
            return json.loads(stream.readline())


def frames(episode):
    report = json.loads((episode / "episode.json").read_text())
    if not report["motion_released"] or report["stop_status"] != "STOP_CONFIRMED":
        raise ValueError("Replay must use a measured, completed Gazebo episode")
    out = []
    for decision, sensor in zip(read_lines(episode / "decisions.jsonl"),
                                read_lines(episode / "sensor_samples.jsonl"), strict=True):
        if decision["state"] != sensor["odom_twist"] or sensor["frame_id"] != decision["frame_id"]:
            raise ValueError("The model state must match measured Gazebo odometry")
        image = cv2.imread(str(episode / decision["image"]))
        if image is None or image.shape != (240, 320, 3):
            raise ValueError("Archived Gazebo RGB is missing or incompatible")
        pixels = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        ranges = [r for index, r in enumerate(sensor["ranges"]) if r is not None
                  and math.isfinite(r) and r > 0
                  and abs(math.remainder(sensor["angle_min"] + index * sensor["angle_increment"],
                                          math.tau)) <= math.pi / 6]
        if not ranges:
            raise ValueError("Archived Gazebo scan lacks valid forward coverage")
        out.append((base64.b64encode(pixels.tobytes()).decode(), decision["state"], min(ranges), decision["stamp_ns"]))
    if not out:
        raise ValueError("No recorded model frames")
    return out


def payload(health, frame, task, seq, stamp):
    pixels, state, clearance, _ = frame
    return {"operation": "observe", "observation": {
        "protocol": "doornav_observation.v1", "input_scope": REPLAY,
        "session": health["session"], "clock_domain": health["clock_domain"], "seq": seq,
        "task": task, "estop": False, "allow_closed_loop": False,
        "rgb": {"capture_ns": stamp, "encoding": "rgb8", "shape": [240, 320, 3], "raw_base64": pixels},
        "odom": {"capture_ns": stamp, "units": UNITS, "frame": FRAME, "measured_state": state},
        "scan": {"capture_ns": stamp, "front_obstacle_m": clearance},
    }}


def inhibited(reply):
    if (reply.get("allow_closed_loop") is not False or reply.get("executed") is not False
            or reply.get("applied_action") != [0., 0.]):
        raise ValueError("Shadow applied-action invariant failed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episode", required=True, type=Path)
    parser.add_argument("--socket", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seconds", default=60., type=float)
    args = parser.parse_args()
    health = request(args.socket, {"operation": "health"})
    if health.get("input_scope") != REPLAY or health.get("freshness_ns") != TTL_NS:
        raise ValueError("A separately scoped replay service is required")
    image_stream = frames(args.episode)
    args.output.mkdir(exist_ok=False, parents=True)
    tests = {}
    cold = request(args.socket, payload(health, image_stream[0], TASKS["chair"], 1, time.monotonic_ns()))
    inhibited(cold)
    tests["cold_request"] = cold
    for fault in ("stale", "missing_state", "foreign_scope", "release_attempt"):
        item = payload(health, image_stream[0], TASKS["chair"], 2, time.monotonic_ns())
        if fault == "stale":
            item = payload(health, image_stream[0], TASKS["chair"], 2, time.monotonic_ns() - TTL_NS - 1)
        elif fault == "missing_state":
            del item["observation"]["odom"]
        elif fault == "foreign_scope":
            item["observation"]["input_scope"] = "physical_live"
        elif fault == "release_attempt":
            item["observation"]["allow_closed_loop"] = True
        result = request(args.socket, item)
        inhibited(result)
        expected = {"stale": "stale_or_future_capture", "missing_state": "missing_sensor",
                    "foreign_scope": "input_scope_mismatch", "release_attempt": "observation_release_forbidden"}
        if result.get("reason") != expected[fault] or "diagnostic_prediction" in result:
            raise ValueError(f"Unexpected safety result for {fault}: {result}")
        tests[fault] = result
    partial = request(args.socket, {"operation": "health"}, terminate=False)
    inhibited(partial)
    if partial.get("status") != "REJECTED":
        raise ValueError("Incomplete message was accepted")
    tests["communication_timeout"] = partial
    stats, reasons, tasks = [], Counter(), Counter()
    seq = 2
    start = next_tick = time.monotonic()
    with (args.output / "inferences.jsonl").open("x") as log:
        while time.monotonic() - start < args.seconds:
            time.sleep(max(0., next_tick - time.monotonic()))
            if time.monotonic() - start >= args.seconds:
                break
            frame = image_stream[(seq-2) % len(image_stream)]
            task = tuple(TASKS.values())[((seq-2) // 20) % 4]
            beginning = time.monotonic_ns()
            result = request(args.socket, payload(health, frame, task, seq, beginning))
            elapsed = (time.monotonic_ns()-beginning)/1e6
            inhibited(result)
            reasons[result.get("reason", result["status"])] += 1
            if "diagnostic_prediction" in result and "candidate" in result:
                stats.append(elapsed)
                tasks[task] += 1
            log.write(json.dumps(dict(seq=seq, task=task, measured_state=frame[1],
                                       original_gazebo_stamp_ns=frame[3], replay_round_trip_ms=elapsed,
                                       result=result), allow_nan=False) + "\n")
            next_tick = max(next_tick + .25, time.monotonic())
            seq += 1
    duration = time.monotonic() - start
    if len(tasks) != 4 or not stats:
        raise ValueError("Incomplete all-task measured replay")
    points = statistics.quantiles(stats, n=100, method="inclusive")
    summary = dict(input_scope=REPLAY, measured_wall_seconds=duration, archived_episode=str(args.episode),
                   requests=seq-2, timely_predictions=len(stats), prediction_hz=len(stats)/duration,
                   round_trip_ms={"p50": points[49], "p95": points[94], "p99": points[98]},
                   test_verdicts=tests, reason_counts=reasons, timely_by_task=tasks,
                   nonzero_applied_actions=0, physical_shadow_verified=False)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
