"""Tail measured Gazebo telemetry or pace a replay without creating a ROS node."""
import argparse
import json
from pathlib import Path
import sys
import time

import cv2

KIT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KIT / "deployment"))
from monitor import monitor
from indoor_contract import TASKS


def rows(path):
    if path.is_file():
        with path.open() as source:
            for line in source:
                if line.endswith("\n"):
                    yield json.loads(line)


def show_episode(episode, mode, seconds, output, headless):
    start = time.monotonic()
    available = {}
    decisions = {}
    replay = mode == "Recorded Replay"
    cursor = 0
    canvas = None
    while time.monotonic()-start < seconds:
        if not replay or not decisions:
            available = {row["frame_id"]: row for row in rows(episode / "sensor_samples.jsonl")}
            decisions = {row["frame_id"]: row for row in rows(episode / "decisions.jsonl")
                         if row["frame_id"] in available and (episode / row["image"]).is_file()}
        frame_keys = sorted(decisions)
        index = min(cursor, len(frame_keys)-1) if replay else len(frame_keys)-1
        rgb = None
        data = dict(mode=mode, connection="Awaiting telemetry", rf2o="Gazebo measured odometry")
        if frame_keys:
            row = decisions[frame_keys[index]]
            sample = available[row["frame_id"]]
            rgb = cv2.imread(str(episode / row["image"]))
            rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB) if rgb is not None else None
            model = row.get("inference") or {}
            age = (model.get("completed_ns", row["action_submit_mono_ns"])-row["receive_ns"])/1e6
            connection = "Recorded simulation stream" if replay else (
                "Current Gazebo telemetry" if time.monotonic_ns()-row["action_submit_mono_ns"] < 500_000_000
                else "Gazebo log idle or archived")
            scan = [value for value in sample["ranges"] if value is not None and value > 0]
            data.update(instruction=row["task"], predicted=row["raw_action"], applied=row["applied_action"],
                        latency_ms=(model["completed_ns"]-model["started_ns"])/1e6 if model else None,
                        age_ms=max(0, age), clearance_m=min(scan) if scan else None,
                        gpu_mib=model["peak_gpu_bytes"]/2**20 if "peak_gpu_bytes" in model else None,
                        safety=row.get("rejection") or "No recorded rejection", connection=connection)
            cursor += 1
        canvas = monitor(rgb, data)
        if not headless:
            cv2.imshow("SmartCam / Telemetry", canvas)
            if cv2.waitKey(1) & 255 in (ord("q"), 27):
                break
        time.sleep(.25)
    if output is not None and (canvas is None or not cv2.imwrite(str(output), canvas)):
        raise OSError("Could not save monitor evidence")
    if not headless:
        cv2.destroyAllWindows()


def show_waiting(output, headless):
    label = "chair"
    labels = dict(zip(map(ord, "1234"), TASKS))
    try:
        while True:
            canvas = monitor(None, dict(mode="Physical Shadow", instruction=TASKS[label], elapsed=0.,
                                        recording="Idle", safety="DISARMED", connection="Robot identity pending",
                                        controls="1 Chair   2 Table   3 Sofa   4 Trash bin   Q Close"))
            if output is not None:
                if not cv2.imwrite(str(output), canvas):
                    raise OSError("Could not save monitor evidence")
                output = None
            if headless:
                return
            cv2.imshow("SmartCam M1 / Stationary Shadow readiness", canvas)
            key = cv2.waitKey(100) & 255
            if key in (ord("q"), 27):
                return
            if key in labels:
                label = labels[key]
    finally:
        if not headless:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--episode", type=Path)
    p.add_argument("--mode", choices=("Gazebo", "Recorded Replay", "Waiting for Robot"), required=True)
    p.add_argument("--seconds", type=float, default=30.)
    p.add_argument("--output", type=Path)
    p.add_argument("--headless", action="store_true")
    a = p.parse_args()
    if a.mode == "Waiting for Robot":
        show_waiting(a.output, a.headless)
    elif a.episode is not None:
        show_episode(a.episode, a.mode, a.seconds, a.output, a.headless)
    else:
        p.error("--episode is required for Gazebo and recorded replay")
