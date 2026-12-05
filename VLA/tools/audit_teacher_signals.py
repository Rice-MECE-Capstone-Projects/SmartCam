#!/usr/bin/python3
"""Cross-check admitted frames against recorded command and sensor streams."""
import argparse
from collections import Counter
import json
from pathlib import Path

from update_capstone_reports import RESULTS, json_lines, load

TTL = 500_000_000
SYNC = 150_000_000


def inspect(directory, expected):
    frames = json_lines(directory / "decisions.jsonl")
    scans = json_lines(directory / "sensor_samples.jsonl")
    actions = [row for row in json_lines(directory / "actions.jsonl") if row["source"] != "shutdown_stop"]
    errors = Counter()
    if len(frames) != len(scans) or len(frames) != len(actions) or len(frames) != expected:
        errors["stream_length"] += 1
    for i, (frame, sensor, action) in enumerate(zip(frames, scans, actions)):
        if (frame["frame_id"] != i or sensor["frame_id"] != i or action["source"] != "teacher"
                or frame["applied_action"] != action["action"] or frame["episode_id"] != action["session"]
                or frame["action_submit_sim_ns"] != action["sim_ns"]
                or frame["action_submit_mono_ns"] != action["monotonic_ns"]):
            errors["command_alignment"] += 1
        if (sensor["odom_stamp_ns"] != frame["odom_stamp_ns"] or sensor["odom_twist"] != frame["state"]
                or abs(frame["stamp_ns"] - sensor["odom_stamp_ns"]) > SYNC
                or sensor["truth"]["collision"] is not False):
            errors["sensor_alignment"] += 1
        if (not 0 <= action["sim_ns"] - sensor["scan_stamp_ns"] <= TTL
                or not 0 <= action["monotonic_ns"] - sensor["scan_receive_ns"] <= TTL):
            errors["scan_age"] += 1
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if Path(args.run).name != args.run or args.run.startswith("."):
        parser.error("invalid run ID")
    root = RESULTS / args.run
    admission = load(root / "teacher_admission.json")
    if admission is None:
        selected = load(root / "reused_episodes.json")["episodes"]
    else:
        selected = [row for row in admission["episodes"] if row["status"] == "PASS"]
    verified, rejected = Counter(), []
    for row in selected:
        errors = inspect(root / "teacher" / row["scene"], row["frames"])
        if errors:
            rejected.append(dict(scene=row["scene"], errors=dict(errors)))
        else:
            verified[f"{row['split']}_episodes"] += 1
            verified[f"{row['split']}_frames"] += row["frames"]
    result = dict(status="FAIL" if rejected else "PASS", run=args.run, verified=dict(verified), rejected=rejected)
    with args.output.open("x") as output:
        json.dump(result, output, indent=2)
        output.write("\n")
    print(json.dumps(result))
    return int(bool(rejected))


if __name__ == "__main__":
    raise SystemExit(main())
