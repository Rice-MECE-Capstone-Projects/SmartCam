"""Summarize measured pose trials and stationary Shadow captures."""
import argparse
import csv
from itertools import groupby
import json
import math
from pathlib import Path
from statistics import mean


WATCHDOG_S = .5
WATCHDOG_NS = 500_000_000
STATIONARY_POSITION_M = .05
STATIONARY_HEADING_RAD = math.radians(5.)
TRACKING_COLUMNS = ("t_s", "x", "y", "yaw", "vx", "vy", "omega", "goal_x", "goal_y", "goal_yaw",
                    "ref_vx", "ref_vy", "ref_omega")


def rms(values):
    return math.sqrt(mean(value ** 2 for value in values))


def tracking(path, xy_tolerance, yaw_tolerance, dwell):
    with path.open(newline="") as source:
        rows = [dict({key: float(row[key]) for key in TRACKING_COLUMNS}, phase=row.get("phase", "0"))
                for row in csv.DictReader(source)]
    if len(rows) < 2 or any(not math.isfinite(row[key]) for row in rows for key in TRACKING_COLUMNS):
        raise ValueError("At least two finite measurements are required")
    times = [row["t_s"] for row in rows]
    gaps = [round(b - a, 9) for a, b in zip(times, times[1:])]
    if min(gaps) <= 0:
        raise ValueError("Measurement timestamps must strictly increase")
    phases = []
    for phase, samples in groupby(rows, key=lambda row: row["phase"]):
        segment = list(samples)
        start, end = segment[0], segment[-1]
        dx, dy = end["goal_x"] - start["x"], end["goal_y"] - start["y"]
        length = math.hypot(dx, dy)
        positions = [math.hypot(row["x"] - row["goal_x"], row["y"] - row["goal_y"]) for row in segment]
        headings = [abs(math.remainder(row["goal_yaw"] - row["yaw"], math.tau)) for row in segment]
        travel = [((row["x"] - start["x"]) * dx + (row["y"] - start["y"]) * dy) / length
                  for row in segment] if length else []
        cross_track = [((row["y"] - start["y"]) * dx - (row["x"] - start["x"]) * dy) / length
                       for row in segment] if length else []
        stopped_since = None
        previous = start["t_s"]
        for row, xy, yaw in zip(segment, positions, headings, strict=True):
            if round(row["t_s"] - previous, 9) > WATCHDOG_S:
                stopped_since = None
            still = math.hypot(row["vx"], row["vy"]) <= .015 and abs(row["omega"]) <= .04
            if xy <= xy_tolerance and yaw <= yaw_tolerance and still:
                if stopped_since is None:
                    stopped_since = row["t_s"]
            else:
                stopped_since = None
            previous = row["t_s"]
        stopped_s = round(end["t_s"] - stopped_since, 9) if stopped_since is not None else 0.
        phases.append(dict(phase=phase, samples=len(segment), final_position_error_m=positions[-1],
                           final_heading_error_deg=math.degrees(headings[-1]), position_error_rmse_m=rms(positions),
                           heading_error_rmse_deg=math.degrees(rms(headings)),
                           projection_overshoot_m=max(0., max(travel) - length) if travel else None,
                           cross_track_rmse_m=rms(cross_track) if cross_track else None,
                           stop_dwell_s=stopped_s,
                           settling_time_s=round(stopped_since - start["t_s"], 9) if stopped_s >= dwell else None))
    return dict(measurement_samples=len(rows), maximum_data_gap_s=max(gaps),
                gaps_exceeding_watchdog=sum(gap > WATCHDOG_S for gap in gaps), phases=phases,
                speed_tracking_rmse_m_s=rms(math.hypot(row["vx"] - row["ref_vx"], row["vy"] - row["ref_vy"])
                                            for row in rows),
                yaw_rate_tracking_rmse_rad_s=rms(row["omega"] - row["ref_omega"] for row in rows))


def jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()] if path.is_file() else []


def pose_windows(poses):
    windows = []
    for pose in poses:
        stamp = pose["odom_stamp_ns"]
        if (pose["scan_stamp_ns"] != stamp or pose["state_source"] != "rf2o_scan_matching"
                or not 0 <= pose["age_ms"] <= WATCHDOG_NS / 1e6):
            return []
        if windows and stamp <= windows[-1][1]:
            return []
        if windows and stamp - windows[-1][1] <= WATCHDOG_NS:
            windows[-1][1] = stamp
        else:
            windows.append([stamp, stamp])
    return windows


def has_zero_output(event):
    result = event["result"]
    return (result["allow_closed_loop"] is False and result["executed"] is False
            and result["applied_action"] == [0., 0.])


def shared_shadow_span(windows, timely):
    span = 0.
    for first, last in windows:
        start = previous = None
        saw_pid = False
        for event in timely:
            stamp = event["native_headers_ns"][1]
            if not first <= stamp <= last:
                continue
            response = event["response_ns"]
            if previous is None or not 0 < response - previous <= WATCHDOG_NS:
                start, saw_pid = stamp, False
            previous = response
            saw_pid = saw_pid or bool(event["result"].get("pid_preview"))
            if saw_pid:
                span = max(span, (stamp - start) / 1e9)
    return span


def shadow(path):
    observer = path / "observer"
    summary = json.loads((observer / "capture_summary.json").read_text())
    audit = json.loads((path / "sensor_audit.json").read_text())
    timing_path = observer / "inference_statistics.json"
    timing = json.loads(timing_path.read_text()) if timing_path.is_file() else {}
    poses = jsonl(observer / "measured_pose.jsonl")
    events = jsonl(observer / "inferences.jsonl")
    windows = pose_windows(poses)
    longest_pose_span = max(((last - first) / 1e9 for first, last in windows), default=0.)
    timely = [event for event in events if event["result"].get("candidate")
              and event["response_ns"] <= event["result"]["candidate"]["expires_ns"]]
    shared_span = shared_shadow_span(windows, timely)
    displacement = max((math.dist(p["pose_m_rad"][:2], poses[0]["pose_m_rad"][:2]) for p in poses), default=None)
    yaw_change = max((abs(math.remainder(p["pose_m_rad"][2] - poses[0]["pose_m_rad"][2], math.tau))
                      for p in poses), default=None)
    stationary = (displacement is not None and displacement <= STATIONARY_POSITION_M
                  and yaw_change is not None and yaw_change <= STATIONARY_HEADING_RAD)
    passed = (audit["status"] == "PASS" and summary.get("abort_reason") is None and shared_span >= 60
              and summary["allow_closed_loop"] is False and summary["watchdog_ms"] == WATCHDOG_NS // 1_000_000
              and summary["nonzero_applied_actions"] == 0 and all(map(has_zero_output, events)) and stationary)
    return dict(status="PASS" if passed else "INCOMPLETE", LIVE_PHYSICAL_SHADOW_READY=passed,
                PHYSICAL_MOTION_READY=False, scope="live stationary Shadow diagnostics", capture=summary,
                measured_pose_samples=len(poses), continuous_qualified_pose_span_s=longest_pose_span,
                shared_pose_prediction_span_s=shared_span, stationary_pose_check_passed=stationary,
                inference_by_task=timing,
                timely_fraction=summary["timely_predictions"] / summary["requests"] if summary["requests"] else 0.,
                maximum_rf2o_displacement_m=displacement,
                maximum_rf2o_heading_change_deg=math.degrees(yaw_change) if yaw_change is not None else None,
                video="observer/live_shadow.avi" if (observer / "live_shadow.avi").is_file() else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    motion = modes.add_parser("tracking")
    motion.add_argument("--trajectory", type=Path, required=True)
    motion.add_argument("--source", choices=("gazebo", "verified_rf2o", "independent_tracker"), required=True)
    motion.add_argument("--xy-tolerance-m", type=float, default=.05)
    motion.add_argument("--heading-tolerance-deg", type=float, default=5.)
    motion.add_argument("--dwell-s", type=float, default=2.)
    motion.add_argument("--output", type=Path, required=True)
    observe = modes.add_parser("shadow")
    observe.add_argument("--run", type=Path, required=True)
    observe.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "tracking":
        if not all(math.isfinite(value) and value > 0
                   for value in (args.xy_tolerance_m, args.heading_tolerance_deg, args.dwell_s)):
            parser.error("tracking tolerances and dwell must be finite and positive")
        result = tracking(args.trajectory, args.xy_tolerance_m, math.radians(args.heading_tolerance_deg), args.dwell_s)
        result.update(measured_source=args.source, scope="tracking metrics only", PHYSICAL_MOTION_READY=False)
    else:
        result = shadow(args.run)
    with args.output.open("x") as output:
        json.dump(result, output, indent=2, allow_nan=False)
        output.write("\n")
    if args.mode == "shadow" and not result["LIVE_PHYSICAL_SHADOW_READY"]:
        raise SystemExit("Stationary Shadow acceptance was incomplete. Inspect the capture and rejection logs.")


if __name__ == "__main__":
    main()
