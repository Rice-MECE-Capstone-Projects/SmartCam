"""Audit goal entry and autonomous stops from recorded validation decisions."""

import argparse
import csv
import json
from pathlib import Path
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import INDOOR_RESULTS, CFG, ROOT, atomic_json, wrap
from indoor import distances


def samples(episode_path):
    root = episode_path.parent
    report = json.loads(episode_path.read_text())
    scene = json.loads((Path(report["world"]).parent / "scene.json").read_text())
    start = None
    for line in (root / "decisions.jsonl").read_text().splitlines():
        decision = json.loads(line)
        if not decision["raw_action"]:
            continue
        x, y, _, qx, qy, qz, qw = decision["odom_pose"]
        yaw = math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
        distance, bearing, facing = distances(scene, dict(x=x, y=y, yaw=yaw))
        heading = math.degrees(abs(wrap(yaw - bearing)))
        action_v, action_w = decision["raw_action"]
        actual_v, actual_w = decision["state"]
        sim_s = decision["action_submit_sim_ns"] / 1e9
        if start is None:
            start = sim_s
        yield dict(scene=report["scene"], group=root.parent.name, source=report["source"],
                   category=scene["target_category"], outcome=report["outcome"], t=sim_s-start,
                   distance_m=distance, heading_deg=heading, facing=facing, action_v=action_v,
                   action_w=action_w, actual_v=actual_v, actual_w=actual_w, rejected=bool(decision.get("rejection")),
                   distance_ok=.30 <= distance <= .60, heading_ok=heading <= CFG["yaw_tolerance_deg"],
                   policy_stopped=abs(action_v) < CFG["stop_v_m_s"] and abs(action_w) < CFG["stop_w_rad_s"],
                   actual_stopped=abs(actual_v) < CFG["stop_v_m_s"] and abs(actual_w) < CFG["stop_w_rad_s"])


def summarize(rows):
    close = [row for row in rows if row["distance_ok"]]
    aligned = [row for row in close if row["heading_ok"] and row["facing"] == row["category"]]
    stopped = [row for row in aligned if row["policy_stopped"] and row["actual_stopped"] and not row["rejected"]]
    early = [row for row in rows if row["policy_stopped"] and not row["distance_ok"]]
    stop_times = {row["t"] for row in stopped}
    start = previous = None
    longest = 0.0
    for row in rows:
        timestamp = row["t"]
        if timestamp not in stop_times:
            start = previous = None
            continue
        if previous is None or timestamp - previous > .34:
            start = timestamp
        longest = max(longest, timestamp - start)
        previous = timestamp
    return dict(decisions=len(rows), in_distance_band=len(close), aligned_to_target_in_band=len(aligned),
                stable_actions_in_band=len(stopped), longest_sampled_stop_span_s=longest,
                stopped_outside_band=len(early),
                first_band_s=close[0]["t"] if close else None,
                first_aligned_s=aligned[0]["t"] if aligned else None,
                nearest_surface_m=min(row["distance_m"] for row in rows),
                final_surface_m=rows[-1]["distance_m"], final_facing=rows[-1]["facing"])


def write_audit(output, trials):
    points = [row for _, rows in trials for row in rows]
    with (output / "approach_diagnosis.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(points[0]))
        writer.writeheader()
        writer.writerows(points)
    atomic_json(output / "approach_diagnosis.json", [
        dict(path=str(path), scene=rows[0]["scene"], source=rows[0]["source"],
             category=rows[0]["category"], outcome=rows[0]["outcome"], **summarize(rows))
        for path, rows in trials])



def plot_episode(rows, output, scope="validation"):
    time = [row["t"] for row in rows]
    fig, axes = plt.subplots(3, 1, figsize=(8.2, 7.2), sharex=True)
    title = f"{rows[0]['category'].title()} {scope} rollout ({rows[0]['outcome']})"
    axes[0].plot(time, [row["distance_m"] for row in rows], color="#205B8A")
    axes[0].axhspan(.30, .60, alpha=.15, color="#40826D", label="Acceptance distance")
    axes[0].set(ylabel="Target surface clearance (m)", title=title)
    axes[0].legend(fontsize=8)
    axes[1].plot(time, [row["heading_deg"] for row in rows], color="#205B8A")
    axes[1].axhspan(0, CFG["yaw_tolerance_deg"], alpha=.15, color="#40826D", label="Heading limit")
    axes[1].set_ylabel("Target heading error (°)")
    axes[1].legend(fontsize=8)
    axes[2].step(time, [row["action_v"] for row in rows], where="post", color="#B3581C",
                 label="Policy forward command")
    axes[2].plot(time, [row["actual_v"] for row in rows], color="#205B8A", alpha=.8,
                 label="Measured forward speed")
    axes[2].axhspan(-CFG["stop_v_m_s"], CFG["stop_v_m_s"], alpha=.15, color="#40826D")
    axes[2].set(ylabel="Forward motion (m/s)", xlabel="Simulated time since first decision (s)")
    axes[2].legend(fontsize=8)
    for axis in axes:
        axis.grid(axis="y", alpha=.20)
    fig.text(.5, .01, "Target geometry is used for evaluation only.", ha="center", fontsize=8)
    fig.tight_layout(rect=(0, .03, 1, 1))
    for extension in ("png", "pdf"):
        fig.savefig(output / f"{rows[0]['scene']}_stop_diagnosis.{extension}", dpi=300)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", nargs="+", type=Path, help="Measured episode directories grouped by run")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--plot-scene", help="Render the stop trace of one measured scene")
    args = parser.parse_args()
    results = INDOOR_RESULTS
    if args.suite:
        if args.output is None:
            parser.error("--suite requires a dedicated --output directory")
        trials = [(path, list(samples(path))) for suite in args.suite
                  for path in sorted(suite.glob("*/episode.json"))
                  if (path.parent / "decisions.jsonl").is_file()]
        trials = [(path, rows) for path, rows in trials if rows]
        if not trials:
            parser.error("None of the supplied suites has measured policy decisions")
        args.output.mkdir(parents=True, exist_ok=True)
        write_audit(args.output, trials)
        if args.plot_scene:
            matches = [rows for _, rows in trials if rows[0]["scene"] == args.plot_scene]
            if len(matches) != 1:
                parser.error("--plot-scene must match one completed episode")
            plot_episode(matches[0], args.output)
        return
    output = args.output or results / "06_evaluation" / "approach_diagnosis"
    output.mkdir(parents=True, exist_ok=True)
    trials = []
    for group in ("guarded_target_validation", "guarded_target_retake"):
        for path in sorted((results / group).glob("*/*/episode.json")):
            if not (path.parent / "decisions.jsonl").is_file():
                continue
            rows = list(samples(path))
            if rows:
                trials.append((path, rows))
    validation_table = results / "teacher" / "living_room_20001_table" / "episode.json"
    if validation_table.is_file():
        rows = list(samples(validation_table))
        if rows:
            trials.append((validation_table, rows))
    write_audit(output, trials)
    fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    for _, rows in trials:
        if rows[0]["scene"] != "living_room_20001_table":
            continue
        time = [row["t"] for row in rows]
        for axis, field in zip(axes, ("distance_m", "heading_deg")):
            axis.plot(time, [row[field] for row in rows], label=rows[0]["group"])
    axes[0].axhspan(.30, .60, alpha=.15, color="green")
    axes[1].axhspan(0, CFG["yaw_tolerance_deg"], alpha=.15, color="green")
    axes[0].set(ylabel="Target surface clearance (m)", title="Matched table validation: teacher and two students")
    axes[1].set(ylabel="Target heading error (deg)", xlabel="Time from first decision (s)")
    axes[0].legend(fontsize=8)
    for suffix in ("png", "pdf"):
        fig.savefig(output / f"table_stop_diagnosis.{suffix}", bbox_inches="tight", dpi=200)


if __name__ == "__main__":
    main()
