"""Export English figures from the real M1 capture and isolated Gazebo verification."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


COLORS = dict(ink="#18344b", blue="#166b93", orange="#b95311", gray="#737d88")


def csv_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def save(fig, output, name):
    for extension in ("png", "pdf"):
        fig.savefig(output / f"{name}.{extension}", dpi=240)
    plt.close(fig)


def real_capture(capture, output):
    rows = csv_rows(capture / "measurements.csv")
    summary = json.loads((capture / "summary.json").read_text())
    gpu = sorted(float(row["gpu_ms"]) for row in rows if row["gpu_ms"])
    powers = [(float(row["elapsed_s"]), float(row["predicted_omega_rad_s"]),
               float(row["applied_omega_rad_s"]), row["gate_reason"])
              for row in rows if row["predicted_omega_rad_s"]]
    fig, (latency, yaw) = plt.subplots(1, 2, figsize=(10.8, 3.65), layout="constrained")
    fig.suptitle("Real M1 sensor stream and frozen SmolVLA response", x=.015, ha="left", fontweight="bold")
    latency.step(gpu, [(i + 1) / len(gpu) for i in range(len(gpu))], where="post", color=COLORS["blue"])
    p95 = summary["inference_p95_ms"]
    latency.axvline(p95, color=COLORS["orange"], linestyle="--", label=f"P95  {p95:.1f} ms")
    latency.set(xlabel="GPU inference latency (ms)", ylabel="Cumulative fraction", ylim=(0, 1.04))
    latency.legend(loc="lower right", title=f"{summary['timely_predictions']}/{summary['model_submitted']} timely responses")
    for selected, label, color in [(False, "Other model output", "blue"), (True, "Yaw-limit rejection", "orange")]:
        points = [(t, omega) for t, omega, _, reason in powers if (reason == "candidate_limit") == selected]
        if points:
            yaw.scatter(*zip(*points), color=COLORS[color], s=9, alpha=.85, label=label)
    for boundary in (-.25, .25):
        yaw.axhline(boundary, color=COLORS["gray"], linewidth=.9, linestyle="--",
                    label="Physical yaw limit" if boundary > 0 else None)
    yaw.plot([p[0] for p in powers], [p[2] for p in powers], color=COLORS["ink"], label="Applied yaw")
    yaw.set(xlabel="Elapsed recording time (s)", ylabel="Yaw rate (rad/s)")
    yaw.legend(loc="lower right", fontsize=8)
    save(fig, output, "M1_Real_Inference_and_Yaw")


def gazebo_results(pid, direct, qualification_trials, output):
    replay = [json.loads((trial / "result.json").read_text()) for trial in (direct, pid)]
    decisions = [json.loads(line) for line in (pid / "decisions.jsonl").read_text().splitlines()]
    trace = csv_rows(pid / "trajectory.csv")
    qualification = [json.loads(path.read_text()) for path in
                     sorted(qualification_trials.glob("*/result.json"))]
    # Choose the first projected slot and show two seconds around its actual release.
    beginning = next(row["t_s"] for row in decisions if row["status"] == "projected")
    segment = [row for row in trace if beginning - .05 <= float(row["t_s"]) <= beginning + 2]
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 6.6), layout="constrained")
    fig.suptitle("Isolated Gazebo control with the M1 experimental envelope", x=.015, ha="left", fontweight="bold")
    projection, tracking, position, comparison = axes.flat
    raw = [row["raw"][1] for row in decisions if row["constrained"] is not None]
    limited = [row["constrained"][1] for row in decisions if row["constrained"] is not None]
    projection.scatter(raw, limited, s=10, alpha=.65, color=COLORS["blue"])
    projection.axhline(.25, color=COLORS["gray"], linestyle="--", linewidth=.8)
    projection.axhline(-.25, color=COLORS["gray"], linestyle="--", linewidth=.8)
    projection.set(xlabel="Recorded yaw request (rad/s)", ylabel="Projected yaw reference (rad/s)",
                   title="A   Fresh replay outputs")
    t = [float(row["t_s"]) - beginning for row in segment]
    for key, label, color in [("ref_omega", "Reference", "gray"), ("cmd_omega", "Command", "orange"),
                              ("omega", "Measured", "blue")]:
        tracking.plot(t, [float(row[key]) for row in segment], label=label, color=COLORS[color],
                      drawstyle="default" if key == "omega" else "steps-post")
    tracking.set(xlabel="Simulated time from first projected slot (s)", ylabel="Yaw rate (rad/s)",
                 title="B   Example PID tracking")
    tracking.legend(fontsize=8)
    labels = {"back_02": "Reverse", "forward_02": "Forward", "left_02": "Left",
              "right_02": "Right", "pose_stop": "Mixed pose", "yaw_30": "CCW", "yaw_right_30": "CW"}
    errors = [100 * row["final_error_m"] for row in qualification]
    position.bar([labels[row["case"]] for row in qualification], errors, color=COLORS["blue"])
    position.axhline(5, color=COLORS["gray"], linestyle="--", linewidth=.8, label="Scoring tolerance")
    position.set(ylabel="Final position error (cm)", title="C   Relative-pose PID fixtures", ylim=(0, 5.6))
    position.legend(fontsize=8)
    comparison.bar(["Direct reference", "Pose PID"], [row["yaw_tracking_rmse_rad_s"] for row in replay],
                   color=[COLORS["gray"], COLORS["blue"]])
    comparison.set(ylabel="Yaw-rate RMSE (rad/s)", title="D   Full replay tracking error")
    save(fig, output, "M1_Gazebo_Reference_and_PID")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("--pid-replay", type=Path, required=True)
    parser.add_argument("--direct-replay", type=Path, required=True)
    parser.add_argument("--qualification-trials", type=Path, required=True)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "text.color": COLORS["ink"], "axes.spines.top": False,
                         "axes.spines.right": False, "axes.labelcolor": COLORS["ink"], "pdf.fonttype": 42})
    real_capture(args.capture, args.output)
    gazebo_results(args.pid_replay, args.direct_replay, args.qualification_trials, args.output)


if __name__ == "__main__":
    main()
