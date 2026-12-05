"""Summarize all transfer trials and encode verified dual-view Gazebo footage."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import tempfile

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import atomic_json, digest
from indoor import NAMES
from indoor_transfer import STUDY
import indoor_video
from indoor_capstone_media import annotate, has_live_capture, video


SUITES = ("nominal_frozen", "nominal_control", "nominal_aligned", "stress_frozen", "stress_candidate")


def read(path):
    return json.loads(path.read_text())


def csv_write(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def percentiles(samples):
    values = map(float, np.percentile(samples, (50, 95, 99))) if samples else (None, None, None)
    return dict(zip(("p50", "p95", "p99"), values, strict=True))


def measured_rows():
    trials, timing, trajectories, summaries = [], [], [], []
    for group in SUITES:
        evidence_path = STUDY / group / "results.json"
        if not evidence_path.is_file():
            continue
        evidence = read(evidence_path)
        protocol = evidence["protocol"]
        conditions = {row["scene"]: row for row in protocol["episodes"]}
        if digest(Path(protocol["checkpoint"]) / "model.safetensors") != protocol["weight_sha256"]:
            raise ValueError(f"Checkpoint content mismatch in {group}")
        for case in evidence["attempts"]:
            root = STUDY / group / case["scene"]
            report = read(root / "episode.json")
            if not report["motion_released"] or report["stop_status"] != "STOP_CONFIRMED":
                raise ValueError(f"Missing confirmed supervised end in {root}")
            condition = conditions[case["scene"]]
            if (report["task"] != condition["task"] or report["geometry_sha256"] != condition["geometry_sha256"]
                    or digest(Path(report["world"])) != condition["world_sha256"]):
                raise ValueError(f"Executed conditions do not match frozen protocol in {root}")
            clearance = report.get("min_estimated_footprint_clearance_m")
            trials.append(dict(group=group, condition=evidence["condition"],
                               active_stopping=case["outcome"] == "success" and case["stop_dwell_s"] >= 2.,
                               near_clearance_under_0p08_m=clearance is not None and clearance < .08,
                               estimated_min_clearance_m=clearance, formal_test=False,
                               **{key: value for key, value in case.items() if key not in (
                                   "inference_s", "completed_receive_age_s", "sim_age_on_result_delivery_s")},
                               source=str(root / "episode.json")))
            for line in (root / "trajectory.jsonl").read_text().splitlines():
                pose = json.loads(line)
                trajectories.append(dict(group=group, scene=case["scene"], target=case["target_category"],
                                         outcome=case["outcome"], sim_s=pose["elapsed_sim_s"],
                                         x_m=pose["x"], y_m=pose["y"], yaw_rad=pose["yaw"],
                                         measured_linear_m_s=pose["v"], measured_angular_rad_s=pose["w"]))
            for line in (root / "decisions.jsonl").read_text().splitlines():
                sample = json.loads(line)
                if sample["action_source"] != "student":
                    raise ValueError(f"Nonstudent action in {root}")
                infer = sample.get("inference")
                if infer is None:
                    continue
                if any(sample["applied_action"]) and sample["applied_action"] != sample["limited_action"]:
                    raise ValueError(f"Simulated control does not match policy output in {root}")
                timing.append(dict(group=group, scene=case["scene"], frame_id=sample["frame_id"],
                                   inference_ms=(infer["completed_ns"]-infer["started_ns"])/1e6,
                                   receipt_age_ms=(sample["action_submit_mono_ns"]-sample["receive_ns"])/1e6,
                                   sim_stamp_age_ms=(sample["action_submit_sim_ns"]-sample["stamp_ns"])/1e6))
        suite = [row for row in trials if row["group"] == group]
        metrics = [row for row in timing if row["group"] == group]
        counts = Counter(row["outcome"] for row in suite)
        successes = Counter(row["target_category"] for row in suite if row["active_stopping"])
        summaries.append(dict(group=group, nominal_or_stress=evidence["condition"], trials=len(suite),
                              planned_trials=len(protocol["episodes"]), success=counts["success"],
                              timeouts=counts["timeout"], contacts=sum(row["collision"] for row in suite),
                              interventions=sum(bool(row["interventions"]) for row in suite),
                              terminal_intervention=counts["safety_intervention"], terminal_contact=counts["collision"],
                              active_stops=sum(successes.values()),
                              near_clearance=sum(row["near_clearance_under_0p08_m"] for row in suite),
                              inference_ms=percentiles([row["inference_ms"] for row in metrics]),
                              receipt_age_ms=percentiles([row["receipt_age_ms"] for row in metrics]),
                              sim_stamp_age_ms=percentiles([row["sim_stamp_age_ms"] for row in metrics]),
                              per_target_success=dict(successes), weights_sha256=protocol["weight_sha256"]))
    return trials, timing, trajectories, summaries


def plot(out, summaries):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
    groups = np.arange(len(summaries))
    baseline = np.zeros_like(groups)
    for field, title, color in (
        ("success", "Autonomous success", "#267c75"), ("timeouts", "Timeout", "#697d9c"),
        ("terminal_intervention", "Safety intervention", "#b17743"), ("terminal_contact", "Contact", "#954b4b"),
    ):
        values = [row[field]/row["planned_trials"]*100 for row in summaries]
        axes[0].bar(groups, values, bottom=baseline, label=title, color=color)
        baseline = baseline + values
    axes[0].set(ylabel="Percentage of planned trials", ylim=(0, 105), title="Closed-loop outcome")
    axes[0].legend(fontsize=7, loc="upper left")
    axes[1].plot(groups, [row["inference_ms"]["p50"] for row in summaries], "o-", label="Inference P50")
    axes[1].plot(groups, [row["inference_ms"]["p95"] for row in summaries], "s-", label="Inference P95")
    axes[1].plot(groups, [row["receipt_age_ms"]["p95"] for row in summaries], "^-", label="Observation receipt age P95")
    axes[1].set(ylabel="Milliseconds", title="Measured local timing")
    axes[1].legend(fontsize=7)
    for ax in axes:
        ax.set_xticks(groups, [r["group"].replace("_", " ").title() for r in summaries], rotation=25, ha="right")
    for extension in ("pdf", "png"):
        fig.savefig(out / f"transfer_validation.{extension}", dpi=300)
    plt.close(fig)


def shared_paths(out, trajectories, selection):
    winner = selection["winner"]
    fixed_rooms = [row for row in trajectories if row["group"] == winner]
    initial_ids = list(dict.fromkeys(row["scene"] for row in fixed_rooms))[:4]
    fig, axis = plt.subplots(figsize=(6.3, 5), layout="constrained")
    for name in initial_ids:
        route = [row for row in fixed_rooms if row["scene"] == name]
        x, y = [row["x_m"] for row in route], [row["y_m"] for row in route]
        (line,) = axis.plot(x, y, label=f"{route[0]['target']} / {route[0]['outcome']}")
        axis.scatter(x[-1], y[-1], color=line.get_color(), s=22)
    axis.set(xlabel="World x (m)", ylabel="World y (m)", title="Four instructions, one fixed room and starting pose")
    axis.set_aspect("equal")
    axis.legend(fontsize=8)
    for extension in ("pdf", "png"):
        fig.savefig(out / f"transfer_same_start_trajectories.{extension}", dpi=300)
    plt.close(fig)


def compose(group, name, destination):
    spec = read(STUDY / group / "protocol.json")
    report_source = STUDY / group / name
    if not has_live_capture(report_source):
        raise ValueError("Continuous Gazebo window capture unavailable")
    report = read(report_source / "episode.json")
    condition = next(row for row in spec["episodes"] if row["scene"] == name)
    if condition["world_sha256"] != digest(Path(report["world"])) or condition["task"] != report["task"]:
        raise ValueError("Video source lost its frozen conditions")
    path = destination / f"{group}_{name}.mp4"
    if path.exists():
        old = read(path.with_suffix(".json"))
        if digest(path) != old["sha256"]:
            raise ValueError(f"Rendered footage changed: {path}")
        return old
    evidence = dict(run_id=f"{group}/{name}", scene=name, task=report["task"], target=report["target_category"],
                    outcome=report["outcome"], source=report["source"], checkpoint=spec["checkpoint"],
                    weights_sha256=spec["weight_sha256"], world_sha256=condition["world_sha256"],
                    spawn=condition["spawn"], source_episode=str(report_source),
                    source_decisions_sha256=digest(report_source / "decisions.jsonl"))
    with tempfile.TemporaryDirectory(prefix="indoor-transfer-video-") as scratch:
        merged = indoor_video.encode(report_source, "merged.mp4", "SmolVLA transfer validation", Path(scratch))
        if merged["left_panel"] != "live Gazebo recording":
            raise ValueError("Static imagery is unsuitable for the dual-view delivery")
        annotate(Path(merged["path"]), path, report_source, evidence)
    evidence.update(path=str(path), raw_first_person=merged["raw_first_person"],
                    raw_third_person=merged["raw_third_person"], **video(path))
    atomic_json(path.with_suffix(".json"), evidence)
    return evidence


def report(render):
    out = STUDY / "deliverables"
    out.mkdir(exist_ok=True)
    trials, timing, trajectories, summary = measured_rows()
    if not trials:
        raise ValueError("No completed transfer trials to summarize")
    csv_write(out / "episode_metrics.csv", trials)
    csv_write(out / "timing.csv", timing)
    csv_write(out / "all_trajectories.csv", trajectories)
    plot(out, summary)
    select_file = STUDY / "selection.json"
    selection = read(select_file) if select_file.is_file() else None
    if selection is not None:
        shared_paths(out, trajectories, selection)
    atomic_json(out / "validation_summary.json", {"groups": summary, "selection": selection,
                                                 "independent_40_trial_test_scope": "previous formally frozen model"})
    if not render or selection is None:
        return
    destination = out / "videos"
    destination.mkdir(exist_ok=True)
    indoor_video.OUT = STUDY
    (STUDY / "08_raw_videos").mkdir(exist_ok=True)
    cv2.setNumThreads(1)
    winner = selection["winner"]
    requested = [(winner, row["scene"]) for row in trials if row["group"] == winner][:4]
    stress_targets = {"table"} | {row["target_category"] for row in trials
                                if row["group"] == "stress_candidate" and row["outcome"] == "success"}
    for group in ("stress_frozen", "stress_candidate"):
        stress = [r for r in trials if r["group"] == group and r["target_category"] in stress_targets]
        requested.extend((group, r["scene"]) for r in stress)
    for target in NAMES:
        other = next((r for r in trials if r["group"] == winner and r["target_category"] == target
                      and r["outcome"] == "success" and (winner, r["scene"]) not in requested), None)
        if other:
            requested.append((winner, other["scene"]))
    rendered, failures = [], []
    for group, name in requested:
        try:
            rendered.append(compose(group, name, destination))
        except (ValueError, RuntimeError, OSError) as error:
            failures.append(dict(group=group, scene=name, reason=str(error)))
    atomic_json(destination / "VIDEO_MANIFEST.json", {"videos": rendered, "unavailable": failures})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--videos", action="store_true")
    report(parser.parse_args().videos)
