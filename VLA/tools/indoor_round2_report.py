"""Rank held-out closed-loop evidence, and render the measured round-two deliverables."""
from collections import Counter
import csv
from collections import defaultdict
import json
from pathlib import Path
import sys
import subprocess

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import INDOOR_RESULTS, ROOT, atomic_json, digest
from indoor import NAMES


OUT = INDOOR_RESULTS
DELIVERY = OUT / "10_final_report" / "round2"
MODELS = OUT / "05_checkpoints" / "recovery_v2"


def read(path):
    return json.loads(path.read_text())


def runs(group):
    return [(file.parent, read(file)) for file in sorted((OUT / group).glob("*/episode.json"))]


def verified_trials(group, mode, count):
    results = runs(group)
    protocol = read(OUT / group / "protocol.json")
    conditions = {row["scene"]: row for row in protocol["episodes"]}
    if (len(results) != count or len(conditions) != count or
            {row["scene"] for _, row in results} != conditions.keys()):
        raise RuntimeError(f"{group}: expected {count} measured outcomes matching the frozen scene set")
    if protocol["mode"] != mode or protocol["safety_profile"] != "swept":
        raise RuntimeError(f"{group}: wrong frozen mode or safety protocol")
    if mode != "oracle" and protocol["weight_sha256"] != digest(Path(protocol["checkpoint"]) / "model.safetensors"):
        raise RuntimeError(f"{group}: evaluated checkpoint hash does not match")
    for _, row in results:
        condition = conditions[row["scene"]]
        if (row["task"] != condition["task"] or row["geometry_sha256"] != condition["geometry_sha256"]
                or row["safety_profile"] != "swept" or row["stop_status"] != "STOP_CONFIRMED" or not row["paused"]
                or row["outcome"] == "runtime_fault" or not row["motion_released"]
                or (mode != "oracle" and not row["predictions"])
                or digest(Path(row["world"])) != condition["world_sha256"]):
            raise RuntimeError(f"{group}: invalid terminal evidence for {row['scene']}")
    return results, protocol


def evidence(step):
    checkpoint = MODELS / f"{step:06d}"
    group, protocol = verified_trials(f"round2_val_{step:06d}", "validate", 8)
    if protocol["weight_sha256"] != digest(checkpoint / "model" / "model.safetensors"):
        raise RuntimeError(f"{step}: validation evidence is not bound to the expected checkpoint")
    rows = [record for _, record in group]
    layouts = defaultdict(list)
    counts = dict.fromkeys(NAMES, 0)
    for row in rows:
        layouts[row["geometry_sha256"]].append(row)
        if row["outcome"] == "success":
            counts[row["target_category"]] += 1
    for trials in layouts.values():
        if sorted(row["target_category"] for row in trials) != sorted(NAMES):
            raise RuntimeError(f"{step}: validation layout lacks one unique trial per target class")
    return dict(step=step, checkpoint=str(checkpoint / "model"), successes=sum(counts.values()),
                successful_categories=sum(value > 0 for value in counts.values()), successes_by_category=counts,
                complete_switch_layouts=sum(all(t["outcome"] == "success" for t in trials) for trials in layouts.values()),
                collisions=sum(r["outcome"] == "collision" for r in rows),
                interventions=sum(bool(r.get("interventions")) for r in rows),
                timeouts=sum(r["outcome"] == "timeout" for r in rows),
                validation_loss=read(checkpoint / "metrics.json")["validation_loss"])


def closed_loop_ranking(item):
    return (-item["complete_switch_layouts"], -item["successful_categories"], -item["successes"],
            item["collisions"], item["interventions"])


def ranking(item):
    return (*closed_loop_ranking(item), item["validation_loss"])


def candidates(limit=6000):
    return [evidence(step) for step in (1000, 3000, 6000)
            if step <= limit and (MODELS / f"{step:06d}/metrics.json").is_file()]


def continuation(step):
    prior, latest = candidates(step)[:-1], evidence(step)
    best = min(prior, key=ranking)
    degraded = latest["validation_loss"] > best["validation_loss"] * 1.2 and closed_loop_ranking(latest) >= closed_loop_ranking(best)
    if degraded:
        atomic_json(OUT / "06_evaluation/round2_training_stop.json",
                    dict(reason="validation loss increased over 20% without better closed-loop outcome",
                         prior=best, rejected=latest))
    return int(degraded)


def select():
    results = candidates()
    best = min(results, key=ranking)
    checkpoint = Path(best["checkpoint"])
    frozen_path = OUT / "06_evaluation/round2_frozen_selection.json"
    record = dict(chosen=best, validation=results, weights_sha256=digest(checkpoint / "model.safetensors"),
                  thresholds={"surface_distance_m": [.30, .60], "heading_error_deg": 20,
                              "dwell_s": 2, "no_collision": True, "no_safety_assistance": True},
                  criterion="complete same-layout switching, target coverage, autonomous successes, "
                            "collisions, interventions, validation loss")
    if frozen_path.exists() and read(frozen_path) != record:
        raise RuntimeError("The formal checkpoint selection is already frozen")
    atomic_json(frozen_path, record)
    print(checkpoint)


def read_csv(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
        w.writeheader()
        w.writerows(rows)


def figure(name, fig, rows):
    directory = DELIVERY / "figures"
    directory.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "pdf"):
        fig.savefig(directory / f"{name}.{suffix}", bbox_inches="tight", dpi=200)
    write_csv(directory / f"{name}.csv", rows)
    plt.close(fig)


def safety_figures():
    replay = read_csv(OUT / "06_evaluation/collision_replay.csv")
    comparison = read(OUT / "06_evaluation/paired_guard.json")["results"]
    fig, ax = plt.subplots(figsize=(8, 4))
    replay_tail = [r for r in replay if 0 <= float(r["seconds_before_contact"]) <= 3]
    for group, scene in dict.fromkeys((r["group"], r["scene"]) for r in replay_tail):
        rows = [r for r in replay_tail if (r["group"], r["scene"]) == (group, scene)]
        ax.plot([-float(r["seconds_before_contact"]) for r in rows], [float(r["min_360_m"]) for r in rows],
                label=group + " / " + scene)
    ax.axhline(.19, c="0.4", ls="--", label="Legacy front-sector threshold")
    ax.set(title="Closest recorded LiDAR return before contact", xlabel="Time relative to contact (s)", ylabel="Min range (m)")
    ax.legend(fontsize=7)
    figure("representative_failure_analysis", fig, replay_tail)
    rows = [dict(guard=name, **data) for name, data in comparison.items()]
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.bar([r["guard"] for r in rows], [r["predictions"] for r in rows], color=["#72899c", "#29796f"])
    for i, row in enumerate(rows):
        ax.text(i, row["predictions"] * .8, row["intervention_reason"], ha="center", color="white", fontsize=9)
    ax.set(title="Paired live safety regression", ylabel="Model replies until the episode stopped")
    figure("safety_gate_comparison", fig, rows)


def training_figures(model_root):
    counts = read(model_root / "action_phase_audit.json")
    phases = ("brake_onset", "hold_stop", "advance", "left", "right")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    phase_rows = []
    for axis, split in zip(axes, ("train", "validation")):
        sums = {phase: {category: 0 for category in NAMES} for phase in phases}
        for item in counts[split]:
            sums[item["phase"]][item["category"]] = item["frames"]
            phase_rows.append(dict(split=split, **item))
        bottoms = [0] * len(NAMES)
        for phase in phases:
            frames = [sums[phase][category] for category in NAMES]
            axis.bar(NAMES, frames, bottom=bottoms, label=phase.replace("_", " "))
            bottoms = [before + value for before, value in zip(bottoms, frames)]
        axis.set_title(split.title())
        axis.tick_params(axis="x", rotation=15)
    axes[0].set_ylabel("Teacher decisions")
    axes[1].legend(fontsize=8)
    figure("training_dataset_distribution", fig, phase_rows)

    points = []
    for trace in sorted(model_root.glob("train_metrics_from_*.csv"), key=lambda path: path.stat().st_mtime_ns):
        for row in read_csv(trace):
            for kind, key in (("training", "loss"), ("validation", "validation_loss")):
                if row[key]:
                    points.append(dict(step=int(row["step"]), loss=float(row[key]), series=kind, source=str(trace)))
    if points:
        fig, ax = plt.subplots(figsize=(8, 4))
        for kind in ("training", "validation"):
            last = {row["step"]: row["loss"] for row in points if row["series"] == kind}
            if last:
                xs = sorted(last)
                ax.plot(xs, [last[x] for x in xs], ".-" if kind == "validation" else "-", label=kind)
        ax.set(xlabel="Optimizer step", ylabel="Flow matching loss", title="Recorded training and validation loss")
        ax.legend()
        figure("training_and_validation_loss", fig, points)


def trajectory_comparison(student, oracle):
    reference = {row["scene"]: (path, row) for path, row in oracle}
    selected = min(student, key=lambda item: (item[1]["outcome"] != "success", item[1]["scene"]))
    scene = selected[1]["scene"]
    fig, ax = plt.subplots(figsize=(6, 5))
    traces = []
    for method, (directory, report) in (("SmolVLA", selected), ("AutoTeacher", reference[scene])):
        samples = [json.loads(line) for line in (directory / "trajectory.jsonl").read_text().splitlines()]
        ax.plot([row["x"] for row in samples], [row["y"] for row in samples], label=f"{method} / {report['outcome']}")
        ax.scatter(samples[-1]["x"], samples[-1]["y"], s=18)
        traces.extend(dict(scene=scene, method=method, outcome=report["outcome"], x=row["x"], y=row["y"],
                           yaw_rad=row["yaw"], elapsed_sim_s=row["elapsed_sim_s"]) for row in samples)
    goal_record = read(Path(selected[1]["world"]).parent / "scene.json")
    ax.scatter(*goal_record["targets"][selected[1]["target_category"]]["center"],
               marker="*", s=70, label="Requested target center")
    ax.set(xlabel="World x (m)", ylabel="World y (m)", title=selected[1]["task"])
    ax.set_aspect("equal")
    ax.legend()
    figure("navigation_trajectory_comparison", fig, traces)


def rates(group, category, subset):
    n = len(subset)
    return dict(group=group, category=category, episodes=n,
                success_rate=sum(r["outcome"] == "success" for r in subset) / n,
                correct_target_rate=sum(r["targeted_stop"] == "correct" for r in subset) / n,
                collision_rate=sum(r["collision"] is True for r in subset) / n,
                timeout_rate=sum(r["outcome"] == "timeout" for r in subset) / n,
                safety_intervention_rate=sum(bool(r["interventions"]) for r in subset) / n)


def report():
    from indoor_report import combine, target_outcome
    from indoor_video import encode
    from indoor import NAMES

    primary, primary_protocol = verified_trials("student_round2", "test", 40)
    oracle, oracle_protocol = verified_trials("oracle_round2", "oracle", 40)
    frozen_selection = read(OUT / "06_evaluation" / "round2_frozen_selection.json")
    if primary_protocol["weight_sha256"] != frozen_selection["weights_sha256"]:
        raise RuntimeError("The test was not run with the selected weights")
    def matched_conditions(protocol):
        return [(row["scene"], row["task"], row["geometry_sha256"], row["world_sha256"], row["spawn"])
                for row in protocol["episodes"]]
    primary_conditions = matched_conditions(primary_protocol)
    if matched_conditions(oracle_protocol) != primary_conditions:
        raise RuntimeError("The oracle did not run the same ordered test suite")
    for method in ("door6000", "indoor100", "indoor1000", "indoor3000"):
        group_name = f"round2_compare_{method}"
        _, protocol = verified_trials(group_name, "test", 12)
        if matched_conditions(protocol) != primary_conditions[:12]:
            raise RuntimeError(f"{group_name} did not run the same comparison subset")
    video_dir = DELIVERY / "videos"
    video_dir.mkdir(parents=True, exist_ok=True)
    safety_figures()
    training_figures(MODELS)
    trajectory_comparison(primary, oracle)
    for source in (OUT / "07_figures").glob("01_system_architecture.*"):
        standard = DELIVERY / "figures" / source.name.removeprefix("01_")
        if not standard.is_symlink():
            standard.symlink_to(source)
    groups = ("student_round2", "oracle_round2", "round2_compare_door6000", "round2_compare_indoor100",
              "round2_compare_indoor1000", "round2_compare_indoor3000",
              "round2_val_001000", "round2_val_003000", "round2_val_006000")
    all_rows = []
    for group in groups:
        for path, row in runs(group):
            latency = row.get("inference_s") or {}
            all_rows.append(dict(group=group, category=row.get("target_category"), scene=row.get("scene"),
                task=row.get("task"), outcome=row["outcome"], targeted_stop=target_outcome(row),
                collision=row.get("collision"), interventions=row.get("interventions"), path_m=row.get("path_m"),
                final_distance_m=row.get("goal_distance_m"), final_heading_deg=row.get("goal_yaw_error_deg"),
                stop_dwell_s=row.get("stop_dwell_s"), latency_p50_s=latency.get("p50"), latency_p95_s=latency.get("p95"),
                latency_p99_s=latency.get("p99"), protocol=row.get("safety_profile"), episode=str(path / "episode.json")))
    write_csv(DELIVERY / "RESULTS_SUMMARY.csv", all_rows)
    metric_groups = []
    for group in groups:
        for category in (*NAMES, "all"):
            subset = [r for r in all_rows if r["group"] == group and (category == "all" or r["category"] == category)]
            if not subset:
                continue
            metric_groups.append(rates(group, category, subset))
    write_csv(DELIVERY / "aggregate_metrics.csv", metric_groups)
    matched_scenes = {row[0] for row in primary_conditions[:12]}
    matched_groups = ("student_round2", "oracle_round2", "round2_compare_door6000",
                      "round2_compare_indoor100", "round2_compare_indoor1000", "round2_compare_indoor3000")
    matched = []
    for group in matched_groups:
        outcomes = [r for r in all_rows if r["group"] == group and r["scene"] in matched_scenes]
        if {row["scene"] for row in outcomes} != matched_scenes:
            raise RuntimeError(f"{group}: incomplete matched comparison")
        matched.append(rates(group, "all", outcomes))
    write_csv(DELIVERY / "matched_comparison_metrics.csv", matched)
    for name, field, subset in (
            ("success_rate_by_object", "success_rate", [r for r in metric_groups if r["group"] == "student_round2" and r["category"] != "all"]),
            ("collision_rate_comparison", "collision_rate", matched),
            ("success_rate_comparison", "success_rate", matched),
            ("performance_by_training_step", "success_rate", [r for r in metric_groups if r["category"] == "all" and "_val_" in r["group"]])):
        if not subset:
            continue
        fig, ax = plt.subplots(figsize=(8, 4))
        labels = [r["category"] if name.endswith("object") else r["group"].removeprefix("round2_") for r in subset]
        ax.bar(labels, [r[field] * 100 for r in subset], color="#27766d")
        ax.tick_params(axis="x", rotation=20)
        title = name.replace("_", " ").title()
        if name.endswith("_comparison"):
            title += " on 12 Matched Episodes"
        ax.set(ylabel="Percent", title=title, ylim=(0, 105))
        figure(name, fig, subset)
    measured_students = primary
    paired_traces, latency_rows = [], []
    pair_seeds = set()
    for path, row in measured_students:
        logs = path / "decisions.jsonl"
        if logs.is_file():
            for line in logs.read_text().splitlines():
                sample = json.loads(line)
                inference = sample.get("inference") or {}
                if "started_ns" in inference and "completed_ns" in inference:
                    latency_rows.append(dict(scene=row["scene"], category=row["target_category"],
                        latency_ms=(inference["completed_ns"]-inference["started_ns"])/1e6))
        trajectory = path / "trajectory.jsonl"
        if trajectory.is_file() and row["task"].startswith("Move to the "):
            scenario = read(Path(row["world"]).parent / "scene.json")
            if scenario.get("paired_test"):
                pair_seeds.add(scenario["geometry_sha256"])
                for line in trajectory.read_text().splitlines():
                    sample = json.loads(line)
                    paired_traces.append(dict(task=row["task"], category=row["target_category"], outcome=row["outcome"],
                        x=sample["x"], y=sample["y"], heading=sample["yaw"], t=sample["elapsed_sim_s"]))
    if latency_rows:
        fig, ax = plt.subplots(figsize=(6, 3.7))
        ax.hist([row["latency_ms"] for row in latency_rows], bins=30, color="#27766d")
        ax.set(title="Inference latency in the frozen test", xlabel="Milliseconds", ylabel="Model replies")
        figure("inference_latency", fig, latency_rows)
    if len(pair_seeds) == 1 and len({row["task"] for row in paired_traces}) == 4:
        fig, ax = plt.subplots(figsize=(6, 5))
        grouped = defaultdict(list)
        for row in paired_traces:
            grouped[(row["task"], row["outcome"])].append(row)
        for (task, result), ordered in grouped.items():
            ax.plot([r["x"] for r in ordered], [r["y"] for r in ordered], label=f"{task} / {result}")
        ax.set(title="Same geometry and initial pose, different instructions",
               xlabel="Evaluation world x (m)", ylabel="Evaluation world y (m)")
        ax.set_aspect("equal")
        ax.legend(fontsize=7)
        figure("same_scene_different_instructions", fig, paired_traces)
    filmed = [(path, row) for path, row in measured_students if (path / "video_capture.json").is_file()
              and (path / "decisions.jsonl").is_file()]
    paired = [item for item in filmed if (item[1].get("task") or "").startswith("Move to the ")]
    filmed_oracle = [(path, row) for path, row in runs("oracle_round2") if (path / "video_capture.json").is_file()
                     and (path / "decisions.jsonl").is_file()]
    clips, errors = [], []
    def present(path, filename, method):
        metadata = (video_dir / filename).with_suffix(".json")
        try:
            item = read(metadata) if metadata.is_file() else encode(path, filename, method, video_dir)
            clips.append(item)
            return item
        except Exception as error:
            errors.append(dict(filename=filename, source=str(path), error=str(error)))
            return None
    for i, name in enumerate(NAMES, 1):
        matching = [item for item in filmed if item[1].get("target_category") == name]
        if matching:
            matching.sort(key=lambda item: item[1]["outcome"] != "success")
            present(matching[0][0], f"{i:02d}_{name.replace(' ', '_')}_navigation.mp4", "Fine-tuned SmolVLA")
    pair_clips = [present(p, f"paired_{row['target_category'].replace(' ', '_')}.mp4", "Fine-tuned SmolVLA")
                  for p, row in paired]
    if len(pair_clips) == 4 and all(pair_clips):
        combined = combine("05_language_target_switching.mp4", pair_clips, directory=video_dir)
        clips.append(combined or read(video_dir / "05_language_target_switching.json"))
    unseen = next((p for p, row in filmed if not row["task"].startswith("Move to the ")), None)
    if unseen:
        present(unseen, "06_unseen_layout.mp4", "Fine-tuned SmolVLA")
    failed = next((p for p, row in filmed if row["outcome"] != "success"), None)
    if failed:
        present(failed, "07_failure_analysis.mp4", "Fine-tuned SmolVLA")
    if filmed_oracle:
        present(filmed_oracle[0][0], "08_autoteacher_comparison.mp4", "AutoTeacher")
    final_clips = [clip for clip in clips if Path(clip["path"]).name[:2].isdigit()]
    if final_clips:
        composite = combine("09_capstone_final_demo.mp4", final_clips, duration=22, directory=video_dir)
        clips.append(composite or read(video_dir / "09_capstone_final_demo.json"))
    atomic_json(DELIVERY / "VIDEO_MANIFEST.json", dict(videos=clips, errors=errors))
    measured = [r for r in metric_groups if r["category"] == "all"]
    lines = ["# IndoorObjectNav closed-loop follow-up", "", "## Measured results", "",
             "| Method | Episodes | Success | Collisions | Safety interventions |",
             "| --- | ---: | ---: | ---: | ---: |"]
    lines.extend(f"| {r['group']} | {r['episodes']} | {r['success_rate']:.1%} | {r['collision_rate']:.1%} | {r['safety_intervention_rate']:.1%} |"
                 for r in measured)
    lines.extend(["", "## Matched 12-episode comparison", "",
                  "| Method | Success | Collisions | Safety interventions |", "| --- | ---: | ---: | ---: |"])
    lines.extend(f"| {r['group']} | {r['success_rate']:.1%} | {r['collision_rate']:.1%} | "
                 f"{r['safety_intervention_rate']:.1%} |" for r in matched)
    lines.extend(["", "The student consumes RGB, a natural language instruction, and measured linear and angular odometry.",
                  "The independent swept guard consumes simulated LaserScan and odometry. It uses no target coordinates.",
                  "Success requires the frozen distance and heading thresholds, autonomous steady stop, and zero safety intervention.",
                  "Original collision and timeout trials remain available as first-round evidence."])
    (DELIVERY / "FINAL_REPORT.md").write_text("\n".join(lines) + "\n")
    chosen = OUT / "06_evaluation" / "round2_frozen_selection.json"
    if chosen.is_file():
        checkpoint = Path(read(chosen)["chosen"]["checkpoint"])
        best = DELIVERY / "best_model"
        if not best.exists():
            best.symlink_to(checkpoint, target_is_directory=True)
        if best.resolve() != checkpoint.resolve():
            raise RuntimeError("different checkpoint already frozen in delivery")
    for name, source in (("REPRODUCE.md", OUT / "REPRODUCE.md"),
                         ("source_episode_metrics.csv", OUT / "RESULTS_SUMMARY.csv"),
                         ("raw_evidence", OUT / "08_raw_videos")):
        path = DELIVERY / name
        if not path.is_symlink():
            path.symlink_to(source, target_is_directory=source.is_dir())
    lines = ["# Presentation result summary", "", "Results below use the measured closed-loop records.", ""]
    lines.extend(f"- {r['group']}: {r['success_rate']:.1%} success across {r['episodes']} episodes, "
                 f"{r['collision_rate']:.1%} contact and {r['safety_intervention_rate']:.1%} safety interventions."
                 for r in measured)
    (DELIVERY / "PRESENTATION_SUMMARY.md").write_text("\n".join(lines) + "\n")
    subprocess.run([sys.executable, str(ROOT / "tools/indoor_report.py")], check=True)
    rows = [dict(kind="artifact", path=str(path)) for path in sorted(DELIVERY.rglob("*")) if path.is_file()]
    rows.extend(dict(kind="checkpoint", path=str(path)) for path in (DELIVERY / "best_model").glob("*") if path.is_file())
    write_csv(DELIVERY / "ARTIFACT_INDEX.csv", rows)


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "continue":
        raise SystemExit(continuation(int(sys.argv[2])))
    if mode == "select":
        select()
    elif mode == "safety":
        safety_figures()
    else:
        report()
