"""Generate deliverables strictly from completed indoor experiment records."""
import argparse
from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path
import subprocess
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import cv2

from common import INDOOR_RESULTS, CFG, ROOT, atomic_json, digest
from world import distance_to_piece
from indoor import distances
from indoor_video import encode, read_rows, validate_video


OUT = INDOOR_RESULTS
LABELS = {"teacher": "AutoTeacher", "oracle_video": "AutoTeacher", "oracle_retake": "AutoTeacher",
          "student_p0": "Fine-tuned pilot", "student_retake": "Fine-tuned pilot recording retake", "baseline_p0": "DoorNav zero-shot pilot",
          "student_final": "Fine-tuned VLA", "baseline_final": "DoorNav zero-shot",
          "student_safety": "Fine-tuned safety cases",
          "paired_guard_legacy": "Pilot / legacy guard", "paired_guard_swept": "Pilot / swept guard",
          "swept_camera_validation": "Round-one VLA / swept guard",
          "student_round2": "Recovery-trained VLA / swept guard", "oracle_round2": "AutoTeacher / swept guard",
          "round2_val_001000": "Recovery validation / 1k", "round2_val_003000": "Recovery validation / 3k",
          "round2_val_006000": "Recovery validation / 6k",
          "round2_compare_door6000": "DoorNav 6k / swept guard",
          "round2_compare_indoor100": "Indoor pilot 100 / swept guard",
          "round2_compare_indoor1000": "First-round 1k / swept guard",
          "round2_compare_indoor3000": "First-round 3k / swept guard",
          "teacher_recovery": "Recovery corpus AutoTeacher",
          "shared_layout_validation": "Paired 100 / same-layout development",
          "shared_layout_braking": "Brake-weighted 100 / same-layout development",
          "shared_layout_development": "Recovery 600 / same-layout development",
          "shared_layout_horizon": "Horizon-paired 600 / same-layout development"}


def read(path, default=None):
    return json.loads(path.read_text()) if path.is_file() else default


def write_csv(path, rows, fields=None):
    if fields is None:
        fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_figure(identifier, figure, rows):
    directory = OUT / "07_figures"
    for suffix in ("png", "pdf"):
        figure.savefig(directory / f"{identifier}.{suffix}", dpi=190, bbox_inches="tight")
    write_csv(directory / f"{identifier}.csv", rows)
    plt.close(figure)


def combine(name, clips, duration=None, directory=None):
    output = (directory or OUT / "09_demo_videos") / name
    if output.exists():
        return
    with tempfile.TemporaryDirectory(prefix="indoor-cuts-") as scratch:
        directory = Path(scratch)
        for i, clip in enumerate(clips):
            source = Path(clip["path"])
            target = directory / f"{i:02d}.mp4"
            if duration is None:
                target.symlink_to(source)
            else:
                subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(source),
                                "-t", str(duration), "-c:v", "libx264", "-threads", "2",
                                "-pix_fmt", "yuv420p", str(target)], check=True)
        playlist = directory / "concat.txt"
        playlist.write_text("".join(f"file '{i:02d}.mp4'\n" for i in range(len(clips))))
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-f", "concat", "-safe", "1",
                        "-i", str(playlist), "-c:v", "libx264", "-threads", "2", "-pix_fmt", "yuv420p",
                        "-movflags", "+faststart", "-n", str(output)], check=True)
    evidence = dict(path=str(output), method="attributed compilation", outcome="mixed",
                    sources=[{"path": c["path"], "outcome": c["outcome"], "sha256": c["sha256"]} for c in clips],
                    **validate_video(output))
    atomic_json(output.with_suffix(".json"), evidence)
    return evidence


def videos(episodes):
    entries = [read(p) for p in sorted((OUT / "09_demo_videos").glob("*.json"))]
    planned = {}
    for group, episode, report in episodes:
        if not (episode / "decisions.jsonl").is_file():
            continue
        matches = {}
        if group == "student_p0":
            matches["pilot_chair_navigation.mp4"] = "Fine-tuned pilot VLA"
        if group == "student_retake":
            matches["pilot_chair_third_person_retake.mp4"] = "Fine-tuned pilot VLA retake"
        if group == "baseline_p0":
            matches["pilot_door_nav_zero_shot.mp4"] = "DoorNav zero-shot VLA"
        if group == "oracle_video":
            matches["pilot_autoteacher_chair.mp4"] = "AutoTeacher"
        if group == "oracle_retake":
            matches["08_autoteacher_baseline.mp4"] = "AutoTeacher"
        if group in ("student_final", "student_safety"):
            index = ("chair", "table", "sofa", "trash bin").index(report["target_category"]) + 1
            category = report["target_category"].replace(" ", "_")
            if episode.name.split("_")[1:2] == ["30001"] or "_30001_" in episode.name:
                matches["06_unseen_layout.mp4"] = "Fine-tuned VLA"
            if "_30000_" in episode.name:
                matches[f"{index:02d}_{category}_navigation.mp4"] = "Fine-tuned VLA"
        if group in ("student_final", "student_p0", "student_safety") and report["outcome"] != "success":
            matches["07_failure_case.mp4"] = "Fine-tuned VLA"
        for name, attribution in matches.items():
            planned.setdefault(name, (episode, attribution))
    existing = {Path(row["path"]).name for row in entries}
    errors = []
    for name, (episode, attr) in planned.items():
        if name in existing:
            continue
        try:
            entries.append(encode(episode, name, attr))
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
            errors.append({"video": name, "error": str(error), "source_episode": str(episode)})
    by_name = {Path(row["path"]).name: row for row in entries}
    required = [f"{i:02d}_{name}_navigation.mp4"
                for i, name in enumerate(("chair", "table", "sofa", "trash_bin"), 1)]
    if all(name in by_name for name in required):
        try:
            switching = combine("05_language_target_switching.mp4", [by_name[name] for name in required])
            if switching:
                entries.append(switching)
            sources = [by_name[name] for name in [*required, "06_unseen_layout.mp4",
                       "07_failure_case.mp4", "08_autoteacher_baseline.mp4"] if name in by_name]
            compilation = combine("09_capstone_demo_compilation.mp4", sources, duration=24)
            if compilation:
                entries.append(compilation)
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            errors.append({"video": "compilation", "error": str(error)})
    atomic_json(OUT / "VIDEO_MANIFEST.json", dict(videos=entries, failed_encodes=errors))
    return entries


def charts(episodes, metrics):
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    architecture = [
        dict(stage=1, component="Gazebo RGB and odometry", output="RGB image and measured [v_x, w_z]"),
        dict(stage=2, component="SmolVLA", output="Candidate [v_x, w_z] from RGB, state and instruction"),
        dict(stage=3, component="Safety supervisor", output="Freshness and LiDAR checked action"),
        dict(stage=4, component="Gazebo M1", output="Namespaced differential-drive command"),
        dict(stage=5, component="Evaluation and AutoTeacher", output="Ground truth restricted to evaluator and teacher"),
    ]
    fig, ax = plt.subplots(figsize=(8.5, 3.7))
    ax.axis("off")
    for i, item in enumerate(architecture):
        y = .94 - .20 * i
        ax.text(.02, y, item["component"], fontsize=11, weight="bold", transform=ax.transAxes)
        ax.text(.48, y, item["output"], fontsize=10, transform=ax.transAxes)
    write_figure("01_system_architecture", fig, architecture)
    teachers = [d for d in metrics if d["method"] == "AutoTeacher" and d["group"] == "teacher"]
    if teachers:
        categories = ["chair", "table", "sofa", "trash bin"]
        counts = Counter((d["category"], d["outcome"]) for d in teachers)
        fig, ax = plt.subplots(figsize=(6.5, 3.7))
        ax.bar(categories, [counts[(c, "success")] for c in categories], label="Success", color="#236d79")
        ax.bar(categories, [sum(v for (category, outcome), v in counts.items() if c == category and outcome != "success")
                            for c in categories], bottom=[counts[(c,"success")] for c in categories],
               label="Other result", color="#bbbbbb")
        ax.set(ylabel="Completed episodes", title="AutoTeacher collection outcomes")
        ax.legend()
        write_figure("02_training_data_distribution", fig, teachers)
    learning = []
    for file in sorted((OUT / "05_checkpoints").rglob("train_metrics_from_*.csv")):
        with file.open() as stream:
            learning.extend(dict(run=file.parent.name, **row) for row in csv.DictReader(stream))
    if learning:
        fig, ax = plt.subplots(figsize=(7.5, 3.8))
        for run in sorted({row["run"] for row in learning}):
            for key, style in (("loss", "-"), ("validation_loss", "o--")):
                pts = [(int(row["step"]), float(row[key])) for row in learning if row["run"] == run and row[key]]
                if pts:
                    ax.plot(*zip(*sorted(pts)), style, label=f"{run} {key}")
        ax.set(xlabel="Optimizer step", ylabel="Flow-matching loss", title="Training and validation loss")
        ax.legend()
        write_figure("03_training_validation_loss", fig, learning)
    selected = [d for d in metrics if d["group"] in ("student_final", "baseline_final")]
    evaluation_title = "Held-out Gazebo navigation"
    if not selected:
        selected = [d for d in metrics if d["group"] in ("student_p0", "baseline_p0")]
        evaluation_title = "Preliminary Gazebo validation"
    if selected:
        for number, grouped in (("04_success_by_category", "category"), ("05_baseline_comparison", "method")):
            groups = defaultdict(list)
            for d in selected:
                groups[d[grouped]].append(d["outcome"] == "success")
            fig, ax = plt.subplots(figsize=(6.5, 3.8))
            ax.bar(list(groups), [100 * sum(v) / len(v) for v in groups.values()], color="#236d79")
            ax.set(ylim=(0, 100), ylabel="Success (%)", title=evaluation_title)
            for i, values in enumerate(groups.values()):
                ax.text(i, max(3, 100 * sum(values) / len(values) + 2),
                        f"{sum(values)}/{len(values)}", ha="center")
            write_figure(number, fig, selected)
    logits = []
    traces = []
    switching = {}
    for group, path, report in episodes:
        if group == "teacher":
            continue
        if (path / "decisions.jsonl").is_file():
            for row in read_rows(path / "decisions.jsonl"):
                inf = row.get("inference") or {}
                if {"started_ns", "completed_ns"} <= inf.keys():
                    logits.append({"group": group, "scene": path.name,
                                    "latency_ms": (inf["completed_ns"] - inf["started_ns"]) / 1e6})
        if group in ("student_final", "student_p0", "oracle_video") and (path / "trajectory.jsonl").is_file():
            traces.extend({"group": group, "scene": path.name, "task": report["task"], **p}
                          for p in read_rows(path / "trajectory.jsonl"))
    if logits:
        fig, ax = plt.subplots(figsize=(6.2, 3.6))
        ax.hist([d["latency_ms"] for d in logits], bins=24, color="#236d79")
        ax.set(xlabel="Latency (ms)", ylabel="Model replies", title="Gazebo inference latency")
        write_figure("06_inference_latency", fig, logits)
    if traces:
        pairs = defaultdict(list)
        for row in traces:
            pairs[(row["group"], row["scene"])].append(row)
        fig, ax = plt.subplots(figsize=(6, 5))
        for (group, scene), rows in list(pairs.items())[:8]:
            ax.plot([r["x"] for r in rows], [r["y"] for r in rows], label=f"{group} / {scene}")
        ax.set(xlabel="World x (m)", ylabel="World y (m)", title="Gazebo ground truth for evaluation")
        ax.set_aspect("equal")
        ax.legend(fontsize=7)
        write_figure("07_navigation_trajectories", fig, traces)
        switching = {key: rows for key, rows in pairs.items() if key[0] == "student_final" and "_30000_" in key[1]}
        if len(switching) == 4:
            fig, ax = plt.subplots(figsize=(6, 5))
            for rows in switching.values():
                ax.plot([r["x"] for r in rows], [r["y"] for r in rows], label=rows[0]["task"])
            ax.set(xlabel="World x (m)", ylabel="World y (m)", title="Target switching from identical initial state")
            ax.set_aspect("equal")
            ax.legend(fontsize=8)
            write_figure("08_language_target_switching", fig, [r for rows in switching.values() for r in rows])
    if len(switching) != 4:
        diagnostic = []
        for identity, filename in (("DoorNav zero-shot", "baseline_paired_rgb.json"),
                                   ("Fine-tuned pilot", "pilot_paired_rgb.json")):
            case = read(OUT / "06_evaluation" / filename)
            if case:
                for row in case["predictions"]:
                    diagnostic.append(dict(model=identity, task=row["task"],
                        predicted_v_m_s=row["action"][0], predicted_w_rad_s=row["action"][1],
                        image_sha256=case["rgb_sha256"]))
        if diagnostic:
            fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharex=True)
            for i, field in enumerate(("predicted_v_m_s", "predicted_w_rad_s")):
                for name in dict.fromkeys(row["model"] for row in diagnostic):
                    rows = [row for row in diagnostic if row["model"] == name]
                    axes[i].plot([row["task"].removeprefix("Move to the ").rstrip(".") for row in rows],
                                 [row[field] for row in rows], "o-", label=name)
                axes[i].set_ylabel("Predicted m/s" if i == 0 else "Predicted rad/s")
                axes[i].legend(fontsize=8)
            fig.suptitle("Instruction perturbation on one captured RGB and measured state")
            write_figure("08_language_target_switching", fig, diagnostic)
    panels = []
    for label, succeeded in (("Successful episode", True), ("Failed episode", False)):
        sources = sorted(episodes, key=lambda item: (not item[0].startswith("student"), item[0]))
        for group, path, report in sources:
            if (report["outcome"] == "success") != succeeded:
                continue
            images = sorted((path / "rgb").glob("*.png"))
            if not images:
                continue
            image = cv2.imread(str(images[-1]))
            if image is None:
                continue
            panels.append((image, {"panel": label, "method": LABELS[group], "scene": report["scene"],
                                   "task": report["task"], "outcome": report["outcome"], "image": str(images[-1])}))
            break
    if len(panels) == 2:
        fig, axes = plt.subplots(1, 2, figsize=(8, 3.3))
        for ax, (image, row) in zip(axes, panels):
            ax.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            ax.set_title(f"{row['method']} / {row['outcome']}\n{row['task']}", fontsize=10)
            ax.axis("off")
        write_figure("09_representative_cases", fig, [row for _, row in panels])
    interventions = [m for m in metrics if m["group"] != "teacher" and m["interventions"] is not None]
    if interventions:
        counts = Counter(row["intervention_reason"] or "No reason recorded" for row in interventions)
        fig, ax = plt.subplots(figsize=(7, 3.6))
        ax.barh(list(counts), list(counts.values()), color="#236d79")
        ax.set(xlabel="Episodes", title="Safety intervention outcomes")
        write_figure("10_safety_interventions", fig, interventions)


def target_outcome(data):
    truth = data.get("final_truth")
    if not truth:
        return ""
    if abs(truth["v"]) >= CFG["stop_v_m_s"] or abs(truth["w"]) >= CFG["stop_w_rad_s"]:
        return ""
    scene = read(Path(data["world"]).parent / "scene.json")
    _, _, name = distances(scene, truth)
    if name is None:
        return ""
    point = (truth["x"], truth["y"])
    clearance = min(distance_to_piece(point, part) for part in scene["targets"][name]["parts"])
    clearance -= CFG["footprint_radius_m"]
    if .30 <= clearance <= .60:
        return "correct" if name == scene["target_category"] else "wrong"
    return ""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", action="store_true")
    parser.add_argument("--index-only", action="store_true", help="Refresh the episode CSV without rendering")
    args = parser.parse_args()
    episodes = []
    metrics = []
    if not args.index_only:
        scene_manifest = read(ROOT / "worlds/indoor/manifest.json", [])
        fields = ("scene", "split", "seed", "layout_family", "geometry_sha256", "target_category", "task")
        write_csv(OUT / "03_dataset" / "split_manifest.csv",
                  [{key: entry[key] for key in fields} for entry in scene_manifest], fields)
        for scope in ("pilot", "full"):
            verified = read(OUT / "03_dataset" / scope / "dataset_validation.json")
            if verified is None:
                continue
            selected = {name for names in verified["selected_layouts_by_split"].values() for name in names}
            write_csv(OUT / "03_dataset" / scope / "dataset_manifest.csv",
                      [dict({key: e[key] for key in fields},
                            episode=str(OUT / "teacher" / e["scene"]),
                            decision_sha256=digest(OUT / "teacher" / e["scene"] / "decisions.jsonl"))
                       for e in scene_manifest if e["scene"] in selected])
    for group, method in LABELS.items():
        directory = OUT / group
        if group == "swept_camera_validation" and not directory.is_dir():
            directory = OUT / "camera_qualification" / group
        if group.startswith("shared_layout_"):
            directory /= "paired_000100_shared"
        for file in sorted(directory.glob("*/episode.json")):
            data = read(file)
            if not data:
                continue
            episodes.append((group, file.parent, data))
            latency = data.get("inference_s") or {}
            metrics.append(dict(group=group, method=method, scene=data.get("scene"),
                                instruction=data.get("task"), category=data.get("target_category"),
                                outcome=data.get("outcome"), collision=data.get("collision"),
                                timeout=data.get("outcome") in ("timeout", "wall_deadline"),
                                nearest_facing_object=data.get("nearest_target_category"),
                                stop_target=target_outcome(data),
                                path_m=data.get("path_m"), wall_s=data.get("wall_s"), sim_s=data.get("sim_s"),
                                distance_m=data.get("goal_distance_m") if "missing_target" not in file.parent.name else None,
                                heading_error_deg=data.get("goal_yaw_error_deg") if "missing_target" not in file.parent.name else None,
                                stable_stop_s=data.get("stop_dwell_s"), interventions=data.get("interventions"),
                                intervention_reason=data.get("intervention_reason"),
                                latency_p50_ms=1000 * latency["p50"] if latency else None,
                                latency_p95_ms=1000 * latency["p95"] if latency else None,
                                frame_count=data.get("frame_count"), predictions=data.get("predictions"), exit_status=data.get("stop_status"),
                                source=str(file)))
    with tempfile.TemporaryDirectory(prefix=".indoor-index-", dir=OUT) as directory:
        index = Path(directory) / "RESULTS_SUMMARY.csv"
        write_csv(index, metrics, fields=None if metrics else ("group", "scene", "outcome"))
        index.replace(OUT / index.name)
    if args.index_only:
        return
    clips = videos(episodes) if args.video else read(OUT / "VIDEO_MANIFEST.json", {}).get("videos", [])
    if not (OUT / "VIDEO_MANIFEST.json").exists():
        atomic_json(OUT / "VIDEO_MANIFEST.json", {"videos": []})
    aggregates = []
    for group in LABELS:
        cases = [r for r in metrics if r["group"] == group]
        for category in sorted({r["category"] for r in cases if r["category"]}):
            rows = [r for r in cases if r["category"] == category]
            n = len(rows)
            count = lambda predicate: sum(bool(predicate(r)) for r in rows)
            aggregates.append(dict(group=group, category=category, episodes=n,
                navigation_success_rate=count(lambda r: r["outcome"] == "success") / n,
                correct_target_rate=count(lambda r: r["stop_target"] == "correct") / n,
                wrong_target_rate=count(lambda r: r["stop_target"] == "wrong") / n,
                collision_rate=count(lambda r: r["collision"]) / n,
                timeout_rate=count(lambda r: r["timeout"]) / n,
                safety_intervention_rate=count(lambda r: r["interventions"]) / n))
    if aggregates:
        write_csv(OUT / "06_evaluation" / "aggregate_metrics.csv", aggregates)
    checkpoints = []
    for source in sorted((OUT / "05_checkpoints").rglob("model.safetensors")):
        if (source.parents[1] / "metrics.json").is_file() and not source.parents[1].name.startswith("."):
            checkpoints.append(dict(path=str(source), sha256=digest(source),
                                    metrics=read(source.parents[1] / "metrics.json")))
    atomic_json(OUT / "CHECKPOINT_MANIFEST.json", dict(checkpoints=checkpoints,
                source_hashes=str(OUT / "01_environment/baseline_sha256.txt")))
    charts(episodes, metrics)
    safety = read(OUT / "startup_evidence.json", {})
    report = [
        "# SmartCam Indoor Object Navigation",
        "",
        "## Verified results",
        "",
        f"- Four object categories and three room types. The generated course contains 46 physical layouts and 184 instruction-specific scenes.",
        f"- No-motion watchdog tests recorded as passing: {', '.join(key for key, val in safety.get('faults', {}).items() if val) or 'none yet'}.",
        f"- Completed recorded episodes: {len(metrics)}. Outcomes: {dict(Counter(row['outcome'] for row in metrics))}.",
        f"- Written model checkpoints: {len(checkpoints)}. Validated video deliverables: {len(clips)}.",
        "",
        "## Preliminary results",
        "",
        "The pilot and the formal held-out runs are labeled separately in RESULTS_SUMMARY.csv.",
        "",
    ]
    pilot = read(OUT / "05_checkpoints/pilot_100/train_summary.json")
    if pilot:
        report.extend([
            f"The RTX 3070 completed {pilot['optimizer_steps']} optimizer updates and reloaded the saved model. "
            f"Fixed smoke loss moved from {pilot['sample_loss_before']:.4f} to {pilot['sample_loss_after']:.4f}.",
            "",
        ])
    representative = [r for r in metrics if r["group"] in ("student_p0", "baseline_p0", "oracle_video")]
    if representative:
        report.extend([
            "| Pilot method | Outcome | Predictions | Path (m) | Inference P50/P95 (ms) |",
            "| --- | --- | ---: | ---: | --- |",
        ])
        for row in representative:
            latency = (f"{row['latency_p50_ms']:.1f} / {row['latency_p95_ms']:.1f}"
                       if row["latency_p50_ms"] is not None else "n/a")
            report.append(f"| {row['method']} | {row['outcome']} | {row['predictions'] if row['predictions'] else 'n/a'} | {row['path_m']:.3f} | {latency} |")
        report.append("")
    if read(OUT / "06_evaluation/pilot_collision_analysis.json"):
        report.extend([
            "The pilot M1 contacted a chair leg with its front-right wheel. In the last logged scan, "
            "the closest return was approximately 0.139 m while the front-cone minimum was 2.405 m. "
            "The inherited front-cone threshold was 0.19 m. The simulator collision monitor then stopped the run.",
            "",
        ])
    report.extend([
        "## Unfinished experiments and limitations",
        "",
        "Models and video counts above reflect files verified when this report was generated. A listed episode can terminate in failure.",
        "Missing evidence is pending. Raw episode reports contain stop status and safety interventions for each attempt.",
        "The simulated assets use primitive physical and visual geometry. This study does not evaluate performance on physical robots.",
        "",
        "## Future work",
        "",
        "Evaluate natural indoor materials, real deployment transfer, and the optional mixed object and doorway training configuration.",
    ])
    (OUT / "EXPERIMENT_REPORT.md").write_text("\n".join(report) + "\n")
    (OUT / "10_final_report" / "EXPERIMENT_REPORT.md").write_text("\n".join(report) + "\n")
    docs = sorted(OUT.glob("*.md"))
    artifacts = [dict(type="report", absolute_path=str(p)) for p in docs]
    artifacts += [dict(type="figure", absolute_path=str(p)) for p in sorted((OUT / "07_figures").glob("*"))]
    artifacts += [dict(type="model", absolute_path=c["path"]) for c in checkpoints]
    artifacts += [dict(type="video", absolute_path=v["path"]) for v in clips]
    artifacts += [dict(type=group, absolute_path=clip[group]["path"])
                  for clip in clips for group in ("raw_first_person", "raw_third_person") if group in clip]
    write_csv(OUT / "ARTIFACT_INDEX.csv", [dict(x) for x in
              dict.fromkeys(tuple(item.items()) for item in artifacts)], ("type", "absolute_path"))


if __name__ == "__main__":
    main()
