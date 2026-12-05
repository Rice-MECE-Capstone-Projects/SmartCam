"""Build the presentation audit from frozen Gazebo protocols and terminal evidence."""
from collections import Counter, defaultdict
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import subprocess

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import INDOOR_RESULTS, ROOT, atomic_json, canonical, digest
from indoor import NAMES
from indoor_round2_report import verified_trials
from indoor_stop_diagnosis import plot_episode, samples, summarize

RESULTS = INDOOR_RESULTS
PALETTE = ("#22716C", "#607AA1", "#B47835", "#9B524C")


def read(path):
    return json.loads(path.read_text())


def csv_rows(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def figure(output, name, fig, data):
    fig.savefig(output / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(output / f"{name}.pdf", bbox_inches="tight")
    csv_rows(output / f"{name}.csv", data)
    plt.close(fig)


def structural_geometry(scene):
    # The scene geometry ID also includes spawn. Check collision geometry alone.
    pieces = sorted(canonical({key: value for key, value in piece.items()
                               if key not in ("color", "name")}) for piece in scene["pieces"])
    return sha256(b"\n".join(pieces)).hexdigest()


def audit_split(trials, delivery):
    corpus = RESULTS / "teacher_recovery"
    manifest = ROOT / "worlds" / "indoor_recovery"
    report_path = RESULTS / "03_dataset" / "recovery_v2" / "dataset_validation.json"
    report = read(report_path)
    train, validation = (report["selected_layouts_by_split"][split] for split in ("train", "validation"))
    splits = {
        "train": [(corpus / name, manifest / name / "scene.json") for name in train],
        "validation": [(corpus / name, manifest / name / "scene.json") for name in validation],
        "test": [(source, Path(row["world"]).parent / "scene.json") for source, row in trials],
    }
    seen = {}
    rows = []
    images = {}
    overlaps = set()
    for split, paths in splits.items():
        for source, scene_path in paths:
            scene = read(scene_path)
            geometry = structural_geometry(scene)
            previous = seen.setdefault(geometry, split)
            if previous != split or scene["split"] != split:
                raise RuntimeError(f"Split leakage in structural room geometry: {scene_path}")
            for frame in sorted((source / "rgb").glob("*.png")):
                key = digest(frame)
                origin = images.setdefault(key, (split, str(frame)))
                if origin[0] != split:
                    overlaps.add((*origin, split, str(frame)))
            rows.append(dict(split=split, scene=scene["scene"], category=scene["target_category"],
                             layout=scene["layout_family"], geometry_sha256=scene["geometry_sha256"],
                             collision_geometry_sha256=geometry, instruction=scene["task"], source=str(source)))
    csv_rows(delivery / "SPLIT_GEOMETRY_AUDIT.csv", rows)
    result = dict(dataset_sha256=digest(report_path), structural_collision_geometry_disjoint=True,
                  corpus={split: dict(episodes=len(paths), layouts=len({row["layout"] for row in rows
                                  if row["split"] == split})) for split, paths in splits.items()},
                  unique_png_hashes=len(images), cross_split_identical_png_pairs=len(overlaps))
    atomic_json(delivery / "SPLIT_AUDIT.json", result)
    if overlaps:
        csv_rows(delivery / "EXACT_RGB_OVERLAPS.csv", [dict(origin_split=a, origin=b, duplicate_split=c, duplicate=d)
                                                   for a, b, c, d in sorted(overlaps)])
    return report, result


def reentry(trace):
    bands = []
    for row in trace:
        in_band = row["distance_ok"] and row["heading_ok"] and row["facing"] == row["category"]
        if not bands or bands[-1][0] != in_band:
            bands.append((in_band, row["t"], row["t"]))
        else:
            bands[-1] = (in_band, bands[-1][1], row["t"])
    return any(a[0] and a[2] - a[1] >= .23 and not b[0] and c[0] and c[2] - c[1] >= .23
               and c[1] - a[2] >= .50 for a, b, c in zip(bands, bands[1:], bands[2:]))


def results(student, figures):
    episode_rows, traces, latencies = [], [], []
    applied_commands = 0
    for directory, row in student:
        trace = list(samples(directory / "episode.json"))
        summary = summarize(trace)
        episode_rows.append(dict(scene=row["scene"], category=row["target_category"], instruction=row["task"],
                                 outcome=row["outcome"], collision=row["collision"], interventions=row["interventions"],
                                 accepted_stop_s=row["stop_dwell_s"], reentered_aligned_band=reentry(trace),
                                 **summary, evidence=str(directory / "episode.json")))
        with (directory / "trajectory.jsonl").open() as stream:
            for line in stream:
                point = json.loads(line)
                traces.append(dict(scene=row["scene"], category=row["target_category"], outcome=row["outcome"],
                                   sim_s=point["elapsed_sim_s"], x_m=point["x"], y_m=point["y"],
                                   yaw_rad=point["yaw"], linear_m_s=point["v"], angular_rad_s=point["w"]))
        with (directory / "decisions.jsonl").open() as stream:
            for line in stream:
                record = json.loads(line)
                timing = record.get("inference") or {}
                if record["action_source"] != "student":
                    raise ValueError(f"Unexpected control source in {directory}")
                if any(abs(value) > 1e-8 for value in record["applied_action"]):
                    if not timing or record["applied_action"] != record["limited_action"]:
                        raise ValueError(f"Applied motion is not attributable to the policy in {directory}")
                    applied_commands += 1
                if "started_ns" in timing and "completed_ns" in timing:
                    latencies.append(dict(scene=row["scene"], category=row["target_category"],
                                          latency_ms=(timing["completed_ns"] - timing["started_ns"]) / 1e6))
    categories = [dict(category=name, episodes=len(scope),
                       **{outcome: sum(row["outcome"] == outcome for row in scope)
                          for outcome in ("success", "timeout", "safety_intervention", "assisted_arrival")},
                       collision=sum(row["collision"] is True for row in scope),
                       aligned_in_band=sum(row["aligned_to_target_in_band"] > 0 for row in scope),
                       unassisted_low_speed_in_band=sum(row["stable_actions_in_band"] > 0 for row in scope),
                       reentered_aligned_band=sum(row["reentered_aligned_band"] for row in scope))
                  for name in NAMES for scope in [[row for row in episode_rows if row["category"] == name]]]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True, layout="constrained")
    ix = np.arange(len(NAMES))
    label = [name.title() for name in NAMES]
    for offset, key, description, color in zip(
            (-.23, 0, .23), ("aligned_in_band", "unassisted_low_speed_in_band", "success"),
            ("Aligned in range", "Low-speed sample in range", "Accepted stop"), PALETTE, strict=False):
        axes[0].bar(ix + offset, [row[key] for row in categories], width=.22, label=description, color=color)
    baseline = np.zeros(len(NAMES))
    for key, title, color in zip(("success", "timeout", "safety_intervention", "collision"),
                                 ("Success", "Timeout", "Safety intervention", "Collision"), PALETTE, strict=True):
        values = [row[key] for row in categories]
        axes[1].bar(ix, values, bottom=baseline, label=title, color=color, width=.65)
        baseline += values
    for axis, title in zip(axes, ("Autonomous stop progression", "Formal test outcomes"), strict=True):
        axis.set(title=title, xticks=ix, xticklabels=label, ylim=(0, 11))
        axis.legend(fontsize=7, loc="upper left")
    axes[0].set_ylabel("Episodes per target (10 scheduled)")
    figure(figures, "formal_outcomes_and_stopping", fig, categories)
    csv_rows(figures / "formal_episode_diagnostics.csv", episode_rows)
    csv_rows(figures / "all_formal_navigation_trajectories.csv", traces)
    centers = np.array([row["latency_ms"] for row in latencies])
    percentiles = np.percentile(centers, (50, 95, 99))
    fig, axis = plt.subplots(figsize=(7, 3.5), layout="constrained")
    axis.hist(centers, bins=40, color=PALETTE[0])
    for p, value, color in zip((50, 95, 99), percentiles, PALETTE[1:], strict=True):
        axis.axvline(value, linewidth=1.3, color=color, label=f"P{p} = {value:.1f} ms")
    axis.set(title="SmolVLA model inference across 40 formal tests", xlabel="Model request to reply (ms)",
             ylabel="Logged model responses")
    axis.legend()
    figure(figures, "formal_inference_latency", fig, latencies)
    return categories, episode_rows, len(centers), percentiles, applied_commands


def report(delivery):
    delivery.mkdir(parents=True, exist_ok=True)
    figures = delivery / "figures"
    figures.mkdir(exist_ok=True)
    student, protocol = verified_trials("student_round2", "test", 40)
    teacher, oracle = verified_trials("oracle_round2", "oracle", 40)
    selection = read(RESULTS / "06_evaluation" / "round2_frozen_selection.json")
    comparable = ("scene", "task", "geometry_sha256", "world_sha256", "spawn")
    if [[e[k] for k in comparable] for e in protocol["episodes"]] != [
            [e[k] for k in comparable] for e in oracle["episodes"]]:
        raise ValueError("The student and reference schedules differ")
    if protocol["weight_sha256"] != selection["weights_sha256"]:
        raise ValueError("The tested weights do not match the frozen selection")
    reference_successes = sum(row["outcome"] == "success" and not row["collision"] for _, row in teacher)
    dataset, audit = audit_split(student, delivery)
    categories, _, reply_count, percentiles, applied_commands = results(student, figures)
    successful_sofa = next(directory for directory, row in student
                           if row["target_category"] == "sofa" and row["outcome"] == "success")
    example = list(samples(successful_sofa / "episode.json"))
    plot_episode(example, figures, scope="formal test")
    example_name = f"{example[0]['scene']}_stop_diagnosis"
    csv_rows(figures / f"{example_name}.csv", example)
    total = {key: sum(row[key] for row in categories) for key in categories[0] if key != "category"}
    p50, p95, p99 = (float(value) for value in percentiles)
    selection_path = RESULTS / "06_evaluation" / "round2_frozen_selection.json"
    atomic_json(delivery / "FORMAL_METRICS.json", dict(total=total, categories=categories,
                latency_ms=dict(n=reply_count, p50=p50, p95=p95, p99=p99),
                nonzero_commands_matching_bounded_model_action=applied_commands,
                selection=str(selection_path), test_protocol_sha256=digest(RESULTS / "student_round2" / "protocol.json")))
    lines = [
        "# SmartCam Indoor Object Navigation",
        "",
        "## Frozen Gazebo evaluation",
        "",
        f"The selected recovery-round SmolVLA checkpoint achieved **{total['success']}/40** autonomous successes "
        f"({total['success']/40:.1%}), {total['collision']}/40 contacts, {total['timeout']}/40 timeouts and "
        f"{total['safety_intervention']}/40 safety interventions. AutoTeacher completed {reference_successes}/40 matched trials as "
        "a simulator reference using the planned route and simulator truth. The VLA received RGB, English text "
        "and measured odometry and controlled the simulated robot through the independent swept safety gate.",
        f"All {applied_commands:,} logged nonzero commands applied in the student rollouts matched the bounded "
        "model action for that decision.",
        "",
        "| Target | Tests | Successful | Timed out | Safety interventions | Contacts | Aligned in range |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in categories:
        lines.append(f"| {row['category'].title()} | {row['episodes']} | {row['success']} | {row['timeout']} | "
                     f"{row['safety_intervention']} | {row['collision']} | {row['aligned_in_band']} |")
    lines.extend([
        "",
        "Success required the nearest facing object to match the instruction, 0.30–0.60 m of surface clearance, "
        "at most 20° heading error, and a two-second autonomous stop with policy and measured velocities "
        "below 0.02 m/s and 0.05 rad/s. The original no-contact and no-assistance requirements and the "
        "500 ms watchdog remained in effect. All 40 test episode records confirm a controlled simulator shutdown.",
        "",
        "## Model selection and data",
        "",
        "| Recovery updates | Validation success | Validation loss | Validation contacts |",
        "| ---: | ---: | ---: | ---: |",
    ])
    for candidate in selection["validation"]:
        lines.append(f"| {candidate['step']:,} | {candidate['successes']}/8 | {candidate['validation_loss']:.4f} | "
                     f"{candidate['collisions']} |")
    lines.extend([
        "",
        f"The 3,000-update model was frozen before test because its held-out closed-loop result ranked first. "
        f"Its weights SHA-256 is `{selection['weights_sha256']}`.",
        "",
        f"The audited data contained {dataset['counts']['train']} training trajectories "
        f"({dataset['splits']['train']['frames']:,} RGB/action frames) and {dataset['counts']['validation']} validation "
        f"trajectories ({dataset['splits']['validation']['frames']:,} frames). Ten unseen test layouts supplied "
        "ten trials per object. The course included 36 trials using two instruction templates held out from "
        "recovery-round training. The split audit found disjoint collision geometry even after excluding spawn, "
        f"object name and color, with {audit['cross_split_identical_png_pairs']} cross-split exact PNG matches.",
        "",
        "## Target switching, stopping and timing",
        "",
        "The four literal commands in the fixed-world sequence shared the identical geometry, start pose and "
        "checkpoint. All four timed out. A separate 600-update development model completed the chair case in a "
        "validation layout. Its otherwise matched table, sofa and trash-bin trials timed out. The first formal "
        "round had two genuine table successes under an older protocol. The second-round table and chair counts "
        "remain zero. Results from the two test rounds and development validation should be reported separately.",
        "",
        f"The formal decision audit found {total['aligned_in_band']}/40 episodes with at least one sample aligned to "
        f"the requested target within range. {total['unassisted_low_speed_in_band']} episodes also had both a "
        f"low-speed command and low measured speed there. {total['reentered_aligned_band']} left that band and "
        "subsequently re-entered it for multiple samples. These traces diagnose approach and stopping. They "
        "provide observational evidence of re-entry after drift within a trial. The recorded data do not establish "
        "robust recovery after arbitrary perturbations.",
        "",
        f"Across {reply_count:,} logged model replies, request-to-reply latency was {p50:.1f} ms at P50, "
        f"{p95:.1f} ms at P95 and {p99:.1f} ms at P99. The hardware was the lab RTX 3070.",
        "",
    ])
    interpretation = delivery / "evidence" / "RESULT_INTERPRETATION.md"
    if interpretation.is_file():
        lines.extend([interpretation.read_text().strip(), ""])
    lines.extend([
        "## Reproduction and artifacts",
        "",
        "- [Formal scores and latency](FORMAL_METRICS.json)",
        "- [Stop and failure figure](figures/formal_outcomes_and_stopping.pdf)",
        f"- [Measured autonomous sofa stop](figures/{example_name}.pdf)",
        "- [All simulated test trajectories](figures/all_formal_navigation_trajectories.csv)",
        "- [Per-episode stop diagnostics](figures/formal_episode_diagnostics.csv)",
        "- [Dataset split evidence](SPLIT_GEOMETRY_AUDIT.csv)",
        "- [Video source and checksum manifest](videos/VIDEO_MANIFEST.json)",
        "- [Local procedure](REPRODUCE.md)",
    ])
    (delivery / "FINAL_REPORT.md").write_text("\n".join(lines) + "\n")
    with (delivery / "ORIGINAL_DOORNAV_SHA256_VERIFICATION.txt").open("w") as checksums:
        subprocess.run(["sha256sum", "-c", str(RESULTS / "01_environment" / "baseline_sha256.txt")],
                       check=True, stdout=checksums)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    report(parser.parse_args().output.resolve())
