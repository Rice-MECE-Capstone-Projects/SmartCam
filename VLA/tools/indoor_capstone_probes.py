"""Summarize same-RGB/state target-noun probes across the local checkpoints."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from indoor import NAMES
from indoor_capstone_summary import figure


def checkpoint_name(path):
    path = Path(path)
    experiment = path.parents[1].name
    folders = {
        "candidate": "DoorNav",
        "formal": "Indoor, round 1",
        "recovery_v2": "Indoor, round 2",
        "pilot_100": "Indoor pilot",
        "pilot_resume_check": "Pilot resume audit",
        "paired_loss_smoke": "Paired pilot",
        "braking_smoke": "Brake ablation",
        "recovery_development": "Recovery development",
        "recovery_horizon_development": "Horizon ablation",
        "targeted_recovery_20261203": "Targeted recovery",
    }
    return f"{folders[experiment]} / {int(path.parent.name):,}"


def probes(source):
    groups = defaultdict(list)
    with source.open(newline="") as stream:
        for row in csv.DictReader(stream):
            groups[(row["checkpoint"], row["rgb_path"], row["phase_fraction"])].append(row)
    target_nouns = {f"Move to the {name}." for name in NAMES}
    models = defaultdict(list)
    for (checkpoint, rgb, _), inputs in groups.items():
        # The pilot resume directory may alias its source checkpoint. Exact
        # duplicate records represent the same probe with the same final action.
        inputs = [dict(record) for record in dict.fromkeys(tuple(row.items()) for row in inputs)]
        names = [item for item in inputs if item["mode"] in ("correct", "different_instruction")]
        if (len(names) != 4 or {item["task"] for item in names} != target_nouns
                or {item["rgb_input"] for item in names} != {rgb} or len({item["sha256"] for item in inputs}) != 1
                or len({(item["observed_v"], item["observed_w"]) for item in inputs}) != 1):
            raise ValueError(f"Invalid matched counterfactual group for {checkpoint}")
        models[checkpoint].extend(inputs)
    for checkpoint, inputs in models.items():
        mode_groups = {mode: [item for item in inputs if item["mode"] == mode]
                       for mode in ("different_instruction", "mismatched_rgb", "zero_rgb")}
        if [len(mode_groups[mode]) for mode in mode_groups] != [36, 12, 12]:
            raise ValueError(f"Incomplete action probe set for {checkpoint}")
        for mode, rows in mode_groups.items():
            yield dict(checkpoint=checkpoint, label=checkpoint_name(checkpoint), sha256=rows[0]["sha256"],
                       mode=mode, probe_count=len(rows), delta_v_m_s=mean(abs(float(row["delta_v"])) for row in rows),
                       delta_w_rad_s=mean(abs(float(row["delta_w"])) for row in rows))


def plot(source, output):
    points = list(probes(source))
    model_labels = list(dict.fromkeys(row["label"] for row in points))
    count = len(model_labels)
    fig, axes = plt.subplots(1, 2, figsize=(11, max(3.7, .45 * count)), sharey=True, layout="constrained")
    positions = np.arange(count)
    for axis, key, units in zip(axes, ("delta_v_m_s", "delta_w_rad_s"), ("m/s", "rad/s"), strict=True):
        for mode, description, color, marker in (
            ("different_instruction", "Target noun only", "#1A6F63", "o"),
            ("mismatched_rgb", "Mismatched real RGB", "#926FA5", "v"),
            ("zero_rgb", "Zero RGB", "#B97526", "s"),
        ):
            axis.scatter([row[key] for row in points if row["mode"] == mode], positions,
                         color=color, marker=marker, label=description, alpha=.9, s=22)
        axis.set(xlabel=f"Mean absolute change ({units})", yticks=positions, yticklabels=model_labels)
        axis.grid(axis="x", alpha=.25)
    axes[0].invert_yaxis()
    axes[1].legend(fontsize=8, loc="best")
    fig.suptitle("SmolVLA action sensitivity on fixed Gazebo validation observations")
    figure(output, "all_checkpoint_language_and_rgb_sensitivity", fig, points)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("probes_csv", type=Path)
    parser.add_argument("figures", type=Path)
    args = parser.parse_args()
    plot(args.probes_csv, args.figures)
