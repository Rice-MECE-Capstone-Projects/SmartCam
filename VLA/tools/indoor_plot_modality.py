"""Summarize matched real-frame policy probes for presentation and auditing."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


MODES = {
    "different_instruction": "Different target word",
    "mismatched_rgb": "Mismatched real RGB",
    "zero_rgb": "Zero RGB",
}
NAMES = {
    "paired_loss_smoke": "Paired, 100 updates",
    "recovery_development": "Recovery, 600 updates",
    "recovery_horizon_development": "Horizon-paired, 600 updates",
}


def run(source):
    batches = defaultdict(list)
    with source.open(newline="") as stream:
        for row in csv.DictReader(stream):
            if row["mode"] in MODES:
                batches[row["checkpoint"], row["mode"]].append(row)
    checkpoints = list(dict.fromkeys(checkpoint for checkpoint, _ in batches))
    rows = [dict(checkpoint=checkpoint, mode=mode, probes=len(batches[checkpoint, mode]),
                 delta_v=mean(abs(float(r["delta_v"])) for r in batches[checkpoint, mode]),
                 delta_w=mean(abs(float(r["delta_w"])) for r in batches[checkpoint, mode]))
            for checkpoint in checkpoints for mode in MODES]
    output = source.parent
    with (output / "modality_deltas.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.2))
    width = .72 / len(checkpoints)
    for index, checkpoint in enumerate(checkpoints):
        positions = [i + (index - (len(checkpoints) - 1) / 2) * width for i in range(len(MODES))]
        label = NAMES.get(Path(checkpoint).parents[1].name, Path(checkpoint).name)
        selected = [r for r in rows if r["checkpoint"] == checkpoint]
        axes[0].bar(positions, [r["delta_v"] for r in selected], width, label=label)
        axes[1].bar(positions, [r["delta_w"] for r in selected], width, label=label)
    for axis, units in zip(axes, ("m/s", "rad/s")):
        axis.set(ylabel=f"Mean absolute action change ({units})",
                 xticks=range(len(MODES)), xticklabels=MODES.values())
        axis.tick_params(axis="x", labelrotation=14)
        axis.grid(axis="y", alpha=.20)
        axis.set_axisbelow(True)
    fig.suptitle("How policy actions respond to language and RGB ablations", fontsize=13)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(checkpoints), fontsize=8)
    fig.tight_layout(rect=(0, .10, 1, .90))
    for extension in ("png", "pdf"):
        fig.savefig(output / f"modality_deltas.{extension}", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    run(parser.parse_args().source)
