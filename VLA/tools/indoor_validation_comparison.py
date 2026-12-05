"""Compare models on the unchanged eight-episode held-out validation protocol."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import atomic_json
from indoor import NAMES
from indoor_capstone_summary import csv_rows, figure
from indoor_round2_report import verified_trials

SUITES = (
    ("Recovery / 1,000", "round2_val_001000"),
    ("Recovery / 2,000", "recovery_002000_validation_20261203"),
    ("Recovery / 3,000", "round2_val_003000"),
    ("Recovery / 6,000", "round2_val_006000"),
    ("Targeted / +600", "targeted_validation_20261203"),
)


def build(output):
    summaries, episodes = [], []
    condition = None
    for label, group in SUITES:
        cases, protocol = verified_trials(group, "validate", 8)
        frozen = [{key: value for key, value in entry.items() if key != "film"} for entry in protocol["episodes"]]
        if condition is not None and frozen != condition:
            raise ValueError(f"Scene, task, start or world changed in {group}")
        condition = frozen
        counts = Counter(episode["outcome"] for _, episode in cases)
        successes = Counter(episode["target_category"] for _, episode in cases if episode["outcome"] == "success")
        layouts = defaultdict(list)
        for directory, record in cases:
            layouts[record["geometry_sha256"]].append(record["outcome"])
            episodes.append(dict(label=label, group=group, scene=record["scene"], category=record["target_category"],
                                 instruction=record["task"], outcome=record["outcome"],
                                 distance_m=record["goal_distance_m"], heading_deg=record["goal_yaw_error_deg"],
                                 dwell_s=record["stop_dwell_s"], collision=record["collision"],
                                 interventions=record["interventions"], report=str(directory / "episode.json")))
        summaries.append(dict(label=label, group=group, checkpoint=protocol["checkpoint"],
                              weights_sha256=protocol["weight_sha256"], successes=counts["success"],
                              timeouts=counts["timeout"], collisions=sum(record["collision"] for _, record in cases),
                              interventions=sum(bool(record["interventions"]) for _, record in cases),
                              categories_reached=len(successes),
                              complete_switches=sum(all(item == "success" for item in layout) for layout in layouts.values()),
                              **{name.replace(" ", "_"): successes[name] for name in NAMES}))
    csv_rows(output / "matched_validation_episodes.csv", episodes)
    atomic_json(output / "MATCHED_VALIDATION_COMPARISON.json", {"models": summaries, "conditions": condition})
    fig, axis = plt.subplots(figsize=(8.8, 4), layout="constrained")
    positions = np.arange(len(summaries))
    cumulative = np.zeros(len(positions))
    for name, color in zip(NAMES, ("#217A74", "#6284A6", "#9866A1", "#BF7B34"), strict=True):
        counts = [row[name.replace(" ", "_")] for row in summaries]
        axis.bar(positions, counts, bottom=cumulative, width=.55, label=name.title(), color=color)
        cumulative += counts
    axis.set(xticks=positions, xticklabels=[row["label"] for row in summaries], yticks=range(9), ylim=(0, 8),
             ylabel="Successful trials out of eight", title="Independent closed-loop validation by target")
    axis.legend(loc="upper left", ncol=4, fontsize=8)
    figure(output / "figures", "closed_loop_validation_by_model", fig, summaries)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("delivery", type=Path)
    build(parser.parse_args().delivery.resolve())
