"""Compare real validation rollouts only when their frozen scene and commands match."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import atomic_json, digest
from indoor_stop_diagnosis import samples, summarize


CONDITIONS = ("world_sha256", "spawn", "category_order", "commands", "scope")
LABELS = {
    "shared_layout_validation": "Paired, 100 updates",
    "shared_layout_braking": "Brake-weighted, 100 updates",
    "shared_layout_development": "Recovery, 600 updates",
    "shared_layout_horizon": "Horizon-paired, 600 updates",
}


def plot_comparison(rows, categories, output):
    runs = dict.fromkeys(row["suite"] for row in rows)
    width = .78 / len(runs)
    fig, (approach, stopping) = plt.subplots(2, 1, figsize=(8.4, 6.8), sharex=True)
    for number, run in enumerate(runs):
        trials = [row for row in rows if row["suite"] == run]
        positions = [i + (number - (len(runs) - 1) / 2) * width for i in range(len(categories))]
        bars = approach.bar(positions, [row["nearest_surface_m"] for row in trials], width,
                            label=LABELS.get(run, run), zorder=3)
        stopping.bar(positions, [row["stable_actions_in_band"] for row in trials], width,
                     color=bars.patches[0].get_facecolor(), zorder=3)
    approach.axhspan(.30, .60, color="#2A7566", alpha=.12, label="Frozen distance band")
    approach.set(ylabel="Closest distance to target surface (m)",
                 title="Closed-loop validation in the same Gazebo layout")
    approach.legend(fontsize=8, ncol=2)
    stopping.set(ylabel="Aligned, unassisted stop samples",
                 xticks=range(len(categories)), xticklabels=[name.title() for name in categories],
                 xlabel="Object named in the instruction")
    for axis in (approach, stopping):
        axis.grid(axis="y", alpha=.20, zorder=0)
    fig.text(.5, .01,
             "Distance is evaluation-only. Stop samples also satisfy the frozen heading and velocity limits.",
             ha="center", fontsize=8)
    fig.tight_layout(rect=(0, .04, 1, 1))
    for extension in ("png", "pdf"):
        fig.savefig(output / f"matched_shared_layout.{extension}", dpi=200)
    plt.close(fig)


def compare(suites, output):
    rows = []
    reference_conditions = None
    for suite in suites:
        manifest = suite / "shared_layout_results.json"
        data = json.loads(manifest.read_text())
        frozen, trials = data["frozen"], data["results"]
        conditions = {key: frozen[key] for key in CONDITIONS}
        if reference_conditions is None:
            reference_conditions = conditions
        if conditions != reference_conditions:
            raise ValueError(f"{suite.name} did not share the frozen validation conditions")
        if [row["task"] for row in trials] != frozen["commands"]:
            raise ValueError(f"{suite.name} does not have four completed commanded episodes")
        if [row["target_category"] for row in trials] != frozen["category_order"]:
            raise ValueError(f"{suite.name} did not measure the frozen target categories")
        if digest(Path(frozen["checkpoint"]) / "model.safetensors") != frozen["weights_sha256"]:
            raise ValueError(f"{suite.name} checkpoint no longer matches the frozen hash")
        for trial in trials:
            if trial["stop_status"] != "STOP_CONFIRMED" or not trial["predictions"]:
                raise ValueError(f"{suite.name} has an unqualified {trial['target_category']} rollout")
            episode = suite / "paired_000100_shared" / trial["scene"] / "episode.json"
            stop = summarize(list(samples(episode)))
            rows.append(dict(suite=suite.name, manifest=str(manifest), episode=str(episode),
                             weights_sha256=frozen["weights_sha256"], instruction=trial["task"],
                             category=trial["target_category"], outcome=trial["outcome"],
                             success=trial["outcome"] == "success", collision=trial["collision"],
                             safety_interventions=trial["interventions"],
                             distance_m=trial["goal_distance_m"], heading_deg=trial["goal_yaw_error_deg"],
                             dwell_s=trial["stop_dwell_s"], predictions=trial["predictions"],
                             inference_p50_ms=trial["inference_s"]["p50"] * 1000,
                             inference_p95_ms=trial["inference_s"]["p95"] * 1000, **stop))
    output.mkdir(parents=True, exist_ok=True)
    temporary = output / ".matched_shared_layout.csv.tmp"
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(output / "matched_shared_layout.csv")
    atomic_json(output / "matched_shared_layout.json", dict(conditions=reference_conditions, results=rows))
    plot_comparison(rows, reference_conditions["category_order"], output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suites", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    compare(args.suites, args.output)


if __name__ == "__main__":
    main()
