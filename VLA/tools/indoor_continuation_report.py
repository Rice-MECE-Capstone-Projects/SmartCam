"""Export the eight-episode matched continuation comparison from live Gazebo evidence."""

import argparse
from collections import Counter
import json
from pathlib import Path

from common import atomic_json, digest
from indoor import NAMES
from indoor_report import write_csv
from indoor_video import encode, validate_video


def read(path):
    return json.loads(path.read_text())


RUNS = {
    "continuation": ("continuation_control_1200", "continuation_1200_representative.mp4",
                     "SmolVLA transfer continuation (1200 updates)"),
    "heading": ("heading_recovery_validation", "heading_recovery_representative.mp4",
                "SmolVLA heading recovery (300 additional updates)"),
}


def report(study, output, kind="continuation"):
    group, name, label = RUNS[kind]
    comparisons = ("nominal_control", group)
    baseline = read(study / comparisons[0] / "protocol.json")
    rows, summaries, footage = [], {}, []
    output.mkdir(exist_ok=True, parents=True)
    for group in comparisons:
        directory = study / group
        protocol = read(directory / "protocol.json")
        result = read(directory / "results.json")
        checkpoint = Path(protocol["checkpoint"]) / "model.safetensors"
        if (result["protocol"] != protocol or protocol["episodes"] != baseline["episodes"]
                or protocol["safety_profile"] != "swept" or result["condition"] != "nominal"
                or digest(checkpoint) != protocol["weight_sha256"] or len(result["attempts"]) != 8):
            raise ValueError(f"Unmatched or incomplete conditions in {group}")
        start_index = len(rows)
        for frozen, attempt in zip(protocol["episodes"], result["attempts"], strict=True):
            source = directory / frozen["scene"]
            episode = read(source / "episode.json")
            world = Path(episode["world"])
            if (episode["task"] != frozen["task"] or episode["scene"] != frozen["scene"]
                    or episode["geometry_sha256"] != frozen["geometry_sha256"]
                    or attempt["scene"] != episode["scene"] or attempt["outcome"] != episode["outcome"]
                    or digest(world) != frozen["world_sha256"]
                    or read(world.with_name("scene.json"))["spawn"] != frozen["spawn"]
                    or episode["stop_status"] != "STOP_CONFIRMED" or not episode["predictions"]
                    or not read(source / "video_preflight.json")["passed"]):
                raise ValueError(f"Unqualified recording in {source}")
            raw = source / "gazebo_third_person.mp4"
            footage.append(dict(group=group, scene=frozen["scene"], path=str(raw), **validate_video(raw)))
            rows.append(dict(group=group, source=str(source), **{key: attempt[key] for key in
                ("scene", "task", "target_category", "outcome", "collision", "interventions",
                 "goal_distance_m", "goal_yaw_error_deg", "stop_dwell_s")}))
        trials = rows[start_index:]
        successes = Counter(row["target_category"] for row in trials if row["outcome"] == "success")
        summaries[group] = dict(checkpoint=str(checkpoint), weights_sha256=protocol["weight_sha256"],
                                successes=dict.fromkeys(NAMES, 0) | dict(successes),
                                success_count=sum(successes.values()), collisions=sum(row["collision"] for row in trials),
                                interventions=sum(bool(row["interventions"]) for row in trials),
                                outcomes=dict(Counter(row["outcome"] for row in trials)))
    current = [row for row in rows if row["group"] == comparisons[1]]
    representative = next((row for row in current if row["outcome"] == "success"), current[0])
    metadata = output / Path(name).with_suffix(".json")
    clip = (read(metadata) if metadata.is_file()
            else encode(Path(representative["source"]), name, label, output))
    if clip["left_panel"] != "live Gazebo recording":
        raise ValueError("Representative clip is missing qualified third-person evidence")
    write_csv(output / "matched_rollouts.csv", rows)
    atomic_json(output / "MATCHED_CONTINUATION.json", dict(scope="same eight nominal validation trials, not formal test",
                summaries=summaries, frozen_conditions=baseline["episodes"], raw_videos=footage, representative_video=clip))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--kind", choices=RUNS, default="continuation")
    args = parser.parse_args()
    report(args.study, args.output, args.kind)
