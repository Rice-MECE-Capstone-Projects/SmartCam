#!/usr/bin/python3
"""Measure frozen-layout validation rollouts without inspecting test outcomes."""
import argparse
from collections import Counter
import json
from pathlib import Path

from update_capstone_reports import RESULTS, json_lines, load, strict_student_success


def choices(run):
    result = {}
    for folder in sorted(run.glob("select_*")):
        if not folder.is_dir():
            continue
        phases = {}
        for path in sorted(folder.glob("*/episode.json")):
            episode = load(path)
            phase = phases.setdefault(episode["difficulty"], Counter())
            phase[episode["outcome"]] += 1
            strict, reason = strict_student_success(path, episode)
            phase["strict_autonomous_success"] += int(strict is True)
            if reason and reason != episode["outcome"]:
                phase[reason] += 1
            phase["collisions"] += int(episode.get("collision") is True)
            phase["safety_interventions"] += episode.get("interventions", 0)
            intervention = episode.get("intervention_reason")
            if intervention:
                phase[f"intervention/{intervention}"] += 1
            timing = episode.get("inference_s")
            if timing:
                phase["max_episode_inference_p95_ms"] = max(phase["max_episode_inference_p95_ms"],
                                                            1e3 * timing["p95"])
            if episode.get("goal_distance_m", float("inf")) <= .30:
                phase["ended_within_goal_radius"] += 1
            if episode.get("stop_dwell_s", 0) >= 2:
                phase["held_model_stop_two_seconds"] += 1
            for row in json_lines(path.parent / "decisions.jsonl"):
                phase["decision_frames"] += 1
                rejection = row.get("rejection")
                if rejection:
                    phase[f"decision_rejection/{rejection}"] += 1
                if row.get("raw_action") is not None and row["raw_action"] != row.get("limited_action"):
                    phase["bounded_candidate_frames"] += 1
                reply = row.get("inference") or {}
                if reply.get("decoded_action") is not None and reply["decoded_action"] != reply.get("action"):
                    phase["model_action_space_mapping_frames"] += 1
        result[folder.name] = phases
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if Path(args.run).name != args.run or args.run.startswith("."):
        parser.error("invalid run ID")
    data = choices(RESULTS / args.run)
    result = {"run": args.run, "source": "validation_rollouts_only",
              "status": "MEASURED" if any(data.values()) else "NOT_TESTED", "candidates": data}
    rendered = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output:
        with args.output.open("x") as stream:
            stream.write(rendered)
    print(rendered, end="")


if __name__ == "__main__":
    main()
