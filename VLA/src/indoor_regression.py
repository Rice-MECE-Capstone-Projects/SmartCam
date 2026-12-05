"""Paired live Gazebo regression using the archived collision scenario."""
import json
from pathlib import Path

from common import atomic_json, digest
from run_indoor import OUT, COURSE, episode, promote_safety


def main():
    manifest = json.loads((COURSE / "manifest.json").read_text())
    entry = next(item for item in manifest if item["scene"] == "mixed_indoor_20000_chair")
    promote_safety(entry)
    checkpoint = OUT / "05_checkpoints/pilot_100/000100/model"
    reports = {}
    for profile in ("legacy", "swept"):
        result = episode(entry, f"paired_guard_{profile}", "student", checkpoint, safety_profile=profile)
        if not result["motion_released"] or not result.get("predictions"):
            raise RuntimeError(f"{profile} run did not reach live VLA control")
        reports[profile] = {key: result[key] for key in ("outcome", "collision", "intervention_reason", "predictions", "stop_status")}
    atomic_json(OUT / "06_evaluation/paired_guard.json",
                dict(scene=entry["scene"], checkpoint=str(checkpoint),
                     checkpoint_sha256=digest(checkpoint / "model.safetensors"), results=reports))


if __name__ == "__main__":
    main()
