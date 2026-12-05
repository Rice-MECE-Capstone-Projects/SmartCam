"""Publish verified per-category feasibility videos from completed real Gazebo runs."""
import json
from pathlib import Path

from common import INDOOR_RESULTS, ROOT, atomic_json
from indoor import NAMES
from indoor_video import encode


def main():
    out = INDOOR_RESULTS
    base = out / "guarded_target_validation"
    delivery = out / "10_final_report" / "round2" / "validation_videos"
    delivery.mkdir(parents=True, exist_ok=True)
    grouped = {category: [] for category in NAMES}
    for ep in sorted(base.glob("*/*/episode.json")):
        row = json.loads(ep.read_text())
        if row.get("target_category") in grouped and row.get("predictions") and (ep.parent/"video_capture.json").is_file():
            grouped[row["target_category"]].append((ep.parent, row))
    videos, skipped = [], []
    for i, category in enumerate(NAMES, 1):
        candidates = grouped[category]
        name = f"{i:02d}_{category.replace(' ', '_')}_navigation.mp4"
        meta = delivery / Path(name).with_suffix(".json")
        if meta.is_file():
            videos.append(json.loads(meta.read_text()))
            continue
        if not candidates:
            skipped.append(category)
            continue
        path, row = min(candidates, key=lambda item: (
            item[1]["outcome"] != "success", item[0].parent.name != "paired_000100"))
        title = ("Paired-language SmolVLA validation" if path.parent.name == "paired_000100"
                 else "First-round SmolVLA validation")
        videos.append(encode(path, name, title, delivery))
    atomic_json(delivery/"VIDEO_MANIFEST.json", {"scope":"validation feasibility", "videos":videos,
                                                 "categories_without_recording":skipped})
    successes = [name for name, cases in grouped.items() if any(row["outcome"]=="success" for _, row in cases)]
    line = f"- Revised safety validation recorded autonomous success for {', '.join(successes) or 'no category'}."
    with (out/"TASK_STATUS.md").open("a") as stream:
        stream.write("\n"+line+" See guarded_target_validation/validation_results.json.\n")
    with (INDOOR_RESULTS/"PROJECT_MEMORY.md").open("a") as stream:
        stream.write(f"\n{line} [Validation results]({(base/'validation_results.json').relative_to(INDOOR_RESULTS)})\n")


if __name__ == "__main__":
    main()
