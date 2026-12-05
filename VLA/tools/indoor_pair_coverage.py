"""Audit how many same-layout teacher pairs differ only after the first command."""
from collections import Counter, defaultdict
import csv
from itertools import combinations
import json
from pathlib import Path
import sys

from common import INDOOR_RESULTS, CFG, ROOT, atomic_json


def command_difference(a, b):
    return abs(a[0] - b[0]) >= .045 or abs(a[1] - b[1]) >= .12


def main(path):
    frozen = json.loads(path.read_text())
    course = ROOT / "worlds" / "indoor_recovery"
    groups = defaultdict(list)
    for entry in frozen["episodes"]:
        if entry["split"] != "train":
            continue
        scene = json.loads((course / entry["scene"] / "scene.json").read_text())
        directory = Path(entry["source"])
        commands = [json.loads(line)["applied_action"]
                    for line in (directory / "decisions.jsonl").read_text().splitlines()[:CFG["chunk_size"]]]
        groups[(scene["geometry_sha256"], tuple(scene["spawn"]))].append((scene["target_category"], commands))

    pairs = []
    for (geometry, _), entries in groups.items():
        for (first, a), (second, b) in combinations(sorted(entries), 2):
            overlap = list(zip(a, b))
            first_difference = next((i for i, (x, y) in enumerate(overlap) if command_difference(x, y)), None)
            pairs.append(dict(geometry=geometry, category_a=first, category_b=second, overlapping_actions=len(overlap),
                              first_difference_tick=first_difference, included_by_first_action=first_difference == 0,
                              later_difference=first_difference is not None and first_difference > 0))
    output = INDOOR_RESULTS / "03_dataset" / "recovery_development_snapshot"
    with (output / "language_pair_coverage.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(pairs[0]))
        writer.writeheader()
        writer.writerows(pairs)
    by_class = Counter((p["category_a"], p["category_b"]) for p in pairs if p["later_difference"])
    atomic_json(output / "language_pair_coverage.json",
                dict(snapshot=str(path), same_world_spawn_pairs=len(pairs),
                     divergent_first_action=sum(p["included_by_first_action"] for p in pairs),
                     later_divergence=sum(p["later_difference"] for p in pairs),
                     later_divergence_by_pair={f"{a} / {b}": count for (a, b), count in sorted(by_class.items())}))


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
