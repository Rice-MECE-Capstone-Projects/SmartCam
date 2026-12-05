"""Measure target diversity from the passed rows of a frozen teacher audit."""
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
import sys

from common import INDOOR_RESULTS, ROOT, atomic_json, wrap
from world import distance_to_piece


def main(audit_path):
    audit = json.loads(audit_path.read_text())
    result = INDOOR_RESULTS
    worlds = ROOT / "worlds" / "indoor_recovery"
    rows = []
    groups = defaultdict(set)
    for entry in audit["episodes"]:
        if entry["status"] != "PASS":
            continue
        scene = json.loads((worlds / entry["scene"] / "scene.json").read_text())
        x, y, yaw = scene["spawn"]
        goal = scene["target_category"]
        tx, ty = scene["targets"][goal]["center"]
        surfaces = {category: min(distance_to_piece((x, y), piece) for piece in item["parts"])
                    for category, item in scene["targets"].items()}
        closest = min(surfaces, key=surfaces.get)
        heading = math.degrees(wrap(math.atan2(ty-y, tx-x)-yaw))
        groups[scene["geometry_sha256"]].add(goal)
        rows.append(dict(scene=entry["scene"], category=goal, start_surface_m=surfaces[goal], start_bearing_deg=heading,
                         start_nearest_category=closest, requested_not_nearest=goal != closest,
                         layout_sha256=scene["geometry_sha256"], frames=entry["frames"]))
    dest = result / "03_dataset" / "recovery_coverage_snapshot"
    dest.mkdir(exist_ok=True)
    with (dest / "coverage.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    counts = Counter(row["category"] for row in rows)
    atomic_json(dest / "coverage.json", dict(audit=str(audit_path), admitted_episodes=len(rows), categories=counts,
                requested_not_nearest=sum(row["requested_not_nearest"] for row in rows),
                left_20deg=sum(row["start_bearing_deg"] >= 20 for row in rows),
                right_20deg=sum(row["start_bearing_deg"] <= -20 for row in rows),
                multi_instruction_layouts=sum(len(categories) >= 2 for categories in groups.values()),
                four_instruction_layouts=sum(len(categories) == 4 for categories in groups.values()),
                min_target_surface_m=min(row["start_surface_m"] for row in rows),
                max_target_surface_m=max(row["start_surface_m"] for row in rows)))


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
