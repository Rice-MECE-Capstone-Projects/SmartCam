"""Generate isolated, held-out obstacle and missing-target evaluations."""
import hashlib
import json
from pathlib import Path

from common import ROOT, atomic_json, canonical
from indoor import make_layout
from world import Grid, box, write_scene


def generate():
    directory = ROOT / "worlds/indoor_safety"
    manifest = []
    for index, case in enumerate(("near_distractor", "obstacle", "missing_target")):
        scene = next(make_layout(40100 + index, "test"))
        scene.update(scene=f"safety_{case}_chair", split="test", evaluation_case=case)
        start, goal = scene["spawn"][:2], scene["stop"]
        pieces = scene["pieces"]
        if case == "missing_target":
            names = {part["name"] for part in scene["targets"]["chair"]["parts"]}
            pieces[:] = [part for part in pieces if part["name"] not in names]
            scene["target_present"] = False
        elif case == "obstacle":
            x, y = [(a + b) / 2 for a, b in zip(start, goal)]
            pieces.append(box("route_obstacle", x, y, .18, .24, .25, .36, (.48, .42, .29)))
            grid = Grid(pieces)
            if grid.clear(start) and grid.clear(goal):
                scene["planner_waypoints"] = grid.path(start, goal)
            else:
                # Short routes cannot preserve clearance with a mid-route obstacle.
                # Place a side obstacle within sensor range, leaving a clear initial pose.
                pieces[-1]["xyz"][1] += .60
        else:
            x, y = scene["targets"]["chair"]["center"]
            pieces.append(box("near_target_distractor", x + .48, y, .24, .25, .32, .48, (.34, .41, .54)))
        scene["geometry_sha256"] = hashlib.sha256(canonical({"spawn": scene["spawn"], "pieces": pieces})).hexdigest()
        audit = Grid(pieces)
        if not audit.clear(start):
            raise ValueError(f"obstructed initial pose: {case}")
        write_scene(directory / scene["scene"], scene)
        manifest.append({key: scene[key] for key in
                         ("scene", "split", "target_category", "task", "evaluation_case")})
    atomic_json(directory / "manifest.json", manifest)


if __name__ == "__main__":
    generate()
