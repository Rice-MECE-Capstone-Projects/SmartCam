"""Build a new course with audited source episodes and perturbed recovery starts."""
import hashlib
import json
import math
import random
from pathlib import Path

from common import INDOOR_RESULTS, CFG, ROOT, atomic_json, canonical
from indoor import NAMES, TRAIN, make_layout
from world import Grid, box, distance_to_piece, write_scene


COURSE = ROOT / "worlds/indoor_recovery"


def changed_layout(seed, split):
    scenes = list(make_layout(seed, split))
    rng = random.Random(seed + 742)
    nominal = scenes[0]["spawn"]
    shape = seed % 5
    spawn = [nominal[0] + rng.uniform(-.44, .44), nominal[1] + rng.uniform(-.42, .42),
             nominal[2] + rng.uniform(-.92, .92)]
    pieces = scenes[0]["pieces"]
    if shape == 0:
        pieces = pieces + [box("recovery_low_obstacle", -.45, rng.choice((-.31, .31)), .18, .22, .25, .36,
                              (.43, .36, .36))]
    grid = Grid(pieces)
    if not grid.clear(spawn[:2]):
        raise ValueError("unsafe randomized start")
    geometry = hashlib.sha256(canonical({"spawn": spawn, "pieces": pieces})).hexdigest()
    for scene in scenes:
        target = scene["targets"][scene["target_category"]]
        x, y = target["center"]
        bearing = math.atan2(y - spawn[1], x - spawn[0])
        offset = .45
        while True:
            stop = [x - offset * math.cos(bearing), y - offset * math.sin(bearing)]
            if min(distance_to_piece(stop, p) for p in target["parts"]) >= .45 + CFG["footprint_radius_m"]:
                break
            offset += .01
        path = grid.path(spawn[:2], stop)
        if len(path) < 2 or math.dist(spawn[:2], stop) < .35:
            raise ValueError("uninformative randomized start")
        scene.update(spawn=spawn, pieces=pieces, geometry_sha256=geometry,
                     planner_waypoints=path, stop=stop, door={"yaw": bearing},
                     recovery_case="obstacle" if shape == 0 else "perturbed_start")
        scene["recording_view"] = split == "test"
    return scenes


def main():
    originals = ROOT / "worlds/indoor"
    out = INDOOR_RESULTS
    audit = json.loads((out / "03_dataset/full/dataset_validation.json").read_text())
    selection = {name for names in audit["selected_layouts_by_split"].values() for name in names}
    corpus = out / "teacher_recovery"
    corpus.mkdir(exist_ok=True)
    manifest = []
    COURSE.mkdir()
    for entry in json.loads((originals / "manifest.json").read_text()):
        if entry["scene"] not in selection:
            continue
        name = entry["scene"]
        (COURSE / name).symlink_to(originals / name)
        original = out / "teacher" / name
        if not (corpus / name).is_symlink():
            (corpus / name).symlink_to(original)
        if (corpus / name).resolve() != original:
            raise RuntimeError(f"unexpected teacher source for {name}")
        manifest.append(dict(entry, reused_certified_episode=True))
    for split, start, total in (("train", 50000, 39), ("validation", 60000, 5), ("test", 65000, 10)):
        accepted = 0
        for seed in range(start, start + 100):
            try:
                scenes = changed_layout(seed, split)
            except ValueError:
                continue
            for scene in scenes:
                scene["paired_test"] = split == "test" and accepted == 0
                if scene["paired_test"]:
                    scene["task"] = TRAIN[0].format(scene["target_category"])
                write_scene(COURSE / scene["scene"], scene)
                manifest.append({key: scene[key] for key in ("scene", "split", "seed", "layout_family",
                    "geometry_sha256", "target_category", "task", "difficulty", "source_sha256", "recovery_case", "paired_test")})
            accepted += 1
            if accepted == total:
                break
        if accepted != total:
            raise RuntimeError(f"insufficient layouts in {split}")
    atomic_json(COURSE / "manifest.json", manifest)
    print({split: sum(entry["split"] == split for entry in manifest) for split in ("train", "validation", "test")})


if __name__ == "__main__":
    main()
