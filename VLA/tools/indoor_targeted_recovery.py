"""Collect training-only recovery turns and recapture two archived VLA table cases."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import sys
from xml.etree import ElementTree as ET

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from common import CFG, ROOT, atomic_json, canonical, digest
from indoor import NAMES, make_layout
from indoor_round2 import eligible, freeze_group
from run_indoor import OUT, episode, promote_safety
from world import Grid, distance_to_piece, write_scene

SOURCE_COURSE = ROOT / "worlds" / "indoor_recovery"
COURSE = ROOT / "worlds" / "indoor_targeted_recovery"
CORPUS = OUT / "teacher_targeted_recovery"
RETAKES = OUT / "table_dual_view_retakes"
TABLE_CASES = ("living_room_30009_table", "office_30004_table")


def read(path):
    return json.loads(path.read_text())


def link(path, source):
    if not path.is_symlink():
        path.symlink_to(source, target_is_directory=True)
    if path.resolve(strict=True) != source.resolve(strict=True):
        raise ValueError(f"Unexpected existing source for {path}")


def recovery_variants():
    """Use new training seeds and place the robot near a target but facing off-axis."""
    variants = []
    anchors = ("table", "sofa", "table", "sofa", "table")
    for seed in range(71000, 71060):
        anchor = anchors[len(variants)]
        scenes = list(make_layout(seed, "train"))
        pieces = scenes[0]["pieces"]
        x, y = scenes[0]["targets"][anchor]["center"]
        side = 1 if len(variants) % 2 == 0 else -1
        start = (x - 1.22, y + side * .33)
        yaw = math.atan2(y - start[1], x - start[0]) + side * .78
        spawn = [*start, yaw]
        grid = Grid(pieces)
        if not grid.clear(start):
            continue
        geometry = sha256(canonical({"spawn": spawn, "pieces": pieces})).hexdigest()
        try:
            for scene in scenes:
                target = scene["targets"][scene["target_category"]]
                tx, ty = target["center"]
                bearing = math.atan2(ty - start[1], tx - start[0])
                offset = .45
                while True:
                    stop = [tx - offset * math.cos(bearing), ty - offset * math.sin(bearing)]
                    clearance = min(distance_to_piece(stop, p) for p in target["parts"])
                    if clearance >= .45 + CFG["footprint_radius_m"]:
                        break
                    offset += .01
                path = grid.path(start, stop)
                if math.dist(start, stop) < .28:
                    raise ValueError("Start is too close to the stop pose")
                scene.update(spawn=spawn, planner_waypoints=path, stop=stop, door={"yaw": bearing},
                             geometry_sha256=geometry, recovery_anchor=anchor, course=COURSE.name,
                             task=f"Move to the {scene['target_category']}.")
        except ValueError:
            continue
        variants.append(scenes)
        if len(variants) == len(anchors):
            return variants
    raise RuntimeError("Could not construct five safe recovery starts")


def prepare():
    audit = read(OUT / "03_dataset" / "recovery_v2" / "dataset_validation.json")
    source_rows = read(SOURCE_COURSE / "manifest.json")
    mapping = {row["scene"]: row for row in source_rows}
    training = [mapping[name] for name in audit["selected_layouts_by_split"]["train"]]
    family_counts = Counter(row["layout_family"] for row in training)
    # Retain complete four-language training families across all three room types.
    chosen = {family for kind in ("living_room", "office", "mixed_indoor")
              for family in sorted(name for name, count in family_counts.items()
                                   if count == 4 and name.startswith(kind))[-4:]}
    base = [row for row in training if row["layout_family"] in chosen]
    base += [mapping[name] for name in audit["selected_layouts_by_split"]["validation"]]
    if len(base) != 68:
        raise RuntimeError("Unexpected size of the audited replay subset")
    COURSE.mkdir(exist_ok=True)
    CORPUS.mkdir(exist_ok=True)
    for row in base:
        name = row["scene"]
        link(COURSE / name, SOURCE_COURSE / name)
        link(CORPUS / name, OUT / "teacher_recovery" / name)
    recovery = [scene for variants in recovery_variants() for scene in variants]
    held_geometry = {row["geometry_sha256"] for row in source_rows}
    held_seeds = {row["seed"] for row in source_rows}
    fields = ("scene", "seed", "split", "target_category", "geometry_sha256", "source_sha256",
              "layout_family", "task", "difficulty", "recovery_anchor", "course")
    entries = []
    for scene in recovery:
        if scene["geometry_sha256"] in held_geometry or scene["seed"] in held_seeds:
            raise RuntimeError("Recovery data overlaps the existing experiment")
        destination = COURSE / scene["scene"]
        if destination.exists():
            saved = read(destination / "scene.json")
            if any(canonical(saved[key]) != canonical(value) for key, value in scene.items()):
                raise RuntimeError(f"Recovery inputs changed for {destination}")
            scene = saved
            if digest(destination / "room.world") != scene["source_sha256"]["world"]:
                raise RuntimeError(f"Recovery world changed for {destination}")
        else:
            write_scene(destination, scene)
        entries.append({key: scene[key] for key in fields})
    manifest = base + entries
    path = COURSE / "manifest.json"
    if path.exists() and read(path) != manifest:
        raise RuntimeError("Recovery course was already frozen with different inputs")
    atomic_json(path, manifest)
    return entries


def collect():
    entries = prepare()
    promote_safety(entries[0])
    admissions = Counter()
    attempts = []
    for entry in entries:
        report = episode(entry, CORPUS.name, "teacher")
        directory = CORPUS / entry["scene"]
        admitted = eligible(directory, report)
        attempts.append(dict(scene=entry["scene"], category=entry["target_category"],
                             frames=report.get("frame_count"), outcome=report["outcome"], admitted=admitted))
        if admitted:
            admissions[entry["target_category"]] += 1
        atomic_json(CORPUS / "recovery_collection.json", dict(attempts=attempts, admitted_by_object=admissions))
    if any(admissions[category] < 3 for category in NAMES):
        raise RuntimeError(f"Insufficient quality-gated recovery data: {dict(admissions)}")


def without_gui(path):
    document = ET.parse(path)
    world = document.getroot().find("world")
    gui = world.find("gui")
    if gui is not None:
        world.remove(gui)
    ET.indent(document)
    return ET.tostring(document.getroot())


def retake():
    if not os.environ.get("DISPLAY"):
        raise RuntimeError("The isolated recording display is required")
    RETAKES.mkdir(exist_ok=True)
    frozen = read(OUT / "06_evaluation" / "frozen_selection.json")
    checkpoint = Path(frozen["checkpoint"])
    if digest(checkpoint / "model.safetensors") != frozen["weights_sha256"]:
        raise RuntimeError("First-round table weights no longer match the archived selection")
    entries = []
    for name in TABLE_CASES:
        original_report = read(OUT / "student_final" / name / "episode.json")
        original_world = Path(original_report["world"])
        scene = read(original_world.parent / "scene.json")
        if original_report["outcome"] != "success" or original_report["task"] != scene["task"]:
            raise RuntimeError(f"Missing verified original table case: {name}")
        scene.update(course=RETAKES.name, recording_view=True)
        destination = ROOT / "worlds" / RETAKES.name / name
        if not destination.exists():
            write_scene(destination, scene)
        new_world = destination / "room.world"
        if without_gui(original_world) != without_gui(new_world):
            raise RuntimeError(f"The recording world differs outside the GUI: {name}")
        recorded = read(destination / "scene.json")
        if any(recorded[key] != scene[key] for key in ("spawn", "task", "geometry_sha256")):
            raise RuntimeError(f"The recording spawn or instruction changed: {name}")
        entries.append(dict(scene, world_sha256=digest(new_world)))
    freeze_group(RETAKES / "protocol.json", entries, checkpoint, "historical_video_retake", TABLE_CASES)
    promote_safety(entries[0])
    for entry in entries:
        report = episode(entry, RETAKES.name, "student", checkpoint, gui=True)
        if report["outcome"] == "runtime_fault":
            episode(entry, RETAKES.name, "student", checkpoint, gui=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "collect", "retake"))
    args = parser.parse_args()
    {"prepare": prepare, "collect": collect, "retake": retake}[args.mode]()
