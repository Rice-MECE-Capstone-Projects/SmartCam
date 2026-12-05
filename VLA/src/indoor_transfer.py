"""Freeze the bounded transfer study, collect isolated teacher runs and validate models."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from common import INDOOR_RESULTS, ROOT, atomic_json, digest
from indoor import NAMES
from indoor_recovery_course import changed_layout
from indoor_round2 import eligible, freeze_group
import run_indoor
from world import robot_xml, write_scene

RESULTS = INDOOR_RESULTS
STUDY = RESULTS / "sim_to_real_20261203"
run_indoor.OUT = STUDY
COURSE = ROOT / "worlds/indoor_transfer_20261203"
REPLAY = STUDY / "teacher_transfer"
BASE_COURSE = ROOT.with_name("indoor-worktree") / "worlds"
BASELINE = RESULTS / "05_checkpoints/recovery_v2/003000/model"
ANCHOR = RESULTS / "06_evaluation/round2_frozen_selection.json"
DATASETS = ROOT / "worlds/indoor_transfer_replay_20261203"


def read(path):
    return json.loads(path.read_text())


def link(path, target):
    if path.is_symlink():
        if path.resolve() != target.resolve(strict=True):
            raise ValueError(f"Different replay source exists: {path}")
    else:
        path.symlink_to(target.resolve(strict=True), target_is_directory=True)


def fresh_rooms(count, seed, split):
    for current in range(seed, seed + 50):
        try:
            rooms = changed_layout(current, split)
        except ValueError:
            continue
        yield rooms
        count -= 1
        if not count:
            return
    raise RuntimeError(f"Insufficient new {split} geometry")


def materialize(scene):
    directory = COURSE / scene["scene"]
    if not directory.exists():
        write_scene(directory, scene)
    else:
        saved = read(directory / "scene.json")
        if saved["source_sha256"]["world"] != digest(directory / "room.world"):
            raise ValueError(f"Frozen world changed: {directory}")
        if {k: v for k, v in saved.items() if k != "source_sha256"} != json.loads(json.dumps(scene)):
            raise ValueError(f"Frozen scene changed: {directory}")
        scene = saved
    fields = ("scene", "split", "seed", "layout_family", "geometry_sha256", "target_category",
              "task", "difficulty", "source_sha256", "spawn", "condition")
    return {key: scene[key] for key in fields}


def prepare():
    COURSE.mkdir(exist_ok=True)
    REPLAY.mkdir(parents=True, exist_ok=True)
    DATASETS.mkdir(exist_ok=True)
    data = read(RESULTS / "03_dataset/recovery_v2/dataset_validation.json")
    base = BASE_COURSE / "indoor_recovery"
    base_manifest = read(base / "manifest.json")
    prior = BASE_COURSE / "indoor_targeted_recovery"
    targeted = read(RESULTS / "teacher_targeted_recovery/recovery_collection.json")
    targeted_names = {row["scene"] for row in targeted["attempts"] if row["admitted"]}
    existing = {key: set(data["selected_layouts_by_split"][key]) for key in ("train", "validation")}
    replay = []
    for course, source, selected in (
        (base, RESULTS / "teacher_recovery", existing["train"] | existing["validation"]),
        (prior, RESULTS / "teacher_targeted_recovery", targeted_names),
    ):
        for row in read(course / "manifest.json"):
            if row["scene"] in selected:
                link(DATASETS / row["scene"], course / row["scene"])
                link(REPLAY / row["scene"], source / row["scene"])
                replay.append(row)

    entries = []
    for split, rooms in (("train", fresh_rooms(3, 72000, "train")),
                         ("validation", fresh_rooms(2, 76000, "validation"))):
        for group in rooms:
            for scene in group:
                scene.update(condition="nominal", recording_view=True,
                             task=f"Move to the {scene['target_category']}.")
                if split == "train":
                    scene["teacher_profile"] = "progressive_braking"
                entry = materialize(scene)
                entries.append(entry)
                if split == "train":
                    link(DATASETS / scene["scene"], COURSE / scene["scene"])
                    replay.append(entry)

    for entry in [row for row in entries if row["split"] == "validation"][:4]:
        scene = read(COURSE / entry["scene"] / "scene.json")
        del scene["source_sha256"]
        scene.update(scene=scene["scene"] + "_stress", condition="visual_and_traction_stress",
                     light=scene["light"] * .85, wheel_traction_scale=.85)
        entries.append(materialize(scene))

    test = {row["geometry_sha256"] for row in base_manifest if row["split"] == "test"}
    train = {row["geometry_sha256"] for row in replay if row["split"] == "train"}
    validation = {row["geometry_sha256"] for row in entries if row["split"] == "validation"}
    known = {row["geometry_sha256"] for row in base_manifest}
    if train & test or validation & (train | known):
        raise ValueError("Transfer split has overlapping geometry")
    for path, content in ((COURSE / "manifest.json", entries), (DATASETS / "manifest.json", replay)):
        if path.is_file() and read(path) != content:
            raise ValueError(f"Frozen transfer manifest changed: {path}")
        atomic_json(path, content)
    atomic_json(STUDY / "course_audit.json", {
        "train_geometry_count": len(train), "new_validation_geometry_count": len(validation),
        "preserved_formal_test_geometry_count": len(test), "geometry_split_disjoint": True,
        "dataset_scope": dict(Counter(row["split"] for row in replay)),
        "stress": {"directional_light_multiplier": .85, "wheel_traction_multiplier": .85,
                   "physical_traction_calibration": "UNVERIFIED", "combined_stress": True},
        "world_manifest_sha256": digest(COURSE / "manifest.json"),
    })
    return entries


def record(mode, group, checkpoint=None, condition="nominal", film=False):
    entries = read(COURSE / "manifest.json")
    split = "train" if mode == "collect" else "validation"
    entries = [dict(row, course=COURSE.name, world_sha256=row["source_sha256"]["world"])
               for row in entries if row["split"] == split and row["condition"] == condition]
    target = STUDY / group
    target.mkdir(exist_ok=True)
    protocol = freeze_group(target / "protocol.json", entries, checkpoint, mode,
                            {row["scene"] for row in entries} if film else set())
    run_indoor.promote_safety(entries[0])
    source = "teacher" if mode == "collect" else "student"
    attempts = []
    for entry in entries:
        base = target / entry["scene"]
        result = run_indoor.episode(entry, group, source, checkpoint, gui=film)
        if result["outcome"] == "runtime_fault":
            result = run_indoor.episode(entry, group, source, checkpoint, gui=film)
        if (result.get("scene"), result.get("task"), result.get("geometry_sha256")) != (
                entry["scene"], entry["task"], entry["geometry_sha256"]):
            raise ValueError(f"Episode provenance changed: {base}")
        if (not result["motion_released"] or not result["paused"] or result["stop_status"] != "STOP_CONFIRMED"
                or result["outcome"] == "runtime_fault" or (source == "student" and not result["predictions"])):
            raise RuntimeError(f"Incomplete episode {base}")
        attempt = {key: result.get(key) for key in ("scene", "task", "target_category", "outcome",
                   "collision", "interventions", "nearest_target_category", "stop_dwell_s", "inference_s",
                   "goal_distance_m", "goal_yaw_error_deg", "completed_receive_age_s", "sim_age_on_result_delivery_s")}
        if mode == "collect":
            attempt["admitted"] = eligible(base, result)
            if attempt["admitted"]:
                link(REPLAY / entry["scene"], base)
        attempts.append(attempt)
        atomic_json(target / "results.json", {"condition": condition, "protocol": protocol, "attempts": attempts,
                    "robot_sha256": sha256(
                        robot_xml(.85 if condition != "nominal" else 1.).encode()).hexdigest()})
    if checkpoint and digest(checkpoint / "model.safetensors") != protocol["weight_sha256"]:
        raise ValueError("Checkpoint changed during validation")
    if mode == "collect":
        counts = Counter(row["target_category"] for row in attempts if row["admitted"])
        if any(counts[category] < 2 for category in NAMES):
            raise RuntimeError(f"Insufficient new credited teacher data: {counts}")


def select(model_a, model_b):
    frozen = read(ANCHOR)
    if digest(BASELINE / "model.safetensors") != frozen["weights_sha256"]:
        raise ValueError("The original formal checkpoint changed")
    metrics = {}
    for name in ("nominal_frozen", "nominal_control", "nominal_aligned"):
        data = read(STUDY / name / "results.json")
        attempts = data["attempts"]
        if len(attempts) != 8:
            raise ValueError(f"Incomplete validation {name}")
        successes = [row for row in attempts if row["outcome"] == "success"]
        metrics[name] = dict(checkpoint=data["protocol"]["checkpoint"], wins=len(successes),
                             targets=len({r["target_category"] for r in successes}),
                             collisions=sum(bool(r["collision"]) for r in attempts),
                             interventions=sum(bool(r["interventions"]) for r in attempts),
                             complete_language_switches=sum(all(r["outcome"] == "success" for r in attempts[i:i+4])
                                                            for i in (0, 4)))
    def rank(name):
        row = metrics[name]
        return (-row["complete_language_switches"], -row["targets"], -row["wins"],
                row["collisions"], row["interventions"], name != "nominal_frozen")
    winner = min(metrics, key=rank)
    # A tie keeps the original release. For stress testing the trained arms,
    # a tie selects the first-action hypothesis that this experiment tests.
    candidate = min(("nominal_aligned", "nominal_control"), key=rank)
    candidate_path = model_a if candidate == "nominal_control" else model_b
    if str(candidate_path.resolve()) != metrics[candidate]["checkpoint"]:
        raise ValueError("Unexpected candidate path")
    atomic_json(STUDY / "selection.json", dict(winner=winner, stress_candidate=candidate, metrics=metrics,
                historical_formal_model=str(BASELINE), previous_formal_test_reused_for_selection=False))
    print(candidate_path.resolve())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "collect", "validate", "select"))
    parser.add_argument("--group", default="teacher_fresh")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--condition", default="nominal", choices=("nominal", "visual_and_traction_stress"))
    parser.add_argument("--film", action="store_true")
    parser.add_argument("--control-model", type=Path)
    parser.add_argument("--aligned-model", type=Path)
    args = parser.parse_args()
    if args.mode == "prepare":
        prepare()
    elif args.mode == "select":
        select(args.control_model, args.aligned_model)
    else:
        record(args.mode, args.group, args.checkpoint, args.condition, args.film)
