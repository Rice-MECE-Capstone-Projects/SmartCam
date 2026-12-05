"""Add four isolated teacher recovery starts to the audited transfer run."""
import hashlib
import json
import math

from common import CFG, ROOT, atomic_json, canonical
from indoor import NAMES
from indoor_recovery_course import changed_layout
from indoor_round2 import eligible
from indoor_transfer import STUDY, link
import run_indoor
from world import Grid, distance_to_piece, write_scene

COURSE = ROOT / "worlds/offline_heading_recovery_v2"
TRIALS = STUDY / "heading_recovery_teachers"
REPLAY = STUDY / "heading_recovery_replay"
BASE = ROOT / "worlds/indoor_transfer_replay_20261203"


def heading_scene(category, begin):
    for seed in range(begin, begin+80):
        try:
            scene = next(s for s in changed_layout(seed, "train") if s["target_category"] == category)
        except ValueError:
            continue
        grid = Grid(scene["pieces"])
        target = scene["targets"][category]
        x, y = target["center"]
        for ray in (-.45, .45, -.9, .95):
            ax, ay = math.cos(ray), math.sin(ray)
            distances = [i/50 for i in range(25, 120)]
            def clearance(i):
                return min(distance_to_piece((x-i*ax, y-i*ay), p) for p in target["parts"])-CFG["footprint_radius_m"]
            stop_i = next((i for i in distances if clearance(i) >= .45), None)
            start_i = next((i for i in distances if clearance(i) >= .95), None)
            if stop_i is None or start_i is None:
                continue
            stop = [x-stop_i*ax, y-stop_i*ay]
            spawn = [x-start_i*ax, y-start_i*ay, ray+(.90 if begin%2==0 else -.90)]
            path = grid.path(spawn[:2], stop) if grid.clear(spawn[:2]) else []
            if len(path) < 2 or math.dist(spawn[:2], stop) < .40:
                continue
            geometry = hashlib.sha256(canonical({"spawn":spawn,"pieces":scene["pieces"]})).hexdigest()
            return dict(scene, scene=f"heading_recovery_{seed}_{category.replace(' ', '_')}",
                        spawn=spawn, stop=stop, geometry_sha256=geometry, planner_waypoints=path,
                        door={"yaw":ray}, teacher_profile="progressive_braking",
                        recovery_case="approach_and_realign", task=f"Approach the {category}.")
    raise RuntimeError(f"No safe recovery start for {category}")


def prepare():
    COURSE.mkdir(exist_ok=True)
    REPLAY.mkdir(exist_ok=True)
    manifest = json.loads((BASE / "manifest.json").read_text())
    for row in manifest:
        name = row["scene"]
        link(COURSE / name, BASE / name)
        link(REPLAY / name, STUDY / "teacher_transfer" / name)
    fresh = []
    for category, seed in zip(NAMES, (81000, 81101, 81200, 81301), strict=True):
        scene = heading_scene(category, seed)
        directory = COURSE / scene["scene"]
        if not directory.exists():
            write_scene(directory, dict(scene))
        saved = json.loads((directory / "scene.json").read_text())
        if {k:v for k,v in saved.items() if k!="source_sha256"} != json.loads(json.dumps(scene)):
            raise RuntimeError("Frozen recovery scene changed")
        row = {key:saved[key] for key in ("scene","split","geometry_sha256","layout_family","target_category",
                                        "task","source_sha256","spawn","difficulty")}
        fresh.append(dict(row, seed=saved["seed"]))
    assert not {r["geometry_sha256"] for r in manifest} & {r["geometry_sha256"] for r in fresh}
    atomic_json(COURSE / "manifest.json", manifest+fresh)
    atomic_json(STUDY / "heading_recovery_course.json", fresh)
    return fresh


if __name__ == "__main__":
    rows = prepare()
    for row in rows:
        row["course"] = COURSE.name
    run_indoor.promote_safety(rows[0])
    evidence = []
    for row in rows:
        result = run_indoor.episode(row, TRIALS.name, "teacher")
        source = TRIALS / row["scene"]
        admitted = eligible(source, result)
        evidence.append(dict(scene=row["scene"], target=row["target_category"], admitted=admitted,
                             outcome=result["outcome"], source=str(source)))
        atomic_json(STUDY / "heading_recovery_teacher_audit.json", evidence)
        if admitted:
            link(REPLAY / row["scene"], source)
    if not all(row["admitted"] for row in evidence):
        raise SystemExit("Teacher recovery did not qualify; optimizer has not started")
