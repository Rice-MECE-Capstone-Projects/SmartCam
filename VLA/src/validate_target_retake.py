"""Retake an observed successful table layout and qualify bin feasibility."""
import json
import math

from common import INDOOR_RESULTS, ROOT, atomic_json, wrap
import run_indoor
from world import write_scene

out = INDOOR_RESULTS
primary = ROOT.with_name("indoor-worktree") / "worlds"
run_indoor.OUT = out / "guarded_target_retake"
reference = json.loads((out / "guarded_target_validation/validation_results.json").read_text())
completed = {r["category"] for r in reference["results"] if r["outcome"] == "success"}
references = []
if "table" not in completed:
    for name in ("office_30004_table", "living_room_30009_table"):
        references.append(("table", primary/"indoor"/name, out/"05_checkpoints/formal/003000/model"))
if "trash bin" not in completed:
    course = primary/"indoor_recovery"
    roster = json.loads((course/"manifest.json").read_text())
    choices = []
    for item in roster:
        if item["split"] != "validation" or not item.get("recovery_case") or item["target_category"] != "trash bin":
            continue
        path = course/item["scene"]
        scene = json.loads((path/"scene.json").read_text())
        score = abs(wrap(scene["door"]["yaw"]-scene["spawn"][2])) + .6*math.dist(scene["spawn"][:2],scene["stop"])
        choices.append((score,path))
    for _, path in sorted(choices)[:2]:
        references.append(("trash bin",path,out/"05_checkpoints/paired_loss_smoke/000100/model"))
jobs = []
for category, source, checkpoint in references:
    scene = json.loads((source/"scene.json").read_text())
    scene["recording_view"] = True
    world = ROOT/"worlds/guarded_target_retake"/scene["scene"]
    if not world.exists():
        write_scene(world,scene)
    jobs.append((category, dict(scene,course="guarded_target_retake"), checkpoint))
results = []
if jobs:
    run_indoor.promote_safety(jobs[0][1])
for category, scene, checkpoint in jobs:
    if category in completed:
        continue
    record = run_indoor.episode(scene,"validation_or_recording_retake","student",checkpoint,gui=True)
    if record["outcome"] == "success":
        completed.add(category)
    results.append(dict(category=category,scene=scene["scene"],outcome=record["outcome"],checkpoint=str(checkpoint),
                        collision=record.get("collision"),predictions=record.get("predictions"),split=scene["split"]))
    atomic_json(run_indoor.OUT/"retake_results.json", {"protocol":"validation feasibility or explicit legacy recording retake","results":results})
