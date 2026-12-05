"""Record per-object feasibility on archived validation-only layouts."""
import json
import math
from pathlib import Path

from common import INDOOR_RESULTS, ROOT, atomic_json, wrap
from indoor import NAMES
import run_indoor
from world import write_scene

original = ROOT.with_name("indoor-worktree") / "worlds/indoor"
main = INDOOR_RESULTS
run_indoor.OUT = main / "guarded_target_validation"
catalog = json.loads((original/"manifest.json").read_text())
entries = []
for category in NAMES:
    archive = [row for row in catalog if row["split"] == "validation" and row["target_category"] == category]
    scored = []
    for row in archive:
        state = json.loads((original/row["scene"]/"scene.json").read_text())
        turn = abs(wrap(state["door"]["yaw"] - state["spawn"][2]))
        distance = math.dist(state["spawn"][:2], state["stop"])
        scored.append((turn + .5*distance, row["scene"], state))
    chosen = min(scored)[2]
    chosen["recording_view"] = True
    path = ROOT/"worlds/guarded_target_validation"/chosen["scene"]
    if not path.exists():
        write_scene(path, chosen)
    entries.append(dict(chosen, course="guarded_target_validation"))
run_indoor.promote_safety(entries[0])
models = [
    ("formal_003000", main/"05_checkpoints/formal/003000/model"),
    ("paired_000100", main/"05_checkpoints/paired_loss_smoke/000100/model"),
]
results = []
for entry in entries:
    for group, checkpoint in models:
        outcome = run_indoor.episode(entry, group, "student", checkpoint, gui=True)
        results.append(dict(category=entry["target_category"], scene=entry["scene"], checkpoint=str(checkpoint),
                            method=group, predictions=outcome.get("predictions"), outcome=outcome["outcome"],
                            safety_intervention=outcome.get("intervention_reason"), collision=outcome.get("collision")))
        atomic_json(run_indoor.OUT/"validation_results.json", {"purpose":"feasibility validation, not final test", "results":results})
        if outcome["outcome"]=="success":
            break
