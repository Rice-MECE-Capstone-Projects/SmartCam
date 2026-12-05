"""Film one frozen checkpoint on four instructions in the same validation geometry."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from common import INDOOR_RESULTS, ROOT, atomic_json, digest
from indoor import NAMES
import run_indoor
from world import write_scene


def main():
    parent = INDOOR_RESULTS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=("paired", "braking", "development", "horizon"), default="paired")
    args = parser.parse_args()
    original = ROOT.with_name("indoor-worktree") / "worlds" / "indoor"
    suite, experiment, step = {
        "paired": ("shared_layout_validation", "paired_loss_smoke", 100),
        "braking": ("shared_layout_braking", "braking_smoke", 100),
        "development": ("shared_layout_development", "recovery_development", 600),
        "horizon": ("shared_layout_horizon", "recovery_horizon_development", 600),
    }[args.variant]
    output = parent / suite
    run_indoor.OUT = output
    checkpoint = parent / "05_checkpoints" / experiment / f"{step:06d}" / "model"
    entries = []
    for category in NAMES:
        name = "mixed_indoor_20000_" + category.replace(" ", "_")
        configuration = json.loads((original / name / "scene.json").read_text())
        if configuration["split"] != "validation":
            raise RuntimeError("shared-layout feasibility can only use validation scenes")
        configuration.update(task=f"Move to the {category}.", recording_view=True)
        destination = ROOT / "worlds" / suite / name
        if not destination.exists():
            write_scene(destination, configuration)
        entries.append(dict(configuration, course=suite))
    worlds = ROOT / "worlds" / suite
    hashes = {digest(worlds / row["scene"] / "room.world") for row in entries}
    starts = {tuple(row["spawn"]) for row in entries}
    if len(hashes) != 1 or len(starts) != 1:
        raise RuntimeError("the four command variants must share an identical world and spawn")
    frozen = dict(checkpoint=str(checkpoint), weights_sha256=digest(checkpoint / "model.safetensors"),
                 world_sha256=hashes.pop(), spawn=starts.pop(),
                 commands=[row["task"] for row in entries], category_order=list(NAMES),
                 scope="validation feasibility")
    evidence = output / "shared_layout_frozen.json"
    if evidence.exists() and json.loads(evidence.read_text()) != json.loads(json.dumps(frozen)):
        raise RuntimeError("cannot reuse a shared-layout suite with different frozen inputs")
    atomic_json(evidence, frozen)
    run_indoor.promote_safety(entries[0])
    outcomes = []
    for entry in entries:
        if digest(checkpoint / "model.safetensors") != frozen["weights_sha256"]:
            raise RuntimeError("checkpoint changed after freezing")
        report = run_indoor.episode(entry, "paired_000100_shared", "student", checkpoint, gui=True)
        fields = ("scene", "task", "target_category", "outcome", "predictions", "collision", "interventions",
                  "goal_distance_m", "goal_yaw_error_deg", "stop_dwell_s", "inference_s", "stop_status")
        outcomes.append({key: report.get(key) for key in fields})
        atomic_json(output / "shared_layout_results.json", {"frozen": frozen, "results": outcomes})


if __name__ == "__main__":
    main()
