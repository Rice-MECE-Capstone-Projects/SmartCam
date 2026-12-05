"""Compare learned braking commands on the same stratified validation observations."""

from collections import defaultdict
import csv
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import torch

from common import INDOOR_RESULTS, CFG, IMAGE, ROOT, atomic_json, digest
from dataset import load
from indoor_action_phases import phase_masks
from policy import Policy


def stopped(action):
    return abs(action[0]) < CFG["stop_v_m_s"] and abs(action[1]) < CFG["stop_w_rad_s"]


def main():
    out = INDOOR_RESULTS
    checkpoints = out / "05_checkpoints"
    braking = checkpoints / "braking_smoke"
    audit = json.loads((braking / "action_phase_audit.json").read_text())
    dataset = load(out / "03_dataset/full/validation", CFG["chunk_size"])
    table = dataset.hf_dataset
    phases = phase_masks(table["action"], table["episode_index"])
    compare = {
        "paired": checkpoints / "paired_loss_smoke/000100/model",
        "brake_focused": braking / "000100/model",
    }
    rows = []
    for method, checkpoint in compare.items():
        model = Policy(checkpoint, "cuda")
        weights = digest(checkpoint / "model.safetensors")
        for index in audit["validation_frame_indices"]:
            sample = dataset[index]
            rgb = sample[IMAGE].permute(1, 2, 0).mul(255).round().byte().numpy()
            state = sample["observation.state"].tolist()
            teacher = sample["action"][0].tolist()
            torch.manual_seed(721 + index)
            action = model.predict(rgb, state, sample["task"])["action"]
            phase = next(key for key, mask in phases.items() if mask[index])
            rows.append(dict(method=method, weights_sha256=weights, validation_frame=index, phase=phase,
                             task=sample["task"], reference_v=teacher[0], reference_w=teacher[1],
                             predicted_v=action[0], predicted_w=action[1], stopped=stopped(action)))
        del model
        torch.cuda.empty_cache()
    output = out / "06_evaluation" / "braking_smoke"
    output.mkdir(parents=True, exist_ok=True)
    with (output / "matched_actions.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    by_phase = defaultdict(list)
    for row in rows:
        by_phase[(row["method"], row["phase"])].append(row)
    atomic_json(output / "matched_actions.json",
                [dict(method=method, phase=phase, frames=len(events),
                      stopped=int(sum(row["stopped"] for row in events)),
                      mean_absolute_v_error=float(np.mean([abs(r["predicted_v"] - r["reference_v"]) for r in events])),
                      mean_absolute_w_error=float(np.mean([abs(r["predicted_w"] - r["reference_w"]) for r in events])))
                 for (method, phase), events in sorted(by_phase.items())])


if __name__ == "__main__":
    main()
