"""Compare the two entry semantics using one frozen model and one recorded observation."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
import torch

KIT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KIT / "deployment"))
sys.path.insert(0, str(KIT / "src"))
from gateway import FRAME
from indoor_contract import REPLAY, TASKS
from physical_adapter import Sample, observation
from physical_shadow_model import PhysicalShadowService
from policy import Policy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--episode", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    lines = (args.episode / "decisions.jsonl").read_text().splitlines()
    row = json.loads(lines[len(lines) // 3])
    measured = json.loads((args.episode / "sensor_samples.jsonl").read_text().splitlines()[row["frame_id"]])
    if measured["odom_twist"] != row["state"]:
        raise ValueError("Missing measured odometry provenance")
    with Image.open(args.episode / row["image"]) as source:
        rgb = np.asarray(source.convert("RGB"))
    policy = Policy(args.checkpoint, "cuda")
    def gpu():
        return {"allocated_bytes": torch.cuda.memory_allocated(), "peak_allocated_bytes": torch.cuda.max_memory_allocated()}

    check = PhysicalShadowService(
        lambda pixels, state, task: policy.predict(np.frombuffer(pixels, np.uint8).reshape(rgb.shape), state, task),
        gpu, mode=REPLAY,
    )
    # Warm the exact policy before measuring parity under the 500 ms replay bound.
    policy.predict(rgb, row["state"], row["task"])
    front = min(value for i, value in enumerate(measured["ranges"])
                if value is not None and math.isfinite(value) and value > 0 and abs(math.remainder(
                    measured["angle_min"] + i * measured["angle_increment"], math.tau)) < math.pi / 6)
    results = []
    for seq, task in enumerate(TASKS.values(), 1):
        torch.manual_seed(173)
        reference = policy.predict(rgb, row["state"], task)
        torch.manual_seed(173)
        now = time.monotonic_ns()
        samples = (Sample(1, now, "rgb", None), Sample(1, now, FRAME, row["state"]),
                   Sample(1, now, "lidar_frame", front))
        response = check.observe(observation(check.health(), seq, samples, rgb, now, task=task, input_scope=REPLAY))
        diagnostic = response.get("diagnostic_prediction")
        if diagnostic is None or response.get("applied_action") != [0., 0.]:
            raise ValueError(f"Replay contract failed: {response}")
        if not np.allclose(reference["action"], diagnostic["model_action"], rtol=0, atol=1e-6):
            raise ValueError(f"Prediction parity failed for {task}")
        results.append({"task": task, "gazebo_model_action": reference["action"],
                        "shadow_model_action": diagnostic["model_action"], "physical_applied_action": [0., 0.]})
    args.output.write_text(json.dumps(dict(status="PASS", scope="same-recorded-Gazebo-input parity, no live hardware",
                                   checkpoint=str(args.checkpoint), frame_source=str(args.episode / row["image"]),
                                   input_sha256=sha256(rgb.tobytes()).hexdigest(), measured_state=row["state"],
                                   seed=173, outputs=results), indent=2) + "\n")


if __name__ == "__main__":
    main()
