"""Compare instructions on the same captured RGB, measured state and denoising seed."""
import argparse
import json
from pathlib import Path
import time

from PIL import Image
import numpy as np
import torch

from common import ROOT, atomic_json, digest
from indoor import NAMES
from policy import Policy


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True, type=Path)
    p.add_argument("--episode", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    provenance = json.loads((args.episode / "scene_validation.json").read_text())
    image = args.episode / "sensor_rgb.png"
    rgb = np.asarray(Image.open(image).convert("RGB"))
    state = provenance["odom_state"]
    model = Policy(args.checkpoint, "cuda")
    torch.manual_seed(42)
    model.predict(rgb, state, "Move to the chair.")
    results = []
    for category in NAMES:
        task = f"Move to the {category}."
        torch.manual_seed(42)
        initial = time.monotonic_ns()
        inferred = model.predict(rgb, state, task)
        results.append(dict(task=task, elapsed_ms=(time.monotonic_ns() - initial) / 1e6, **inferred))
    atomic_json(args.output, dict(
        checkpoint=str(args.checkpoint),
        checkpoint_sha256=digest(args.checkpoint / "model.safetensors"),
        image=str(image), rgb_sha256=digest(image), state=state,
        paired_groups=1, seed=42, cuda_device=torch.cuda.get_device_name(0),
        purpose="offline instruction perturbation; no navigation or applied command",
        predictions=results))


if __name__ == "__main__":
    main()
