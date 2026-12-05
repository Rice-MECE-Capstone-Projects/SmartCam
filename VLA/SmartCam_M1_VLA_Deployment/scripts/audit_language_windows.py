"""Measure decoded 16-tick language-dependent actions. All outputs are offline."""
import argparse
import csv
import hashlib
import itertools
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import torch

KIT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KIT / "src"))
from policy import Policy
from common import IMAGE, atomic_json, digest

NOUNS = ("chair", "table", "sofa", "trash bin")


def action_window(model, pixels, state, instruction, seed):
    obs = {IMAGE: torch.from_numpy(pixels.copy()).permute(2, 0, 1).float().div_(255),
           "observation.state": torch.tensor(state, dtype=torch.float32), "task": instruction}
    with torch.random.fork_rng(devices=[0]), torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        torch.manual_seed(seed)
        action = model.model.predict_action_chunk(model.pre(obs))
        assert tuple(action.shape) == (1, 16, 2)
        result = torch.stack([model.post(step.clone()).detach().float().cpu().reshape(2) for step in action[0]])
    expected = action[0].float().cpu() * (model.stats["action.std"] + 1e-8) + model.stats["action.mean"]
    assert torch.isfinite(result).all() and torch.max(torch.abs(result-expected)).item() <= 1e-5
    return result.numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episode", action="append", required=True, type=Path)
    parser.add_argument("--model", action="append", required=True, type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=False)
    references = []
    for episode in args.episode:
        decisions = [json.loads(row) for row in (episode / "decisions.jsonl").read_text().splitlines()]
        for idx in (0, len(decisions)//2):
            row = decisions[idx]
            image = episode / row["image"]
            pixels = cv2.cvtColor(cv2.imread(str(image)), cv2.COLOR_BGR2RGB)
            references.append((image, pixels, row["state"]))
    windows, differences = [], []
    prompts = {name: f"Navigate to the {name}." for name in NOUNS}
    prompts.update(empty="", wrong="Navigate to the refrigerator.", shuffled="Chair the to navigate.")
    for checkpoint in args.model:
        model = Policy(checkpoint, "cuda")
        checksum = digest(checkpoint / "model.safetensors")
        for image, pixels, state in references:
            rgb_hash = hashlib.sha256(pixels.tobytes()).hexdigest()
            for seed in (173, 919):
                collection = {label: action_window(model, pixels, state, task, seed)
                              for label, task in prompts.items()}
                common = dict(checkpoint=str(checkpoint), checkpoint_sha256=checksum, rgb=str(image),
                              rgb_sha256=rgb_hash, state_v=state[0], state_w=state[1], seed=seed)
                for label, data in collection.items():
                    windows.extend(dict(common, condition=label, instruction=prompts[label],
                                        tick=i, v_m_s=float(v), w_rad_s=float(w))
                                   for i, (v, w) in enumerate(data))
                for a, b in [*itertools.combinations(NOUNS, 2), *[("chair", x) for x in ("empty", "wrong", "shuffled")]]:
                    delta = np.abs(collection[a]-collection[b])
                    differences.append(dict(common, left=a, right=b, first_v=float(delta[0,0]), first_w=float(delta[0,1]),
                                            mean_v=float(delta[:,0].mean()), mean_w=float(delta[:,1].mean())))
        del model
        torch.cuda.empty_cache()
    for name, rows in (("action_windows.csv", windows), ("pair_differences.csv", differences)):
        with (args.output / name).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    summary = {}
    for checkpoint in args.model:
        rows = [r for r in differences if r["checkpoint"] == str(checkpoint) and r["right"] in NOUNS]
        summary[str(checkpoint)] = {k: float(np.mean([r[k] for r in rows])) for k in ("first_v","first_w","mean_v","mean_w")}
    atomic_json(args.output / "summary.json", dict(scope="fixed development RGB and measured state, no actuation",
                probes=len(windows)//16, window_ticks=16, checkpoints=summary))


if __name__ == "__main__":
    main()
