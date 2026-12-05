"""Enforce the selected checkpoint, processor hashes, and supported action contract."""

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify(path, override=None):
    manifest = json.loads(path.read_text())
    default = Path(manifest["checkpoint"])
    checkpoint = (override or ROOT / default).resolve(strict=True)
    if manifest["mode"] != "shadow" or manifest["allow_closed_loop"] is not False:
        raise ValueError("unexpected release mode")
    model_files = manifest["sha256"]
    if manifest.get("selection"):
        selection = json.loads((path.resolve().parent / manifest["selection"]).read_text())
        chosen = selection["chosen"] if "chosen" in selection else selection["metrics"][selection["winner"]]
        if ((ROOT / chosen["checkpoint"]).resolve() != (ROOT / default).resolve()
                or selection.get("weights_sha256", model_files["model.safetensors"]) != model_files["model.safetensors"]):
            raise ValueError("manifest does not match the frozen selection")
    expected = {"model.safetensors", "config.json", "doornav_policy.json",
                "policy_preprocessor.json", "policy_postprocessor.json"}
    if (not expected <= model_files.keys()
            or not any("normalizer_processor.safetensors" in name and "unnormalizer" not in name for name in model_files)
            or not any("unnormalizer_processor.safetensors" in name for name in model_files)):
        raise ValueError("missing model or processor state")
    for name, digest in model_files.items():
        if Path(name).name != name or sha(checkpoint / name) != digest:
            raise ValueError(f"checkpoint integrity check failed for {name}")
    config = json.loads((checkpoint / "config.json").read_text())
    pre = json.loads((checkpoint / "policy_preprocessor.json").read_text())
    steps = {item["registry_name"]: item["config"] for item in pre["steps"]}
    if (set(config["input_features"]) != {"observation.images.front", "observation.state"}
            or config["input_features"]["observation.images.front"]["shape"] != [3, 240, 320]
            or config["input_features"]["observation.state"]["shape"] != [2]
            or set(config["output_features"]) != {"action"}
            or config["output_features"]["action"]["shape"] != [2]
            or config["n_obs_steps"] != 1 or config["n_action_steps"] != 1
            or config["normalization_mapping"].get("STATE") != "MEAN_STD"
            or config["normalization_mapping"].get("ACTION") != "MEAN_STD"
            or steps["tokenizer_processor"]["task_key"] != "task"):
        raise ValueError("checkpoint observation, action, history or tokenizer contract is incompatible")
    return checkpoint, config, steps["tokenizer_processor"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default=ROOT / "CHECKPOINT_MANIFEST.json", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--path-only", action="store_true")
    args = parser.parse_args()
    checkpoint, config, tokenizer = verify(args.manifest, args.checkpoint)
    if args.path_only:
        print(checkpoint)
    else:
        print(json.dumps({"status": "PASS", "checkpoint": str(checkpoint), "action_chunk": config["chunk_size"],
                          "executed_actions_per_call": config["n_action_steps"], "tokenizer": tokenizer}, indent=2))
