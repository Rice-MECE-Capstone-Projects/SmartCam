"""Held-out offline modality ablations and teacher/student action diagnostics."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from common import INDOOR_RESULTS, ROOT, atomic_json, digest
from indoor import NAMES
from policy import Policy


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def distribution(actions):
    v, w = np.asarray(actions).T
    stop = (np.abs(v) < .02) & (np.abs(w) < .05)
    return {"stop": int(stop.sum()), "left": int((~stop & (w >= .08)).sum()),
            "right": int((~stop & (w <= -.08)).sum()), "straight": int((~stop & (np.abs(w) < .08)).sum()),
            "v_quantiles": np.percentile(v, [5, 50, 95]).tolist(),
            "w_quantiles": np.percentile(w, [5, 50, 95]).tolist()}


def run(checkpoints, save, matched_literal=False):
    out = INDOOR_RESULTS
    save.mkdir(parents=True, exist_ok=True)
    audit = json.loads((out / "03_dataset/full/dataset_validation.json").read_text())
    train = [row["applied_action"] for episode in audit["selected_layouts_by_split"]["train"]
             for row in rows(out / "teacher" / episode / "decisions.jsonl")]
    val = {}
    for category in NAMES:
        name = "mixed_indoor_20000_" + category.replace(" ", "_")
        source = out / "teacher" / name
        val[category] = [(source, row) for row in rows(source / "decisions.jsonl")]
    images = lambda pair: np.asarray(Image.open(pair[0] / pair[1]["image"]).convert("RGB"))
    data = []
    for checkpoint in checkpoints:
        model = Policy(checkpoint, "cuda")
        checkpoint_hash = digest(checkpoint / "model.safetensors")
        for category, seq in val.items():
            fallback = val[NAMES[(NAMES.index(category) + 2) % len(NAMES)]]
            for fraction in (.1, .46, .92):
                pair = seq[round((len(seq)-1)*fraction)]
                paired = fallback[round((len(fallback)-1)*fraction)]
                frame = images(pair)
                state = pair[1]["state"]
                task = f"Move to the {category}." if matched_literal else pair[1]["task"]
                recorded_rgb = str(pair[0] / pair[1]["image"])
                wrong_rgb = str(paired[0] / paired[1]["image"])
                probes = [("correct", frame, task, recorded_rgb),
                          ("mismatched_rgb", images(paired), task, wrong_rgb),
                          ("zero_rgb", np.zeros_like(frame), task, "zero-filled ablation")]
                for other in NAMES:
                    if other != category:
                        other_task = f"Move to the {other}." if matched_literal else f"Head for the {other}."
                        probes.append(("different_instruction", frame, other_task, recorded_rgb))
                reference = None
                for mode, rgb, text, rgb_input in probes:
                    torch.manual_seed(173)
                    result = model.predict(rgb, state, text)
                    prediction = result["action"]
                    decoded = result.get("decoded_action", prediction)
                    if mode == "correct":
                        reference = prediction
                    teacher_v, teacher_w = pair[1]["applied_action"]
                    data.append(dict(checkpoint=str(checkpoint), sha256=checkpoint_hash, category=category,
                                     phase_fraction=fraction, mode=mode, rgb_path=recorded_rgb,
                                     rgb_input=rgb_input, task=text, observed_v=state[0], observed_w=state[1],
                                     teacher_v=teacher_v, teacher_w=teacher_w, predicted_v=prediction[0],
                                     predicted_w=prediction[1], decoded_v=decoded[0], decoded_w=decoded[1],
                                     delta_v=prediction[0]-reference[0], delta_w=prediction[1]-reference[1]))
        del model
        torch.cuda.empty_cache()
    with (save / "modality_probes.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=data[0])
        writer.writeheader()
        writer.writerows(data)
    real_student = [r for directory in (out / "student_final").glob("*/decisions.jsonl") for r in rows(directory)]
    result = {"input_protocol": {"matched_literal": matched_literal, "sampling_seed_per_probe": 173},
              "train_teacher": distribution(train),
              "student_applied_legacy": distribution([r["applied_action"] for r in real_student]),
              "student_raw_legacy": distribution([r["raw_action"] for r in real_student if r["raw_action"] is not None])}
    for checkpoint in checkpoints:
        observations = [r for r in data if r["checkpoint"] == str(checkpoint)]
        result[str(checkpoint)] = {}
        for mode in sorted({r["mode"] for r in observations}):
            subset = [r for r in observations if r["mode"] == mode]
            result[str(checkpoint)][mode] = dict(
                n=len(subset),
                mean_absolute_delta_from_teacher=[
                    float(np.mean([abs(r[f"teacher_{axis}"]-r[f"predicted_{axis}"]) for r in subset]))
                    for axis in ("v", "w")],
                mean_absolute_delta_from_correct_input=[
                    float(np.mean([abs(r[f"delta_{axis}"]) for r in subset])) for axis in ("v", "w")])
    atomic_json(save / "diagnostics.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoints", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, default=INDOOR_RESULTS/"06_evaluation/diagnostics_v2")
    parser.add_argument("--matched-literal", action="store_true",
                        help="Vary only the target noun in the Move to the ... instruction")
    args = parser.parse_args()
    run(list(dict.fromkeys(path.resolve() for path in args.checkpoints)), args.output, args.matched_literal)
