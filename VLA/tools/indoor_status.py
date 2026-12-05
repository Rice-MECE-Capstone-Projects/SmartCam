"""Synchronize completed stage evidence to experiment status and project memory."""
import json
from pathlib import Path
import sys

from common import INDOOR_RESULTS, ROOT, append_event


OUT = INDOOR_RESULTS
ORIGINAL = INDOOR_RESULTS


def summarize(stage):
    detail = []
    if stage == "round2_collect":
        for split in ("train", "validation"):
            path = OUT / "00_project_status" / f"recovery_{split}_progress.json"
            counts = json.loads(path.read_text())
            detail.append(f"{split} {sum(counts.values())} eligible rollouts")
    elif stage == "round2_convert":
        report = json.loads((OUT / "03_dataset/recovery_v2/dataset_validation.json").read_text())
        detail = [f"{split} {entry['episodes']} decoded episodes and {entry['frames']} frames"
                  for split, entry in report["splits"].items()]
    elif stage.startswith("round2_train_"):
        name = int(stage.removeprefix("round2_train_"))
        metrics = json.loads((OUT / "05_checkpoints/recovery_v2" / f"{name:06d}" / "metrics.json").read_text())
        detail = [f"{metrics['step']} CUDA optimizer steps",
                  f"validation loss {metrics['validation_loss']:.4f}"]
    elif stage.startswith("round2_validate_") or stage in ("round2_student", "round2_oracle"):
        directory = ("round2_val_" + f"{int(stage.removeprefix('round2_validate_')):06d}"
                     if stage.startswith("round2_validate_") else
                     "student_round2" if stage == "round2_student" else "oracle_round2")
        cases = [json.loads(path.read_text()) for path in (OUT / directory).glob("*/episode.json")]
        detail = [f"{sum(case['outcome']=='success' for case in cases)}/{len(cases)} autonomous successes",
                  f"{sum(case['outcome']=='collision' for case in cases)} collisions"]
    elif stage in ("audit_pilot", "audit_full"):
        scope = "pilot" if stage == "audit_pilot" else "full"
        report = json.loads((OUT / "03_dataset" / scope / "dataset_validation.json").read_text())
        for name, split in report["splits"].items():
            detail.append(f"{name} {split['episodes']} episodes and {split['frames']} frames")
    elif stage.startswith("train_"):
        name = "pilot_100" if stage == "train_smoke" else "formal"
        report = json.loads((OUT / "05_checkpoints" / name / "train_summary.json").read_text())
        detail = [f"{report['optimizer_steps']} CUDA optimizer steps",
                  f"{report['peak_gpu_bytes'] / (1024 ** 3):.2f} GiB peak allocated"]
    elif stage in ("student_test", "baseline_test", "safety_cases", "pilot_vla_closure", "baseline_p0"):
        directory = {"student_test": "student_final", "baseline_test": "baseline_final",
                     "safety_cases": "student_safety", "pilot_vla_closure": "student_p0",
                     "baseline_p0": "baseline_p0"}[stage]
        reports = [json.loads(path.read_text()) for path in (OUT / directory).glob("*/episode.json")]
        successes = sum(report["outcome"] == "success" for report in reports)
        detail = [f"{successes}/{len(reports)} successful Gazebo episodes"]
    return ", ".join(detail)


def main():
    stage, status = sys.argv[1:3]
    try:
        evidence = summarize(stage) if status == "completed" else ""
    except (OSError, ValueError, KeyError):
        evidence = ""
    suffix = f" ({evidence})" if evidence else ""
    link = OUT.relative_to(ORIGINAL) / "00_project_status" / f"{stage}.log"
    text = f"IndoorObjectNav `{stage}` {status}{suffix}. [Stage log]({link})"
    with (ORIGINAL / "PROJECT_MEMORY.md").open("a") as stream:
        stream.write(f"- {text}\n")
    with (OUT / "TASK_STATUS.md").open("a") as stream:
        stream.write(f"- `{stage}` {status}{suffix}. [Stage log](00_project_status/{stage}.log)\n")
    append_event(OUT / "00_project_status" / "synced_stages.jsonl",
                 dict(stage=stage, status=status, detail=evidence))


if __name__ == "__main__":
    main()
