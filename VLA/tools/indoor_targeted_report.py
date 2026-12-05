"""Summarize experimental recovery training and matched validation independently of the formal test."""
import argparse
from collections import Counter
import json
from pathlib import Path

from common import INDOOR_RESULTS, ROOT, atomic_json
from indoor import NAMES
from indoor_round2_report import verified_trials

RESULTS = INDOOR_RESULTS
TARGET_MODEL = RESULTS / "05_checkpoints" / "targeted_recovery_20261203"
VALIDATION = "targeted_validation_20261203"


def read(path):
    return json.loads(path.read_text())


def report(delivery):
    status = RESULTS / "00_project_status"
    stages = (status / "followup_stages.log").read_text()
    path = RESULTS / "teacher_targeted_recovery" / "recovery_collection.json"
    collection = read(path) if path.is_file() else {}
    data_path = RESULTS / "03_dataset" / "targeted_recovery_20261203" / "dataset_validation.json"
    data = read(data_path) if data_path.is_file() else {}
    metrics = TARGET_MODEL / "000600" / "metrics.json"
    train = read(metrics) if metrics.is_file() else {}
    rows, reference = [], []
    scope = ["# Targeted recovery follow-up", "",
             "This experimental follow-up leaves the published 40-trial test and its selected model frozen.", "",
             "## Data and training", ""]
    if collection:
        scope.append(f"Collection reached {len(collection['attempts'])}/20 planned teacher trials. "
                     "Admitted by target: " + ", ".join(f"{name} {collection['admitted_by_object'].get(name, 0)}"
                                                         for name in NAMES) + ".")
    if data:
        scope.append(f"The audited replay set contains {data['counts']['train']} training episodes and "
                     f"{data['splits']['train']['frames']:,} frames. Validation remains "
                     f"{data['counts']['validation']} episodes and {data['splits']['validation']['frames']:,} frames.")
    if train:
        scope.append(f"The checkpoint recorded {train['step']} updates and loss {train['validation_loss']:.4f} on "
                     f"the offline validation sample. CUDA training to checkpoint took {train['elapsed_s']:.1f} s.")
    if (status / "followup_targeted_validation.complete").is_file():
        candidate, candidate_protocol = verified_trials(VALIDATION, "validate", 8)
        benchmark, benchmark_protocol = verified_trials("round2_val_003000", "validate", 8)
        if candidate_protocol["episodes"] != [{**row, "film": True} for row in benchmark_protocol["episodes"]]:
            raise ValueError("Follow-up validation conditions differ from the prespecified reference")
        for suite, output in ((candidate, rows), (benchmark, reference)):
            for directory, episode in suite:
                output.append(dict(target=episode["target_category"], scene=episode["scene"],
                                   outcome=episode["outcome"], collision=episode["collision"],
                                   interventions=episode["interventions"], report=str(directory / "episode.json")))
        scope.extend(["", "## Matched validation", "",
                      "| Candidate | Success | Timeout | Safety intervention | Collision |",
                      "| --- | ---: | ---: | ---: | ---: |"])
        for caption, trials in (("Targeted 600-update candidate", rows), ("Frozen recovery 3,000", reference)):
            counts = Counter(row["outcome"] for row in trials)
            scope.append(f"| {caption} | {counts['success']}/8 | {counts['timeout']}/8 | "
                         f"{counts['safety_intervention']}/8 | {sum(row['collision'] for row in trials)}/8 |")
        scope.extend(["",
                      "These trials reuse held-out validation geometry. A new test estimate would require a "
                      "subsequent freeze and separate formal evaluation.",
                      ""])
    else:
        scope.extend(["", "No completed matched validation marker was available.", ""])
    scope.extend(["## Stage journal", "", "```text", stages.rstrip(), "```"])
    (delivery / "TARGETED_RECOVERY.md").write_text("\n".join(scope) + "\n")
    atomic_json(delivery / "TARGETED_RECOVERY.json",
                dict(collection=collection, data=data, training=train, candidate=rows, reference=reference))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("delivery", type=Path)
    report(parser.parse_args().delivery.resolve())
