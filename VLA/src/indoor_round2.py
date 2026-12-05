"""Run one recoverable acquisition or comparison stage in the isolated simulator."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import sys

from common import ROOT, atomic_json, digest
from indoor import NAMES
from indoor_recovery_course import COURSE
from run_indoor import OUT, episode, promote_safety


def eligible(directory, report):
    if report.get("outcome") != "success" or report.get("interventions") != 0:
        return False
    rows = [json.loads(line) for line in (directory / "decisions.jsonl").read_text().splitlines()]
    return (len(rows) == report["frame_count"] and len(rows) > 1
            and all(.16 <= (b["action_submit_sim_ns"] - a["action_submit_sim_ns"]) / 1e9 <= .34
                    for a, b in zip(rows, rows[1:]))
            and all(not r["collision"] and not r["rejection"] for r in rows))


def selected_episodes(entries, split, count):
    selected = [entry for entry in entries if entry["split"] == split]
    if split == "validation":
        selected.sort(key=lambda entry: (bool(entry.get("reused_certified_episode")),
                                         entry["seed"], entry["scene"]))
    if count <= 0 or count > len(selected):
        raise ValueError(f"Requested {count} episodes from {len(selected)} {split} scenes")
    return selected[:count]


def freeze_group(path, scenes, checkpoint, mode, filmed_names):
    weights = checkpoint.resolve() / "model.safetensors" if checkpoint else None
    protocol = {
        "mode": mode,
        "safety_profile": "swept",
        "checkpoint": str(weights.parent) if weights else None,
        "weight_sha256": digest(weights) if weights else None,
        "episodes": [{"scene": s["scene"], "task": s["task"],
                      "geometry_sha256": s["geometry_sha256"], "world_sha256": s.get("world_sha256"),
                      "spawn": s.get("spawn"), "film": s["scene"] in filmed_names}
                     for s in scenes],
    }
    if path.is_file():
        if json.loads(path.read_text()) != protocol:
            raise RuntimeError(f"Cannot resume with changed frozen inputs: {path}")
    else:
        if any(path.parent.glob("*/episode.json")):
            raise RuntimeError(f"Cannot attach frozen inputs to existing unbound episodes: {path.parent}")
        atomic_json(path, protocol)
    return protocol


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("collect", "validate", "test", "oracle"))
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--group", default="teacher_recovery")
    p.add_argument("--count", type=int, default=40)
    p.add_argument("--film", action="store_true")
    args = p.parse_args()
    if args.mode in ("validate", "test") and not args.checkpoint:
        p.error("--checkpoint is required for VLA evaluation")
    if (args.film or args.mode == "collect") and not os.environ.get("SMARTCAM_INDOOR_XVFB"):
        os.environ["SMARTCAM_INDOOR_XVFB"] = "1"
        os.execvp("xvfb-run", ["xvfb-run", "-a", "-s", "-screen 0 1440x900x24 -nolisten tcp",
                               sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]])
    manifest = json.loads((COURSE / "manifest.json").read_text())
    entries = [dict(entry, course=COURSE.name) for entry in manifest]
    promote_safety(entries[0])
    if args.mode == "collect":
        prior = next(e for e in entries if e["scene"] == "mixed_indoor_20000_sofa")
        reference = OUT / "05_checkpoints/formal/003000/model"
        episode(dict(prior, course="indoor_round2_probe"), "swept_camera_validation", "student", reference, gui=True)
        for split, minimum in (("train", 50), ("validation", 20)):
            counts = Counter()
            for entry in entries:
                category = entry["target_category"]
                if entry["split"] != split or (counts[category] >= 50 if split == "train" else sum(counts.values()) >= minimum):
                    continue
                report = episode(entry, args.group, "teacher")
                counts[category] += eligible(OUT / args.group / entry["scene"], report)
                atomic_json(OUT / "00_project_status" / f"recovery_{split}_progress.json", dict(counts))
                if split == "train" and all(counts[name] >= minimum for name in NAMES):
                    break
            if (min(counts.values(), default=0) < minimum if split == "train" else sum(counts.values()) < minimum):
                raise RuntimeError(f"auditable teacher budget exhausted for {split}: {counts}")
        return
    split = "validation" if args.mode == "validate" else "test"
    selected = selected_episodes(entries, split, args.count)
    for entry in selected:
        directory = ROOT / "worlds" / entry["course"] / entry["scene"]
        scene = json.loads((directory / "scene.json").read_text())
        entry["spawn"], entry["world_sha256"] = scene["spawn"], digest(directory / "room.world")
    paired = [entry for entry in selected if entry.get("paired_test")]
    if split == "test" and (len(paired) != len(NAMES)
                           or {entry["target_category"] for entry in paired} != set(NAMES)
                           or len({(entry["world_sha256"], tuple(entry["spawn"])) for entry in paired}) != 1):
        raise RuntimeError("The primary switching condition must have one world and spawn for all four targets")
    filmed = set()
    if args.film:
        # Record every primary student outcome so a later success can supply the
        # presentation even if the predefined language-switching layout fails.
        camera_rows = selected if args.mode == "test" else selected[:8]
        filmed = {scene["scene"] for scene in camera_rows}
    group_path = OUT / args.group
    group_path.mkdir(parents=True, exist_ok=True)
    protocol = freeze_group(group_path / "protocol.json", selected, args.checkpoint, args.mode, filmed)
    if args.group == "student_round2":
        frozen_file = OUT / "06_evaluation" / "round2_frozen_selection.json"
        if not frozen_file.is_file():
            frozen_file = ROOT / "SmartCam_M1_VLA_Deployment/configs/indoor_checkpoint_selection.json"
        frozen = json.loads(frozen_file.read_text())
        if protocol["weight_sha256"] != frozen["weights_sha256"]:
            raise RuntimeError("Primary testing must use the frozen checkpoint")
    source = "teacher" if args.mode == "oracle" else "student"
    for entry in selected:
        record_video = entry["scene"] in filmed
        report = episode(entry, args.group, source, args.checkpoint, gui=record_video)
        if report.get("outcome") == "runtime_fault":
            report = episode(entry, args.group, source, args.checkpoint, gui=record_video)
        if (report.get("scene"), report.get("task"), report.get("geometry_sha256"),
                report.get("safety_profile")) != (entry["scene"], entry["task"], entry["geometry_sha256"], "swept"):
            raise RuntimeError(f"Run does not match the frozen condition: {entry['scene']}")
        if (report.get("outcome") == "runtime_fault" or not report.get("motion_released") or not report.get("paused")
                or report.get("stop_status") != "STOP_CONFIRMED" or (source == "student" and not report.get("predictions"))
                or digest(Path(report["world"])) != entry["world_sha256"]):
            raise RuntimeError(f"Incomplete execution evidence for {entry['scene']}; see preserved attempt logs")
    if args.checkpoint and digest(args.checkpoint / "model.safetensors") != protocol["weight_sha256"]:
        raise RuntimeError("Checkpoint changed during the evaluation")


if __name__ == "__main__":
    main()
