"""Render attributed presentation video from measured dual-view Gazebo episodes."""
import argparse
from bisect import bisect_right
from functools import cache
import json
from pathlib import Path
import subprocess
import tempfile

import cv2
import numpy as np

from common import INDOOR_RESULTS, ROOT, atomic_json, digest
from indoor_video import encode, read_rows, write_front
from record_student_demo import validate_video

RESULTS = INDOOR_RESULTS


def read(path):
    return json.loads(path.read_text())


def episode(group, name):
    return RESULTS / group / name


def has_live_capture(source):
    return all((source / name).is_file() for name in (
        "episode.json", "video_capture.json", "gazebo_third_person.mp4", "video_preflight.json",
    )) and read(source / "video_preflight.json").get("passed") is True


@cache
def checkpoint_digest(path):
    return digest(Path(path) / "model.safetensors")


def provenance(source):
    report = read(source / "episode.json")
    if (report["paused"] is not True or report["stop_status"] != "STOP_CONFIRMED"
            or not report["motion_released"] or not has_live_capture(source)):
        raise ValueError(f"Missing live terminal evidence: {source}")
    if report["source"] == "student" and not report["predictions"]:
        raise ValueError(f"Missing model predictions: {source}")
    relative = source.relative_to(RESULTS)
    protocol_root = RESULTS / relative.parts[0]
    shared = protocol_root / "shared_layout_frozen.json"
    protocol_path = shared if shared.is_file() else protocol_root / "protocol.json"
    protocol = read(protocol_path)
    weight_hash = protocol.get("weights_sha256", protocol.get("weight_sha256"))
    world_hash = digest(Path(report["world"]))
    if "episodes" in protocol:
        condition = next(row for row in protocol["episodes"] if row["scene"] == report["scene"])
        if ((condition["world_sha256"], condition["task"]) != (world_hash, report["task"])
                or condition["geometry_sha256"] != report["geometry_sha256"]):
            raise ValueError(f"Footage disagrees with frozen inputs: {source}")
        spawn = condition["spawn"]
    else:
        if protocol["world_sha256"] != world_hash or report["task"] not in protocol["commands"]:
            raise ValueError(f"Shared-layout inputs changed: {source}")
        spawn = protocol["spawn"]
    if weight_hash and checkpoint_digest(protocol["checkpoint"]) != weight_hash:
        raise ValueError(f"Checkpoint no longer matches video protocol: {source}")
    return dict(run_id=str(relative), scene=report["scene"], task=report["task"],
                target=report["target_category"], outcome=report["outcome"], source=report["source"],
                checkpoint=protocol["checkpoint"], weights_sha256=weight_hash,
                world_sha256=world_hash, spawn=spawn, protocol=str(protocol_path),
                protocol_sha256=digest(protocol_path), source_episode=str(source),
                capture_metadata_sha256=digest(source / "video_capture.json"),
                preflight_metadata_sha256=digest(source / "video_preflight.json"),
                trajectory_sha256=digest(source / "trajectory.jsonl"),
                source_decisions_sha256=digest(source / "decisions.jsonl"))


def text(frame, caption, pos, size=.55, color=(245, 246, 246)):
    cv2.putText(frame, caption, pos, cv2.FONT_HERSHEY_SIMPLEX, size, color, 1, cv2.LINE_AA)


def measured_track(source):
    data = read_rows(source / "trajectory.jsonl")
    stamps = [row["sim_ns"] for row in data]
    xy = np.array([(row["x"], row["y"]) for row in data])
    if len(xy) < 2 or not np.isfinite(xy).all() or stamps != sorted(stamps):
        raise ValueError(f"Invalid trajectory evidence: {source}")
    return stamps, xy


def plot_coordinates(xy, bounds):
    low, high = bounds
    center = (low + high) / 2
    scale = min(140 / max(.6, high[0] - low[0]), 80 / max(.6, high[1] - low[1]))
    return np.rint((xy - center) * (scale, -scale) + (116, 73)).astype(np.int32)


def annotate(base, output, source, evidence, bounds=None):
    decisions = read_rows(source / "decisions.jsonl")
    offsets = [(row["action_submit_mono_ns"] - decisions[0]["action_submit_mono_ns"]) / 1e9
               for row in decisions]
    stamps, xy = measured_track(source)
    points = plot_coordinates(xy, bounds if bounds is not None else (xy.min(axis=0), xy.max(axis=0)))
    capture = cv2.VideoCapture(str(base))
    fps = capture.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        capture.release()
        raise ValueError(f"Missing source frame rate: {base}")
    command = ["ffmpeg", "-nostdin", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
               "-s", "1280x720", "-r", str(fps), "-i", "-", "-an", "-c:v", "libx264",
               "-threads", "2", "-preset", "veryfast", "-pix_fmt", "yuv420p",
               "-movflags", "+faststart", "-n", str(output)]
    label = "AutoTeacher reference" if evidence["source"] == "teacher" else "Autonomous SmolVLA"
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        try:
            index = 0
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                if frame.shape != (720, 1280, 3):
                    raise ValueError(f"Unexpected encoded resolution: {base}")
                decision_index = max(0, bisect_right(offsets, index / fps) - 1)
                sim_ns = decisions[decision_index]["action_submit_sim_ns"]
                end = max(1, bisect_right(stamps, sim_ns))
                frame[:61, :640] = (25, 29, 34)
                text(frame, f"Live Gazebo third-person | {label}", (14, 24), .64)
                text(frame, f"Target: {evidence['target'].title()}   Outcome: {evidence['outcome'].replace('_', ' ')}",
                     (14, 46))
                panel = frame[583:707, 14:246]
                panel[:] = (26, 32, 40)
                text(panel, "Measured robot trajectory", (8, 19), .45)
                if end > 1:
                    cv2.polylines(panel, [points[:end]], False, (102, 212, 238), 2, cv2.LINE_AA)
                cv2.circle(panel, tuple(points[0]), 3, (192, 196, 196), -1, cv2.LINE_AA)
                cv2.circle(panel, tuple(points[end - 1]), 4, (102, 212, 238), -1, cv2.LINE_AA)
                text(panel, "World XY | marker = current pose", (8, 116), .36)
                text(frame, evidence["scene"], (257, 688), .41)
                encoder.stdin.write(frame.tobytes())
                index += 1
        finally:
            capture.release()
            encoder.stdin.close()
        if encoder.wait() != 0 or not index:
            raise RuntimeError(f"Could not encode annotated footage: {output}")


def video(path):
    result = validate_video(path)
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-threads", "2",
                    "-i", str(path), "-f", "null", "-"], check=True)
    return result


def render(directory, name, source, scope, bounds=None):
    evidence = provenance(source)
    output = directory / name
    with tempfile.TemporaryDirectory(prefix="indoor-capstone-media-") as scratch:
        interim = Path(scratch)
        attribution = "AutoTeacher" if evidence["source"] == "teacher" else f"SmolVLA | {scope}"
        base = encode(source, "synchronized.mp4", attribution, interim)
        if base["left_panel"] != "live Gazebo recording":
            raise RuntimeError(f"Third-person recording cannot be verified: {source}")
        annotate(Path(base["path"]), output, source, evidence, bounds)
    evidence.update(path=str(output), scope=scope, raw_first_person=base["raw_first_person"],
                    raw_third_person=base["raw_third_person"], **video(output))
    atomic_json(output.with_suffix(".json"), evidence)
    return evidence


def combine(directory, name, clips):
    output = directory / name
    with tempfile.TemporaryDirectory(prefix="indoor-capstone-edits-") as scratch:
        scratch = Path(scratch)
        edits = []
        for number, (clip, maximum) in enumerate(clips):
            path = scratch / f"{number:02d}.mp4"
            duration = clip["duration_s"]
            start = max(0., duration - maximum) if maximum else 0.
            command = ["ffmpeg", "-nostdin", "-v", "error", "-ss", f"{start:.3f}", "-i", clip["path"],
                       "-an", "-c:v", "libx264", "-threads", "2", "-preset", "veryfast",
                       "-pix_fmt", "yuv420p"]
            if start:
                command += ["-vf", "drawtext=text='Excerpt':x=510:y=67:fontsize=17:"
                            "fontcolor=white:box=1:boxcolor=black@0.65"]
            subprocess.run([*command, "-n", str(path)], check=True)
            edits.append(dict(path=clip["path"], sha256=clip["sha256"], run_id=clip["run_id"],
                              task=clip["task"], outcome=clip["outcome"], weights_sha256=clip["weights_sha256"],
                              source_start_s=start, source_end_s=duration))
        playlist = scratch / "concat.txt"
        playlist.write_text("".join(f"file '{i:02d}.mp4'\n" for i in range(len(clips))))
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-f", "concat", "-safe", "1",
                        "-i", str(playlist), "-c:v", "copy", "-movflags", "+faststart",
                        "-n", str(output)], check=True)
    evidence = dict(path=str(output), edits=edits, **video(output))
    atomic_json(output.with_suffix(".json"), evidence)
    return evidence


def build(directory, include_table_retakes):
    directory.mkdir(parents=True, exist_ok=False)
    formal = "student_round2"
    chair = episode("shared_layout_development/paired_000100_shared", "mixed_indoor_20000_chair")
    sofa = episode(formal, "living_room_65007_sofa")
    trash = episode(formal, "office_65008_trash_bin")
    unseen = episode(formal, "mixed_indoor_65012_sofa")
    failure = episode(formal, "mixed_indoor_65003_chair")
    table = episode(formal, "living_room_65001_table")
    reference = episode("oracle_round2", table.name)
    table_scope = "Frozen test"
    if include_table_retakes:
        for source in sorted((RESULTS / "table_dual_view_retakes").glob("*/episode.json")):
            if has_live_capture(source.parent) and read(source)["outcome"] == "success":
                table, table_scope = source.parent, "Historical-case retake"
                break
    choices = [
        ("01_chair_navigation.mp4", chair, "Development validation"),
        ("02_table_navigation.mp4", table, table_scope),
        ("03_sofa_navigation.mp4", sofa, "Frozen test"),
        ("04_trash_bin_navigation.mp4", trash, "Frozen test"),
        ("06_unseen_layout.mp4", unseen, "Frozen test | unseen layout"),
        ("07_failure_analysis.mp4", failure, "Frozen test | failure"),
        ("08_autoteacher_comparison.mp4", reference, "Reference | matched table trial"),
    ]
    videos = [render(directory, *choice) for choice in choices]
    literal = [episode(formal, f"living_room_65001_{target}") for target in ("chair", "table", "sofa", "trash_bin")]
    meta = [provenance(source) for source in literal]
    if len({(row["world_sha256"], tuple(row["spawn"]), row["weights_sha256"]) for row in meta}) != 1:
        raise ValueError("Same-scene comparison does not share the exact world, spawn and checkpoint")
    all_xy = np.concatenate([measured_track(source)[1] for source in literal])
    bounds = (all_xy.min(axis=0), all_xy.max(axis=0))
    paired_dir = directory / "same_scene_runs"
    paired_dir.mkdir()
    paired = [render(paired_dir, f"{row['target'].replace(' ', '_')}.mp4", source, "Same-scene frozen test", bounds)
              for source, row in zip(literal, meta, strict=True)]
    videos.append(combine(directory, "05_same_scene_different_instructions.mp4", [(clip, None) for clip in paired]))
    final = [(clip, 16) for clip in videos[:4]] + [(clip, 8) for clip in paired] + [
        (clip, 16) for clip in videos[4:7]]
    videos.append(combine(directory, "09_capstone_final_demo.mp4", final))
    atomic_json(directory / "VIDEO_MANIFEST.json", dict(videos=videos, same_scene_sources=paired))


def table_evidence(directory):
    directory.mkdir(parents=True, exist_ok=False)
    historical = episode("student_final", "living_room_30009_table")
    report = read(historical / "episode.json")
    freeze_path = RESULTS / "06_evaluation" / "frozen_selection.json"
    frozen = read(freeze_path)
    if (report["source"] != "student" or report["outcome"] != "success" or report["collision"]
            or report["interventions"] or report["stop_status"] != "STOP_CONFIRMED"
            or report["stop_dwell_s"] < 2 or checkpoint_digest(frozen["checkpoint"]) != frozen["weights_sha256"]):
        raise ValueError("Historical table success could not be verified")
    decisions = read_rows(historical / "decisions.jsonl")
    measurements = read_rows(historical / "sensor_samples.jsonl")
    world = Path(report["world"])
    scenario = read(world.parent / "scene.json")
    first = decisions[0]["action_submit_mono_ns"]
    elapsed = [(decision["action_submit_mono_ns"] - first) / 1e9 for decision in decisions]
    output = directory / "historical_table_success_first_person.mp4"
    command = ["ffmpeg", "-nostdin", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
               "-s", "640x720", "-r", "12", "-i", "-", "-an", "-c:v", "libx264",
               "-threads", "2", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-n", str(output)]
    write_front(command, historical, decisions, measurements, scenario, elapsed, 12,
                "SmolVLA | historical test | robot view only", report)
    past = dict(path=str(output), run_id=str(historical.relative_to(RESULTS)), scope="First-round formal test",
                views=["robot RGB"], source_episode=str(historical), task=report["task"], outcome=report["outcome"],
                checkpoint=frozen["checkpoint"], weights_sha256=frozen["weights_sha256"],
                world_sha256=digest(world), historical_selection_sha256=digest(freeze_path),
                source_decisions_sha256=digest(historical / "decisions.jsonl"), **video(output))
    atomic_json(output.with_suffix(".json"), past)
    retakes = [render(directory, f"{path.name}_dual_view.mp4", path, "Historical-case retake")
               for path in sorted((RESULTS / "table_dual_view_retakes").glob("*"))
               if (path / "episode.json").is_file() and has_live_capture(path)]
    atomic_json(directory / "VIDEO_MANIFEST.json", dict(historical=past, retakes=retakes))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--include-table-retakes", action="store_true")
    parser.add_argument("--table-evidence", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    if args.table_evidence:
        table_evidence(args.output.resolve())
    else:
        build(args.output.resolve(), args.include_table_retakes)
