"""Convert only audited, successful teacher trajectories into local LeRobot v3 datasets."""
import argparse
from collections import Counter
import json
from pathlib import Path

import av
import numpy as np
from PIL import Image
from lerobot.configs.video import RGBEncoderConfig
from lerobot.datasets.lerobot_dataset import LeRobotDataset

from common import CFG, IMAGE, ROOT, TASK, atomic_json, digest, finite_pair, limited
from shutdown import STOP_CONFIRMED, instance_state, read_instance

FPS = CFG["policy_hz"]
FEATURES = {
    IMAGE: {"dtype": "video", "shape": (240, 320, 3), "names": ("height", "width", "channel")},
    "observation.state": {"dtype": "float32", "shape": (2,), "names": ["linear_x_m_s", "angular_z_rad_s"]},
    "action": {"dtype": "float32", "shape": (2,), "names": ["linear_x_m_s", "angular_z_rad_s"]},
}
REPO = "smartcam/indoor_object_nav_4hz"
LAYOUT_MINIMUMS = {split: CFG[f"dataset_min_{split}"] for split in ("train", "validation")}


def read_trajectory(directory):
    rows = [json.loads(row) for row in (directory / "decisions.jsonl").read_text().splitlines()]
    if len(rows) < 2:
        raise ValueError("too_few_frames")
    for i, row in enumerate(rows):
        if (row["frame_id"] != i or row["episode_id"] != rows[0]["episode_id"]
                or row["action_source"] != "teacher" or row["task"] != rows[0]["task"] or row["rejection"]
                or row["image"] != f"rgb/{i:06d}.png"
                or row["collision"] or not finite_pair(row["state"]) or not finite_pair(row["applied_action"])
                or limited(row["applied_action"]) != row["applied_action"]):
            raise ValueError(f"invalid_teacher_frame_{i}")
        if (not 0 <= row["action_submit_sim_ns"] - row["stamp_ns"] <= 500_000_000
                or not 0 <= row["action_submit_mono_ns"] - row["receive_ns"] <= 500_000_000
                or row["action_submit_mono_ns"] < row["sampled_ns"]):
            raise ValueError(f"invalid_observation_action_order_{i}")
        if i:
            prev = rows[i - 1]
            if not (1 / FPS - .09 <= (row["action_submit_sim_ns"] - prev["action_submit_sim_ns"]) / 1e9 <= 1 / FPS + .09
                    and row["stamp_ns"] > prev["stamp_ns"] and row["action_submit_mono_ns"] > prev["action_submit_mono_ns"]):
                raise ValueError(f"discontinuous_action_horizon_{i}")
    return rows


def verify_images(directory, rows):
    for row in rows:
        with Image.open(directory / row["image"]) as image:
            if image.size != (320, 240):
                raise ValueError("source RGB size")
            image.verify()


def course_layouts(worlds):
    manifest = json.loads((worlds / "manifest.json").read_text())
    if len({entry["scene"] for entry in manifest}) != len(manifest):
        raise ValueError("duplicate scene and language variant")
    for key in ("layout_family", "geometry_sha256", "seed"):
        splits = {}
        for entry in manifest:
            if splits.setdefault(entry[key], entry["split"]) != entry["split"]:
                raise ValueError(f"layout leakage: {key}")
    return {entry["scene"]: entry for entry in manifest}


def audited_teacher_episode(episode, entry):
    meta = json.loads(episode.read_text())
    if (not entry or entry["split"] not in LAYOUT_MINIMUMS or meta["scene"] != entry["scene"]
            or episode.parent.name != entry["scene"] or meta["geometry_sha256"] != entry["geometry_sha256"]):
        raise ValueError("mismatched_layout")
    if (meta["source"] != "teacher" or meta["outcome"] != "success" or meta["paused"] is not True
            or meta["stop_status"] != STOP_CONFIRMED or meta["interventions"] != 0
            or meta["collision"] is not False or meta["motion_released"] is not True):
        raise ValueError(f"ineligible_episode:{meta['outcome']}")
    instance = read_instance(episode.parent)
    if instance_state(instance) != STOP_CONFIRMED or instance.get("clock_freeze_confirmed") is not True:
        raise ValueError("unverified_episode_exit_or_freeze")
    rows = read_trajectory(episode.parent)
    if len(rows) != meta.get("frame_count") or rows[0]["episode_id"] != instance.get("session"):
        raise ValueError("mismatched_frame_count_or_session")
    if any(row["task"] != entry["task"] or row["target_category"] != entry["target_category"]
           or row["scene_id"] != entry["scene"] for row in rows):
        raise ValueError("instruction or object differs from admitted scene")
    verify_images(episode.parent, rows)
    return rows


def audit_teacher(worlds, inputs, output, split=None, scene=None):
    layouts = course_layouts(worlds)
    roots = [inputs / scene] if scene else sorted(path for path in inputs.glob("*") if path.is_dir())
    cases = []
    for directory in roots:
        entry = layouts.get(directory.name)
        if split and (not entry or entry["split"] != split):
            continue
        row = dict(scene=directory.name, split=entry["split"] if entry else None,
                   difficulty=entry["difficulty"] if entry else None)
        try:
            rows = audited_teacher_episode(directory / "episode.json", entry)
            row.update(status="PASS", frames=len(rows))
        except (ValueError, OSError, KeyError) as exc:
            row.update(status="REJECTED", reason=str(exc))
        cases.append(row)
    passed = [row for row in cases if row["status"] == "PASS"]
    counts = {s: sum(row["split"] == s for row in passed) for s in LAYOUT_MINIMUMS}
    frames = {s: sum(row["frames"] for row in passed if row["split"] == s) for s in LAYOUT_MINIMUMS}
    deficits = training_layout_deficits(counts)
    result = dict(counts=counts, frames=frames, layout_deficits=deficits, episodes=cases)
    atomic_json(output, result)
    return result


def audit_pilot(worlds, directory, output):
    manifest = json.loads((worlds / "manifest.json").read_text())
    results = []
    for layout in (entry for entry in manifest if entry["split"] == "pilot"):
        episode = directory / layout["scene"]
        try:
            meta = json.loads((episode / "episode.json").read_text())
            if (meta["source"] != "teacher" or meta["outcome"] != "success"
                    or meta.get("paused") is not True or meta.get("stop_status") != STOP_CONFIRMED
                    or meta.get("interventions") != 0 or meta.get("geometry_sha256") != layout["geometry_sha256"]):
                raise ValueError(f"ineligible pilot outcome: {meta['outcome']}")
            rows = read_trajectory(episode)
            verify_images(episode, rows)
            ages = [(row["action_submit_sim_ns"] - row["stamp_ns"]) / 1e9 for row in rows]
            intervals = np.diff([row["action_submit_sim_ns"] for row in rows]) / 1e9
            results.append(dict(scene=layout["scene"], status="PASS", frames=len(rows),
                                max_observation_age_s=max(ages), min_action_interval_s=float(min(intervals)),
                                max_action_interval_s=float(max(intervals))))
        except (ValueError, OSError, KeyError) as exc:
            results.append(dict(scene=layout["scene"], status="REJECTED", reason=str(exc)))
    eligible = sum(row["status"] == "PASS" for row in results)
    atomic_json(output, dict(eligible=eligible, n=len(results), results=results))
    if len(results) != 20 or eligible < 16:
        raise RuntimeError("pilot needs 20 audited attempts and at least 16 usable, synchronized demonstrations")


def create(root):
    return LeRobotDataset.create(repo_id=REPO, root=root, fps=FPS, features=FEATURES,
                                 robot_type="mentorpi_m1_differential_gazebo", video_backend="pyav",
                                 rgb_encoder=RGBEncoderConfig(vcodec="h264"), encoder_threads=2)


def add_episode(dataset, frames):
    for image, state, action, task in frames:
        dataset.add_frame({IMAGE: image, "observation.state": np.asarray(state, np.float32),
                           "action": np.asarray(action, np.float32), "task": task})
    dataset.save_episode()


def load(root, chunk_size):
    return LeRobotDataset(REPO, root=root, delta_timestamps={"action": [i / FPS for i in range(chunk_size)]},
                          video_backend="pyav")


def validate(root, chunk_size):
    dataset = load(root, chunk_size)
    if set(dataset.features) - set(FEATURES) - {"timestamp", "frame_index", "episode_index", "index", "task_index"}:
        raise ValueError("unexpected policy feature")
    table = dataset.hf_dataset
    task_ids = np.asarray(table["task_index"])
    actions = np.asarray(table["action"], dtype=np.float32)
    states = np.asarray(table["observation.state"], dtype=np.float32)
    ts = np.asarray(table["timestamp"], dtype=np.float64)
    episodes = np.asarray(table["episode_index"])
    frame_indices = np.asarray(table["frame_index"])
    absolute_indices = np.asarray(table["index"])
    size = len(dataset)
    if (not size or dataset.fps != FPS or actions.shape != (size, 2) or states.shape != (size, 2)
            or not np.array_equal(absolute_indices, np.arange(size))
            or not all(np.isfinite(values).all() for values in (ts, actions, states))):
        raise ValueError("dataset frame table contract")
    boundaries = np.r_[0, np.flatnonzero(episodes[1:] != episodes[:-1]) + 1, size]
    if (len(boundaries) != dataset.num_episodes + 1
            or not np.array_equal(episodes[boundaries[:-1]], np.arange(dataset.num_episodes))):
        raise ValueError("duplicate or discontinuous episode indices")
    offsets = np.arange(chunk_size)
    for episode_idx, (begin, end) in enumerate(zip(boundaries[:-1], boundaries[1:])):
        count = end - begin
        if (len(set(task_ids[begin:end])) != 1 or not np.array_equal(frame_indices[begin:end], np.arange(count))
                or not np.allclose(ts[begin:end], np.arange(count) / FPS, rtol=0, atol=1e-4)):
            raise ValueError("dataset frame or timestamp discontinuity")
        for i in range(int(begin), int(end)):
            indices, masks = dataset.reader._get_query_indices(i, episode_idx)
            if (not np.array_equal(indices["action"], np.minimum(i + offsets, end - 1))
                    or not np.array_equal(np.asarray(masks["action_is_pad"]), i + offsets >= end)):
                raise ValueError(f"incorrect action window or mask at {i}")
        for i in sorted({int(begin), int(end - 1)}):
            frame = dataset[i]
            padding = np.arange(chunk_size) >= end - i
            expected = actions[i:min(i + chunk_size, end)]
            if (tuple(frame[IMAGE].shape) != (3, 240, 320) or tuple(frame["action"].shape) != (chunk_size, 2)
                    or frame["task"] != dataset.meta.tasks.index[int(task_ids[i])] or not np.isfinite(np.asarray(frame[IMAGE])).all()
                    or not np.array_equal(np.asarray(frame["observation.state"]), states[i])
                    or not np.array_equal(np.asarray(frame["action_is_pad"]), padding)
                    or not np.array_equal(np.asarray(frame["action"])[~padding], expected)):
                raise ValueError(f"episode boundary or roundtrip contract at {i}")
    decoded = 0
    for path in sorted((Path(root) / "videos" / IMAGE).rglob("*.mp4")):
        with av.open(str(path)) as video:
            for decoded_frame in video.decode(video=0):
                if (decoded_frame.width, decoded_frame.height) != (320, 240):
                    raise ValueError(f"unexpected decoded RGB dimensions: {path}")
                decoded += 1
    if decoded != size:
        raise ValueError(f"decoded RGB frame count {decoded} does not match frame table {size}")
    return dict(episodes=dataset.num_episodes, frames=len(dataset), fps=dataset.fps,
                rgb_shape=[3, 240, 320], action_shape=[chunk_size, 2],
                end_mask=frame["action_is_pad"].tolist(), validated_episode_boundaries=dataset.num_episodes,
                decoded_video_frames=decoded, validated_action_windows=size)


def training_layout_deficits(counts):
    return {split: minimum - counts.get(split, 0) for split, minimum in LAYOUT_MINIMUMS.items()
            if counts.get(split, 0) < minimum}


def require_training_dataset(report):
    if report.get("status") != "PASS":
        raise ValueError("audited simulator teacher dataset required")
    counts = report.get("counts", {})
    deficits = training_layout_deficits(counts)
    if deficits:
        raise ValueError(f"dataset is below configured layout budgets: {deficits}")
    for split in LAYOUT_MINIMUMS:
        verified = report.get("splits", {}).get(split, {})
        if (verified.get("episodes") != counts[split]
                or verified.get("validated_episode_boundaries") != counts[split]
                or not verified.get("frames")
                or verified.get("decoded_video_frames") != verified["frames"]):
            raise ValueError(f"missing frame decode or episode boundary verification: {split}")


def require_training_integrity(root, report):
    require_training_dataset(report)
    manifest = (ROOT / report.get("course_manifest", "worlds/course_v2/manifest.json")).resolve()
    if manifest.name != "manifest.json" or manifest.parent.parent != ROOT / "worlds":
        raise ValueError("expected an audited project course manifest")
    course = manifest.parent
    layouts = course_layouts(course)
    splits = report["selected_layouts_by_split"]
    if report["layout_manifest_sha256"] != digest(course / "manifest.json"):
        raise ValueError("layout manifest has changed since conversion")
    if (report["normalization"] != "train/meta/stats.json"
            or digest(root / report["normalization"]) != report["normalization_sha256"]):
        raise ValueError("train normalization statistics differ from audited conversion")
    for split in LAYOUT_MINIMUMS:
        names = splits[split]
        counts = report["splits"][split]
        if (len(names) != len(set(names)) or len(names) != report["counts"][split]
                or any(layouts[name]["split"] != split for name in names)
                or counts["validated_action_windows"] != counts["frames"]):
            raise ValueError(f"layout split or action mask audit mismatch: {split}")


def convert(worlds, inputs, output):
    mapping = course_layouts(worlds)
    output.mkdir(parents=True, exist_ok=False)
    found, rejected, counts, chosen, stats = {}, [], Counter(), set(), {}
    for episode in sorted(inputs.glob("*/episode.json")):
        entry = mapping.get(episode.parent.name)
        try:
            rows = audited_teacher_episode(episode, entry)
        except (ValueError, OSError, KeyError) as exc:
            rejected.append(dict(path=str(episode), reason=str(exc)))
            continue
        split = entry["split"]
        if split not in found:
            found[split] = create(output / split)
            stats[split] = Counter()
        def frames():
            for row in rows:
                with Image.open(episode.parent / row["image"]) as image:
                    rgb = np.asarray(image.convert("RGB")).copy()
                v, w = row["applied_action"]
                name = "zero" if v == w == 0 else "left" if w > .05 else "right" if w < -.05 else "straight"
                stats[split][name] += 1
                yield rgb, row["state"], row["applied_action"], row["task"]
        add_episode(found[split], frames())
        chosen.add(entry["scene"])
        counts[split] += 1
    for dataset in found.values():
        dataset.finalize()
    checks = {split: validate(output / split, CFG["chunk_size"]) for split in found}
    counts = {split: counts[split] for split in LAYOUT_MINIMUMS}
    deficits = training_layout_deficits(counts)
    result = dict(status="BLOCKED" if deficits else "PASS", layout_deficits=deficits,
                  normalization="train/meta/stats.json", splits=checks, rejected=rejected,
                  normalization_sha256=digest(output / "train/meta/stats.json") if counts["train"] else None,
                  course_manifest=str((worlds.resolve() / "manifest.json").relative_to(ROOT)),
                  layout_manifest_sha256=digest(worlds / "manifest.json"),
                  selected_layouts_by_split={split: sorted(name for name in chosen if mapping[name]["split"] == split)
                                             for split in LAYOUT_MINIMUMS},
                  counts=counts, selected_layouts=sorted(chosen), action_distribution=stats)
    atomic_json(output / "dataset_validation.json", result)
    require_training_integrity(output, result)
    return result


def fixture(output, sample):
    # This fixture is excluded from every collection root and training manifest.
    output.mkdir(parents=True, exist_ok=False)
    with Image.open(sample) as img:
        rgb = np.asarray(img.convert("RGB").resize((320, 240))).copy()
    dataset = create(output / "fixture")
    add_episode(dataset, [(rgb, [i * .02, 0.], [i * .02 + .01, .1], TASK) for i in range(6)])
    add_episode(dataset, [(rgb, [.1, .2], [.1, -.2], TASK) for _ in range(4)])
    dataset.finalize()
    check = validate(output / "fixture", CFG["chunk_size"])
    ds = load(output / "fixture", CFG["chunk_size"])
    if (not np.allclose(ds[0]["action"][0], [.01, .1]) or not np.allclose(ds[0]["action"][1], [.03, .1])
            or not bool(ds[5]["action_is_pad"][1:].all()) or not np.allclose(ds[6]["action"][0], [.1, -.2])):
        raise ValueError("action index or episode boundary regression")
    atomic_json(output / "dataset_validation.json", dict(status="PASS", dataset="API fixture only", **check))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    subs = parser.add_subparsers(dest="command", required=True)
    test = subs.add_parser("fixture")
    test.add_argument("output", type=Path)
    test.add_argument("sample", type=Path)
    build = subs.add_parser("convert")
    build.add_argument("worlds", type=Path)
    build.add_argument("inputs", type=Path)
    build.add_argument("output", type=Path)
    pilot = subs.add_parser("audit-pilot")
    pilot.add_argument("worlds", type=Path)
    pilot.add_argument("inputs", type=Path)
    pilot.add_argument("output", type=Path)
    audit = subs.add_parser("audit-teacher")
    audit.add_argument("worlds", type=Path)
    audit.add_argument("inputs", type=Path)
    audit.add_argument("output", type=Path)
    audit.add_argument("--split", choices=LAYOUT_MINIMUMS)
    audit.add_argument("--scene")
    args = parser.parse_args()
    if args.command == "fixture":
        fixture(args.output, args.sample)
    elif args.command == "audit-pilot":
        audit_pilot(args.worlds, args.inputs, args.output)
    elif args.command == "audit-teacher":
        audit_teacher(args.worlds, args.inputs, args.output, args.split, args.scene)
    else:
        convert(args.worlds, args.inputs, args.output)
