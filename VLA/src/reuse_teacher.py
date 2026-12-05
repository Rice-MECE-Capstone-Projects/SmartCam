"""Carry verified teacher episodes from a stopped run into a new run."""
import argparse
from collections import Counter
import fcntl
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import time

from common import ROOT, atomic_json, digest
from dataset import audited_teacher_episode, course_layouts, read_trajectory, verify_images
from shutdown import NO_INSTANCE_STARTED, STOP_CONFIRMED, STOP_UNVERIFIED, episode_directories, instance_state, read_instance


def load(path):
    return json.loads(path.read_text())


def check_course_and_configuration(source, target):
    legacy = source / "source_sha256.json"
    if legacy.is_file():
        hashes = load(legacy)
        manifest = "worlds/course_v2/manifest.json"
    else:
        inputs = load(source / "capstone_inputs.json")
        hashes = inputs["source_sha256"]
        manifest = inputs.get("course_manifest", "worlds/course_v2/manifest.json")
    course = ROOT / manifest
    if course.parent.parent != ROOT / "worlds" or course.name != "manifest.json" or hashes[manifest] != digest(course):
        raise ValueError("source course manifest differs")
    configs = sorted((source / "config_snapshot").glob("*.json"))
    if not configs or {p.name for p in configs} != {p.name for p in (target / "config_snapshot").glob("*.json")}:
        raise ValueError("source and target configuration snapshots differ")
    for original in configs:
        if digest(original) != digest(target / "config_snapshot" / original.name):
            raise ValueError(f"source configuration differs: {original.name}")
    return course.parent


def source_exit_evidence(source):
    stages = [json.loads(line) for line in (source / "stages.jsonl").read_text().splitlines()]
    if not stages or stages[-1]["status"] not in {"PASS", "FAIL_OR_BLOCKED"}:
        raise ValueError("source has no terminal pipeline stage")
    for proc in Path("/proc").glob("[0-9]*"):
        try:
            args = (proc / "cmdline").read_bytes().decode(errors="replace").split("\0")
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
        names = {Path(arg).name for arg in args}
        direct = any(Path(arg).name in {"verify-host", "run-capstone"} and after == source.name
                     for arg, after in zip(args, args[1:]))
        stage = names & {"pipeline.py", "door-nav"} and any(
            arg == "--run" and after == source.name for arg, after in zip(args, args[1:]))
        if direct or stage:
            raise ValueError(f"source runner is still active: pid {proc.name}")
        if "episode.py" in names and any(arg.startswith(f"{source}/") for arg in args):
            raise ValueError(f"source episode is still active: pid {proc.name}")
    instances, unconfirmed_freezes = {}, []
    for directory in episode_directories(source):
        record = read_instance(directory)
        state = instance_state(record)
        relative = str(directory.relative_to(source))
        instances[relative] = dict(status=state, sha256=digest(directory / "instance.json") if record else None)
        if state == STOP_UNVERIFIED:
            raise ValueError(f"source instance has unverified exit: {relative}")
        if state != NO_INSTANCE_STARTED and record.get("clock_freeze_confirmed") is not True:
            unconfirmed_freezes.append(relative)
    if not instances:
        raise ValueError("source has no simulator instance evidence")
    wrappers = ("host_result.json", "host_shutdown.stdout.log")
    return dict(source_run=source.name, verified_at_ns=time.time_ns(), last_stage=stages[-1],
                stage_log_sha256=digest(source / "stages.jsonl"), instances=instances,
                missing_wrapper_records=[name for name in wrappers if not (source / name).is_file()],
                clock_freeze_unconfirmed=unconfirmed_freezes,
                instance_counts=dict(Counter(row["status"] for row in instances.values())))


def recover(source, target):
    worlds = check_course_and_configuration(source, target)
    layouts = course_layouts(worlds)
    folder = target / "teacher"
    folder.mkdir(exist_ok=True)
    recorded, rejected = [], []
    with (source / ".pipeline.lock").open("rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        atomic_json(target / "recovery_source_evidence.json", source_exit_evidence(source))
        for episode in sorted((source / "teacher").glob("*/episode.json")):
            original = episode.parent
            scene = original.name
            layout = layouts.get(scene)
            try:
                rows = audited_teacher_episode(episode, layout)
            except (OSError, ValueError, KeyError) as exc:
                rejected.append(dict(scene=scene, reason=str(exc)))
                continue
            names = ("episode.json", "instance.json", "decisions.jsonl", "actions.jsonl", "sensor_samples.jsonl",
                     "sensor_timing.json")
            evidence = {name: digest(original / name) for name in names}
            rgb = {row["image"]: digest(original / row["image"]) for row in rows}
            provenance = dict(scene=scene, group="teacher", split=layout["split"], frames=len(rows),
                              source_path=str(original.relative_to(ROOT)), sha256=evidence, rgb_sha256=rgb)
            destination = folder / scene
            if destination.exists():
                if load(destination / "reuse_provenance.json") != provenance:
                    raise ValueError(f"target episode provenance differs: {scene}")
                staged = destination
                for name, expected in (evidence | rgb).items():
                    if digest(staged / name) != expected:
                        raise ValueError(f"restored episode checksum mismatch: {scene}/{name}")
            else:
                with TemporaryDirectory(prefix=".restore-", dir=folder) as temporary:
                    staged = Path(temporary) / scene
                    shutil.copytree(original, staged)
                    for name, expected in (evidence | rgb).items():
                        if digest(staged / name) != expected:
                            raise ValueError(f"restored episode checksum mismatch: {scene}/{name}")
                    atomic_json(staged / "reuse_provenance.json", provenance)
                    staged.rename(destination)
            recorded.append({key: value for key, value in provenance.items() if key != "rgb_sha256"})
        atomic_json(target / "reused_episodes.json",
                    dict(source_run=source.name, episodes=recorded, rejected=rejected))
    return recorded


def reuse(source, target, recover_stopped_source=False):
    results = ROOT / "results"
    source, target = source.resolve(), target.resolve()
    if source.parent != results or target.parent != results or source == target:
        raise ValueError("expected two distinct DoorNav run directories")
    if recover_stopped_source:
        return recover(source, target)
    if load(source / "host_result.json")["shutdown_returncode"] != 0:
        raise ValueError("source run shutdown was not confirmed")
    if load(source / "host_shutdown.stdout.log")["status"] != STOP_CONFIRMED:
        raise ValueError("source run does not have STOP_CONFIRMED")
    course = check_course_and_configuration(source, target) / "manifest.json"
    layouts = {x["scene"]: x for x in load(course)}
    audit = load(source / "pilot_sync_audit.json")
    audited = {row["scene"]: row["status"] for row in audit["results"]}
    if audit["eligible"] < 16 or len(audited) != 20:
        raise ValueError("source pilot audit did not pass")
    copied, rejected = [], []
    for group in ("pilot", "teacher"):
        for episode in sorted((source / group).glob("*/episode.json")):
            directory = episode.parent
            meta = load(episode)
            name = directory.name
            layout = layouts.get(name)
            valid_splits = {"pilot"} if group == "pilot" else {"train", "validation"}
            if (not layout or layout["split"] not in valid_splits or name != meta.get("scene")
                    or layout["geometry_sha256"] != meta.get("geometry_sha256") or meta.get("source") != "teacher"
                    or meta.get("stop_status") != STOP_CONFIRMED or meta.get("paused") is not True
                    or instance_state(read_instance(directory)) != STOP_CONFIRMED):
                rejected.append(dict(scene=name, reason="unverified_episode_identity_or_exit"))
                continue
            if group == "pilot":
                if name not in audited:
                    raise ValueError(f"unaudited pilot: {name}")
            else:
                try:
                    if meta["outcome"] != "success" or meta["interventions"]:
                        raise ValueError(meta["outcome"])
                    verify_images(directory, read_trajectory(directory))
                except (OSError, ValueError, KeyError) as exc:
                    rejected.append(dict(scene=name, reason=str(exc)))
                    continue
            paths = (episode, directory / "instance.json", directory / "decisions.jsonl")
            shutil.copytree(directory, target / group / name)
            copied.append(dict(scene=name, group=group, outcome=meta["outcome"],
                               source_path=str(directory.relative_to(ROOT)), sha256={p.name: digest(p) for p in paths}))
    atomic_json(target / "reused_episodes.json", dict(source_run=source.name, episodes=copied, rejected=rejected))
    return copied


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("--recover-stopped-source", action="store_true")
    args = parser.parse_args()
    episodes = reuse(args.source, args.target, args.recover_stopped_source)
    print(json.dumps({"pilot": sum(x["group"] == "pilot" for x in episodes),
                      "teacher": sum(x["group"] == "teacher" for x in episodes)}))
