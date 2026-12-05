"""Resume the isolated Gazebo pilot and retain every episode attempt."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from common import INDOOR_RESULTS, ROOT, SAFETY_FAULTS, append_event, atomic_json, digest


OUT = INDOOR_RESULTS
COURSE = ROOT / "worlds/indoor"
BASE = ROOT / "checkpoints/door-6000"
ENV = ROOT / "scripts/ros-env"
EPISODE = ROOT / "src/episode.py"


def episode(entry, group, source, checkpoint=None, fault=None, gui=False, safety_profile="swept"):
    (OUT / "00_project_status").mkdir(parents=True, exist_ok=True)
    target = OUT / group / entry["scene"]
    target.parent.mkdir(parents=True, exist_ok=True)
    status = target / "episode.json"
    if status.exists():
        old = json.loads(status.read_text())
        if old.get("outcome") != "runtime_fault" and not fault and source != "probe":
            return old
    if target.exists():
        target.rename(target.with_name(f"{target.name}.attempt_{time.monotonic_ns()}"))
    command = [str(ENV), "/usr/bin/python3", str(EPISODE),
               str(ROOT / "worlds" / entry.get("course", "indoor") / entry["scene"] / "room.world"), str(target), "--source", source, "--safety-profile", safety_profile]
    if fault:
        command.extend(("--fault", fault))
    if checkpoint:
        command.extend(("--checkpoint", str(checkpoint)))
    if source != "probe":
        command.extend(("--simulation-only", "--startup-evidence", str(OUT / "startup_evidence.json"),
                        "--stop-marker", str(OUT / "STOP_PIPELINE")))
    if gui:
        command.append("--gui")
    with (OUT / "00_project_status/episode_process.log").open("a") as stream:
        if gui:
            sys.path.insert(0, str(ROOT / "tools"))
            from indoor_video import capture
            result = capture(target, command, stream)
        else:
            result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=False).returncode
    report = json.loads(status.read_text()) if status.is_file() else {"outcome": "no_episode_report"}
    append_event(OUT / "00_project_status/episodes.jsonl",
                 dict(group=group, scene=entry["scene"], split=entry["split"],
                      target=entry["target_category"], task=entry["task"], exit_code=result, **{
                          key: report.get(key) for key in ("outcome", "stop_status", "paused", "motion_released", "error",
                                                           "frame_count", "predictions", "path_m")}))
    if report.get("stop_status") != "STOP_CONFIRMED" or report.get("paused") is not True:
        raise RuntimeError(f"Gazebo exit or clock not verified: {target}")
    return report


def promote_safety(entry):
    netns = os.environ["SMARTCAM_INDOOR_NETNS"]
    prefix = f"no_motion_{time.monotonic_ns()}"
    probe = episode(entry, f"{prefix}/demo_probe", "probe")
    if probe["outcome"] != "scene_probe_pass" or probe["motion_released"]:
        raise RuntimeError("stationary sensor and graph checks failed")
    checks = {}
    for fault, reason in SAFETY_FAULTS.items():
        report = episode(entry, f"{prefix}/{fault}", "probe", fault=fault)
        checks[fault] = (report["outcome"] == "scene_probe_pass" and not report["motion_released"]
                         and report["watchdog_reason"] == reason and report["netns"] == netns)
    if not all(checks.values()):
        raise RuntimeError(f"failed isolated heartbeat fault checks: {checks}")
    atomic_json(OUT / "startup_evidence.json",
                dict(faults=checks, netns=netns, probe_group=prefix, boot_id=Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
                     runtime_source_sha256=digest(EPISODE), swept_source_sha256=digest(ROOT / "src/swept_guard.py"), audit_source_sha256=digest(ROOT / "src/audit.cc")))


def main():
    from collections import Counter
    import argparse
    from indoor import NAMES
    p = argparse.ArgumentParser()
    p.add_argument("--pilot", type=int, default=5)
    p.add_argument("--validation", type=int, default=1)
    p.add_argument("--baseline", action="store_true")
    p.add_argument("--student", type=Path)
    p.add_argument("--safety-only", action="store_true")
    p.add_argument("--evaluate", type=Path)
    p.add_argument("--evaluation-group", default="student_final")
    p.add_argument("--test-count", type=int, default=40)
    p.add_argument("--eval-split", choices=("validation", "test"), default="test")
    p.add_argument("--oracle-video", action="store_true")
    p.add_argument("--safety-cases", type=Path)
    p.add_argument("--recording-retake", action="store_true")
    args = p.parse_args()
    if (args.baseline or args.student or args.oracle_video or args.evaluate or args.safety_cases) and not os.environ.get("SMARTCAM_INDOOR_XVFB"):
        os.environ["SMARTCAM_INDOOR_XVFB"] = "1"
        os.execvp("xvfb-run", ["xvfb-run", "-a", "-s", "-screen 0 1440x900x24 -nolisten tcp",
                               sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]])
    manifest = json.loads((COURSE / "manifest.json").read_text())
    promote_safety(manifest[0])
    if args.safety_only:
        return
    if args.oracle_video:
        entry = next(e for e in manifest if e["split"] == "validation" and e["target_category"] == "chair")
        episode(entry, "oracle_video", "teacher", gui=True)
        return
    if args.safety_cases:
        scenarios = json.loads((ROOT / "worlds/indoor_safety/manifest.json").read_text())
        for entry in scenarios:
            episode(dict(entry, course="indoor_safety"), "student_safety", "student", args.safety_cases, gui=True)
        return
    if args.evaluate:
        for entry in [e for e in manifest if e["split"] == args.eval_split][:args.test_count]:
            representative = entry["seed"] in (30000, 30001)
            filmed = representative and args.evaluation_group == "student_final"
            world_entry = dict(entry, course="indoor_video_view") if filmed else entry
            episode(world_entry, args.evaluation_group, "student", args.evaluate, gui=filmed)
        return
    if args.baseline or args.student:
        requested = next(e for e in manifest if e["split"] == "validation" and e["target_category"] == "chair")
        if args.recording_retake:
            entry = dict(requested, course="indoor_video_view")
            episode(entry, "student_retake", "student", args.student, gui=True)
            episode(entry, "oracle_retake", "teacher", gui=True)
        else:
            episode(requested, "student_p0" if args.student else "baseline_p0", "student", args.student or BASE, gui=True)
        return
    for split, minimum in (("train", args.pilot), ("validation", args.validation)):
        counts = Counter()
        for entry in manifest:
            name = entry["target_category"]
            if entry["split"] != split or counts[name] >= minimum:
                continue
            report = episode(entry, "teacher", "teacher")
            counts[name] += report["outcome"] == "success" and report["interventions"] == 0
            if all(counts[name] >= minimum for name in NAMES):
                break
        atomic_json(OUT / f"00_project_status/{split}_teacher_progress.json", dict(counts))
        if any(counts[name] < minimum for name in NAMES):
            raise RuntimeError(f"teacher budget exhausted for {split}: {counts}")


if __name__ == "__main__":
    main()
