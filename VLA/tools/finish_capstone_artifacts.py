#!/usr/bin/python3
"""Publish verified video and local Shadow artifacts after the host run exits."""
import argparse
import json
from pathlib import Path
import re
import subprocess
import time

from update_capstone_reports import RESULTS, ROOT, json_lines, load, strict_student_success


def publish(root, filename, value):
    temp = root / f".{filename}.tmp"
    temp.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temp.replace(root / filename)


def command(root, label, argv):
    start = time.time_ns()
    with (root / f"{label}.log").open("xb") as log:
        result = subprocess.run(argv, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
    with (root / "artifact_exits.jsonl").open("a") as stream:
        stream.write(json.dumps(dict(stage=label, returncode=result.returncode,
                                    started_ns=start, ended_ns=time.time_ns(), argv=list(map(str, argv)))) + "\n")
    return result.returncode


def wait_until_stopped(unit):
    while True:
        state = subprocess.run(["systemctl", "--user", "show", unit, "-p", "ActiveState", "--value"],
                               capture_output=True, text=True, timeout=10, check=True).stdout.strip()
        if state in {"failed", "inactive"}:
            return
        time.sleep(30)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--run", required=True)
    parser.add_argument("--wait-unit", required=True)
    args = parser.parse_args()
    if any(not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]+", run) for run in (args.source, args.run)):
        parser.error("invalid run name")
    if not re.fullmatch(r"smartcam-doornav-[A-Za-z0-9_-]+(?:\.service)?", args.wait_unit):
        parser.error("invalid DoorNav user service")
    source = RESULTS / args.source
    output = RESULTS / args.run
    output.mkdir(exist_ok=False)
    wait_until_stopped(args.wait_unit)
    status = load(source / "capstone_status.json", {})
    terminal = [row for row in json_lines(source / "stages.jsonl") if row["stage"] == "evaluate"]
    if (status.get("returncode") != 0 or status.get("shutdown_status") != "STOP_CONFIRMED"
            or not terminal or terminal[-1]["status"] != "PASS"):
        publish(output, "artifact_status.json", {"video": "BLOCKED", "shadow_release": "BLOCKED",
                "reason": "formal student evaluation or verified cleanup missing", "host_status": status})
        return 1

    valid = []
    rank = {"medium": 0, "easy": 1, "hard": 2}
    for path in (source / "test_student").glob("*/episode.json"):
        case = load(path)
        if case.get("reachable") is True and strict_student_success(path, case)[0] is True:
            valid.append((rank[case["difficulty"]], case["scene"]))
    sorted_cases = [scene for _, scene in sorted(valid)]
    video_runs = []
    video_status = "BLOCKED" if not sorted_cases else "FAIL"
    presentation = None
    for index, scene in enumerate(sorted_cases[:2], 1):
        gpu = subprocess.run(["nvidia-smi", "--query-compute-apps=process_name", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=15)
        if gpu.returncode or any(name.strip() != "/usr/share/rustdesk/rustdesk" for name in gpu.stdout.splitlines()
                                 if name.strip()):
            video_status = "BLOCKED"
            (output / "video_gpu_blocked.log").write_text(gpu.stdout + gpu.stderr)
            break
        video_run = f"{args.run}_video_{index:02d}"
        rc = command(output, video_run, ("/usr/bin/python3", "-B", ROOT / "tools/record_student_demo.py",
                     "--source-run", args.source, "--run", video_run, "--scene", scene))
        video_runs.append(video_run)
        if rc:
            break
        case = RESULTS / video_run / "student_demo" / scene / "episode.json"
        metadata = load(case.parent / "video_capture.json", {})
        if strict_student_success(case, load(case))[0] is True and metadata.get("videos"):
            video_status = "PASS"
            presentation = str((case.parent / "Final_Presentation_DoorNav.mp4").relative_to(ROOT))
            break

    frozen = source / "frozen_evaluation.json"
    release = "doornav-" + args.source
    release_root = output / "shadow_release"
    rc = command(output, "shadow_install", ("/usr/bin/python3", "-B", ROOT / "deployment/release.py",
                 "--root", release_root, "install", "--release", release, "--frozen-evaluation", frozen))
    if rc == 0:
        rc = command(output, "shadow_verify", ("/usr/bin/python3", "-B", ROOT / "deployment/release.py",
                     "--root", release_root, "verify", "--release", release))
    recorded = [run for run in video_runs if (RESULTS / run).is_dir()]
    report_args = ["/usr/bin/python3", "-B", ROOT / "tools/update_capstone_reports.py", args.source,
                   "--reference", "verification_host_002", "--reference", "capstone_001"]
    for run in recorded:
        report_args.extend(("--reference", run))
    reports = command(output, "reports", report_args)
    publish(output, "artifact_status.json", dict(video=video_status, video_runs=recorded,
            shadow_release="PASS" if rc == 0 else "FAIL", report_exitcode=reports,
            selected_checkpoint=load(frozen)["model"], presentation=presentation))
    return int(bool(rc or reports or video_status != "PASS"))


if __name__ == "__main__":
    raise SystemExit(main())
