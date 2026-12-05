"""Record the Gazebo window and render timed, attributed first-person footage."""
import contextlib
import json
import math
import os
import re
from pathlib import Path
import signal
import subprocess
import time

import cv2

from common import INDOOR_RESULTS, ROOT, atomic_json, digest, wrap
from indoor import distances
from record_student_demo import validate_video
from screenshot import find_gazebo_window


OUT = INDOOR_RESULTS


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def gazebo_window(target, child, display):
    until = time.monotonic() + 65
    while time.monotonic() < until and child.poll() is None:
        path = target / "instance.json"
        if path.is_file():
            instance = json.loads(path.read_text())
            temporary = instance.get("volatile_evidence_dir")
            if temporary:
                events = Path(temporary) / "supervisor_events.jsonl"
                if events.is_file():
                    for line in events.read_text().splitlines():
                        try:
                            event = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        if event.get("child") == "gazebo_gui":
                            window = find_gazebo_window(event["pid"], display)
                            if window:
                                return int(window, 16), event["pid"]
        time.sleep(.25)
    raise RuntimeError("this episode's Gazebo window did not become available")


def verify_preflight(path):
    info = validate_video(path)
    video = cv2.VideoCapture(str(path))
    previous = None
    count = changed = 0
    try:
        while True:
            ok, frame = video.read()
            if not ok:
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if gray.std() < 12:
                continue
            count += 1
            if previous is not None and cv2.mean(cv2.absdiff(previous, gray))[0] > .002:
                changed += 1
            previous = gray
    finally:
        video.release()
    return dict(passed=count >= 8 and changed >= 3, changed_frames=changed,
                nonblank_frames=count, probe=str(path), **info)


def capture(target, command, log):
    environment = dict(os.environ, SMARTCAM_REQUIRE_VIDEO_PROBE="1")
    with subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=environment) as child:
        try:
            win, pid = gazebo_window(target, child, os.environ["DISPLAY"])
        except (RuntimeError, OSError, subprocess.SubprocessError) as exc:
            log.write(f"Gazebo window capture unavailable: {exc}\n")
            log.flush()
            return child.wait()
        third = target / "gazebo_third_person.mp4"
        geometry = subprocess.run(["xwininfo", "-id", str(win)], text=True, capture_output=True, timeout=2)
        fields = {k: int(v) for k, v in re.findall(
            r"^\s*(Absolute upper-left X|Absolute upper-left Y|Width|Height):\s*(-?\d+)\s*$",
            geometry.stdout, re.MULTILINE)}
        x = max(0, fields.get("Absolute upper-left X", 0))
        y = max(0, fields.get("Absolute upper-left Y", 0))
        width = min(fields.get("Width", 1440), 1440 - x)
        height = min(fields.get("Height", 900), 900 - y)
        crop = f"crop={width}:{height}:{x}:{y},scale=640:-2"
        args = ["ffmpeg", "-nostdin", "-loglevel", "error", "-n", "-f", "x11grab",
                "-video_size", "1440x900", "-draw_mouse", "0", "-framerate", "12",
                "-i", os.environ["DISPLAY"] + "+0,0",
                "-vf", crop, "-c:v", "libx264", "-threads", "1", "-preset", "ultrafast",
                "-pix_fmt", "yuv420p", str(third)]
        probe = {"passed": False}
        for i in range(3):
            if child.poll() is not None:
                return child.returncode
            preview = target / f"video_preflight_{i}.mp4"
            try:
                subprocess.run([*args[:-1], "-t", "1.0", str(preview)],
                               stdout=log, stderr=subprocess.STDOUT, check=True, timeout=5)
                probe = verify_preflight(preview)
            except (ValueError, OSError, IndexError, subprocess.SubprocessError) as exc:
                probe = {"passed": False, "error": str(exc)}
            if probe["passed"]:
                break
        if not probe["passed"]:
            atomic_json(target / "video_preflight.json", probe)
            return child.wait()
        start = time.monotonic_ns()
        with subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT) as video:
            atomic_json(target / "video_preflight.json", probe)
            result = child.wait()
            if video.poll() is None:
                video.send_signal(signal.SIGINT)
                with contextlib.suppress(subprocess.TimeoutExpired):
                    video.wait(timeout=8)
            if video.poll() is None:
                video.terminate()
        atomic_json(target / "video_capture.json",
                    dict(x11_window=win, gazebo_gui_pid=pid, monotonic_start_ns=start,
                         source="isolated Xvfb display", crop=[x, y, width, height], returncode=video.returncode))
        return result


def encode(target, filename, attribution, presentation_dir=None):
    report = json.loads((target / "episode.json").read_text())
    decisions = read_rows(target / "decisions.jsonl")
    samples = read_rows(target / "sensor_samples.jsonl")
    scenario = json.loads((Path(report["world"]).parent / "scene.json").read_text())
    if not decisions or len(samples) != len(decisions):
        raise ValueError("missing or mismatched RGB and sensor record")
    first = decisions[0]["action_submit_mono_ns"]
    elapsed = [(row["action_submit_mono_ns"] - first) / 1e9 for row in decisions]
    raw = OUT / "08_raw_videos" / f"{target.parent.name}_{attribution.lower()}_{target.name}_front.mp4"
    if raw.exists():
        # Distinct presentation cuts can all refer to the original single-view recording.
        validate_video(raw)
    fps = 12
    cv2.setNumThreads(1)
    command = ["ffmpeg", "-nostdin", "-loglevel", "error", "-n", "-f", "rawvideo",
               "-pixel_format", "bgr24", "-video_size", "640x720", "-framerate", str(fps),
               "-i", "pipe:0", "-c:v", "libx264", "-threads", "2", "-preset", "veryfast",
               "-pix_fmt", "yuv420p", str(raw)]
    if not raw.exists():
        write_front(command, target, decisions, samples, scenario, elapsed, fps, attribution, report)
    return write_presentation(raw, target, filename, attribution, report, first, presentation_dir)


def write_front(command, target, decisions, samples, scenario, elapsed, fps, attribution, report):
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        for i, (decision, sample) in enumerate(zip(decisions, samples, strict=True)):
            frame = cv2.imread(str(target / decision["image"]))
            if frame is None or frame.shape != (240, 320, 3):
                raise ValueError("missing native 320x240 RGB")
            frame = cv2.copyMakeBorder(cv2.resize(frame, (640, 480)), 60, 180, 0, 0,
                                       cv2.BORDER_CONSTANT, value=(22, 24, 29))
            result = decision.get("inference") or {}
            action = decision["raw_action"]
            vals = f"{action[0]:+.3f} m/s    {action[1]:+.3f} rad/s" if action else "Unavailable"
            latency = ((result["completed_ns"] - result["started_ns"]) / 1e6
                       if {"started_ns", "completed_ns"} <= result.keys() else None)
            distance, heading, _ = distances(scenario, sample["truth"])
            diagnostic = (
                f"Evaluation    {distance:.2f} m to surface   "
                f"{math.degrees(abs(wrap(sample['truth']['yaw'] - heading))):.1f} deg heading error"
                if scenario.get("target_present", True) else "Evaluation    requested object absent"
            )
            sim_elapsed = (decision["action_submit_sim_ns"] - decisions[0]["action_submit_sim_ns"]) / 1e9
            applied = decision["applied_action"]
            lines = [
                (24, f"GAZEBO SIMULATION     |     {attribution}"),
                (49, decision["task"]),
                (566, f"{'Teacher action' if attribution == 'AutoTeacher' else 'Model action'}    {vals}"),
                (588, f"Applied    {applied[0]:+.3f} m/s    {applied[1]:+.3f} rad/s"),
                (610, f"Inference {latency:.1f} ms" if latency is not None else "Inference n/a"),
                (632, f"Safety supervisor    {decision['rejection'] or 'allowed'}"),
                (654, diagnostic),
                (676, f"Episode outcome    {report['outcome']}"),
                (699, f"Real-time playback    Wall {elapsed[i]:.2f} s    Sim {sim_elapsed:.2f} s"),
            ]
            for y, line in lines:
                cv2.putText(frame, line, (14, y), cv2.FONT_HERSHEY_SIMPLEX, .55,
                            (238, 240, 245), 1, cv2.LINE_AA)
            end = elapsed[i + 1] if i + 1 < len(elapsed) else elapsed[i] + .25
            for _ in range(max(1, round(end * fps) - round(elapsed[i] * fps))):
                encoder.stdin.write(frame.tobytes())
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError("first-person encoding failed")


def write_presentation(raw, target, filename, attribution, report, first, presentation_dir):
    third = target / "gazebo_third_person.mp4"
    output = (presentation_dir or OUT / "09_demo_videos") / filename
    third_media = None
    third_error = None
    if third.is_file() and (target / "video_capture.json").is_file():
        try:
            third_media = validate_video(third)
        except (IndexError, KeyError, ValueError, subprocess.SubprocessError) as error:
            third_error = f"Capture contains no decodable video: {type(error).__name__}"
    if third_media:
        anchor = json.loads((target / "video_capture.json").read_text())["monotonic_start_ns"]
        offset = max(0, (first - anchor) / 1e9)
        args = ["-ss", str(offset), "-i", str(third), "-i", str(raw), "-filter_complex",
                "[0:v]scale=640:720:force_original_aspect_ratio=decrease,pad=640:720:(ow-iw)/2:(oh-ih)/2[left];"
                "[left][1:v]hstack=shortest=1"]
    elif (target / "scene.png").is_file():
        args = ["-loop", "1", "-framerate", "12", "-i", str(target / "scene.png"), "-i", str(raw),
                "-filter_complex",
                "[0:v]scale=640:720:force_original_aspect_ratio=decrease,pad=640:720:(ow-iw)/2:(oh-ih)/2,"
                "drawtext=text='Gazebo pre-roll screenshot':x=14:y=30:fontsize=20:fontcolor=white[left];"
                "[left][1:v]hstack=shortest=1", "-shortest"]
    else:
        args = ["-i", str(raw), "-vf", "pad=1280:720:(ow-iw)/2:0"]
    subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-n", *args,
                    "-c:v", "libx264", "-threads", "2", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                    str(output)], check=True)
    evidence = dict(path=str(output), method=attribution, outcome=report["outcome"],
                    source_episode=str(target), source_decisions_sha256=digest(target / "decisions.jsonl"),
                    raw_first_person=dict(path=str(raw), **validate_video(raw)), **validate_video(output))
    if third_media:
        evidence["raw_third_person"] = dict(path=str(third), **third_media)
    if third_error:
        evidence["third_person_issue"] = dict(path=str(third), reason=third_error)
    evidence["left_panel"] = ("live Gazebo recording" if third_media else "pre-roll Gazebo screenshot"
                              if (target / "scene.png").is_file() else "none")
    atomic_json(output.with_suffix(".json"), evidence)
    return evidence
