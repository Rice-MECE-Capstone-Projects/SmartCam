#!/usr/bin/python3
"""Record a fresh isolated student replay and its Gazebo-owned X11 window."""
import argparse
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from common import append_event, atomic_json, digest


def load(path):
    return json.loads(path.read_text())


def rows(path):
    if not path.is_file():
        return []
    data = path.read_text()
    return [json.loads(line) for line in data.splitlines(keepends=True) if line.endswith("\n")]


@contextmanager
def logged_child(out, name, argv):
    started = time.monotonic_ns()
    with (out / f"{name}.log").open("xb") as log:
        child = subprocess.Popen(argv, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log,
                                 stderr=subprocess.STDOUT, start_new_session=True)
        try:
            yield child, started
        finally:
            append_event(out / "video_child_exits.jsonl", dict(name=name, pid=child.pid, argv=list(map(str, argv)),
                         returncode=child.poll(), started_mono_ns=started, ended_mono_ns=time.monotonic_ns()))


def run(out, name, *argv):
    with logged_child(out, name, argv) as (child, _):
        return child.wait()


def stop(child, sig=signal.SIGTERM, seconds=25):
    if child.poll() is None:
        child.send_signal(sig)
        return child.wait(timeout=seconds)
    return child.returncode


def gazebo_window(episode, child, display):
    deadline = time.monotonic() + 45
    while time.monotonic() < deadline and child.poll() is None:
        record = episode / "instance.json"
        if record.is_file():
            temporary = load(record).get("volatile_evidence_dir")
            if temporary:
                buffer = Path(temporary)
                if buffer.parent != Path("/dev/shm") or not buffer.name.startswith("smartcam-doornav-"):
                    raise ValueError("invalid simulator evidence buffer")
                event = next((row for row in rows(buffer / "supervisor_events.jsonl")
                              if row.get("child") == "gazebo_gui"), None)
                if event:
                    listing = subprocess.run(["xprop", "-display", display, "-root", "_NET_CLIENT_LIST"],
                                             capture_output=True, text=True, timeout=2, check=True).stdout
                    for window in re.findall(r"0x[0-9a-fA-F]+", listing):
                        report = subprocess.run(["xprop", "-display", display, "-id", window, "_NET_WM_PID"],
                                                capture_output=True, text=True, timeout=2)
                        owner = re.search(r"=\s*(\d+)\s*$", report.stdout)
                        if report.returncode == 0 and owner and int(owner[1]) == event["pid"]:
                            return int(window, 16), event["pid"]
        time.sleep(.15)
    raise RuntimeError("this episode's Gazebo window did not become available")


def render_front(episode):
    decisions = rows(episode / "decisions.jsonl")
    if len(decisions) < 2 or any(row["action_source"] != "student" for row in decisions):
        raise ValueError("student replay did not record two decisions")
    first = decisions[0]["action_submit_mono_ns"]
    base = decisions[0]["action_submit_sim_ns"]
    times = [(row["action_submit_mono_ns"] - first) / 1e9 for row in decisions]
    fps = 12
    writer = cv2.VideoWriter(str(episode / "front_raw.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (640, 480))
    if not writer.isOpened():
        raise RuntimeError("cannot start front evidence encoding")
    try:
        for i, decision in enumerate(decisions):
            frame = cv2.imread(str(episode / decision["image"]))
            if frame is None or frame.shape != (240, 320, 3):
                raise ValueError("recorded student frame failed to decode")
            frame = cv2.resize(frame, (640, 480), interpolation=cv2.INTER_LINEAR)
            cv2.rectangle(frame, (0, 403), (640, 480), (18, 20, 22), -1)
            v, w = decision["applied_action"]
            sim = (decision["action_submit_sim_ns"] - base) / 1e9
            reason = decision["rejection"] or "student candidate"
            for y, label in ((422, f"STUDENT  |  wall {times[i]:.2f}s  |  sim {sim:.2f}s"),
                             (445, f"Applied v {v:+.3f} m/s   w {w:+.3f} rad/s   {reason}"),
                             (468, f"Monotonic submit {decision['action_submit_mono_ns']} ns")):
                cv2.putText(frame, label, (12, y), cv2.FONT_HERSHEY_SIMPLEX, .48, (230, 233, 237), 1, cv2.LINE_AA)
            end = times[i+1] if i+1 < len(times) else times[i] + .25
            for _ in range(max(1, round(end * fps) - round(times[i] * fps))):
                writer.write(frame)
    finally:
        writer.release()
    return first


def validate_video(path):
    probe = subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
                            "-show_entries", "stream=codec_name,width,height,nb_read_frames:format=duration",
                            "-of", "json", str(path)], check=True, capture_output=True, text=True, timeout=45)
    result = json.loads(probe.stdout)
    stream = result["streams"][0]
    if int(stream["nb_read_frames"]) < 2 or float(result["format"]["duration"]) <= 0:
        raise ValueError(f"invalid recorded duration: {path}")
    return dict(sha256=digest(path), **stream, duration_s=float(result["format"]["duration"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", required=True)
    parser.add_argument("--run", required=True)
    parser.add_argument("--scene", required=True)
    args = parser.parse_args()
    if any(not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]+", name)
           for name in (args.source_run, args.run, args.scene)):
        parser.error("invalid run or scene name")
    display = os.environ.get("DISPLAY")
    if not display:
        parser.error("the approved Ubuntu DISPLAY is required")
    source = ROOT / "results" / args.source_run
    candidate = load(source / "test_student" / args.scene / "episode.json")
    if candidate["source"] != "student" or candidate["paused"] is not True or candidate["stop_status"] != "STOP_CONFIRMED":
        raise ValueError("selected test episode has no verified student evidence")
    freeze = load(source / "frozen_evaluation.json")
    model = Path(freeze["model"])
    if any(digest(model / file) != expected for file, expected in freeze["model_files"].items()):
        raise ValueError("frozen model files changed")
    manifest = (ROOT / freeze.get("course_manifest", "worlds/course_v2/manifest.json")).resolve()
    if manifest.name != "manifest.json" or manifest.parent.parent != ROOT / "worlds" or digest(manifest) != freeze["manifest_sha256"]:
        raise ValueError("frozen world manifest changed")
    world = manifest.parent / args.scene / "room.world"
    out = ROOT / "results" / args.run
    episode = out / "student_demo" / args.scene
    def interrupt(*_):
        raise InterruptedError("video run was stopped")

    signal.signal(signal.SIGINT, interrupt)
    signal.signal(signal.SIGTERM, interrupt)
    with (ROOT / "build/host-capstone.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        out.mkdir(exist_ok=False)
        capture_start, rc = None, 1
        try:
            if run(out, "safety", ROOT / "door-nav", "verify-safety", "--run", args.run, "--course", manifest.parent.name):
                raise RuntimeError("video run no-motion gate failed")
            command = (ROOT / "scripts/ros-env", "/usr/bin/python3", ROOT / "src/episode.py", world, episode,
                       "--source", "student", "--simulation-only", "--gui", "--checkpoint", model,
                       "--startup-evidence", out / "startup_evidence.json", "--stop-marker", out / "STOP_PIPELINE")
            with logged_child(out, "student", command) as (child, _):
                try:
                    window, gui_pid = gazebo_window(episode, child, display)
                    third = episode / "gazebo_third_person.mp4"
                    ffmpeg = ("ffmpeg", "-nostdin", "-v", "error", "-n", "-f", "x11grab", "-draw_mouse", "0",
                              "-window_id", str(window), "-framerate", "12", "-i", display,
                              "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-an", "-c:v", "libx264",
                              "-pix_fmt", "yuv420p", "-preset", "ultrafast", "-threads", "1", third)
                    with logged_child(out, "record_gazebo", ffmpeg) as (recorder, capture_start):
                        try:
                            rc = child.wait()
                        finally:
                            stop(recorder, signal.SIGINT, 8)
                    atomic_json(episode / "video_capture.json",
                                dict(window=window, gazebo_gui_pid=gui_pid, capture_start_monotonic_ns=capture_start,
                                     source_run=args.source_run, frozen_weights_sha256=freeze["weights_sha256"], child_returncode=rc))
                finally:
                    stop(child)
        finally:
            if run(out, "shutdown", ROOT / "door-nav", "shutdown", "--run", args.run):
                raise RuntimeError("video run shutdown not verified")
        if rc:
            raise RuntimeError(f"video replay exited {rc}; preserved partial files")
        first = render_front(episode)
        if run(out, "encode_front", "ffmpeg", "-nostdin", "-v", "error", "-n", "-i", episode / "front_raw.mp4",
               "-c:v", "libx264", "-threads", "2", "-pix_fmt", "yuv420p", episode / "front.mp4"):
            raise RuntimeError("first-person video encoding failed")
        if not capture_start:
            raise RuntimeError("Gazebo third-person capture unavailable")
        offset = max(0., (first - capture_start) / 1e9)
        if run(out, "encode_presentation", "ffmpeg", "-nostdin", "-v", "error", "-n",
               "-i", episode / "front.mp4", "-ss", str(offset), "-i", episode / "gazebo_third_person.mp4",
               "-filter_complex", "[0:v]scale=640:480[left];[1:v]scale=640:480:force_original_aspect_ratio=decrease,pad=640:480:(ow-iw)/2:(oh-ih)/2[right];[left][right]hstack=shortest=1",
               "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-threads", "2", episode / "Final_Presentation_DoorNav.mp4"):
            raise RuntimeError("presentation encoding failed")
        freeze_out = load(episode / "video_capture.json")
        videos = {name: validate_video(episode / name) for name in
                  ("front.mp4", "gazebo_third_person.mp4", "Final_Presentation_DoorNav.mp4")}
        atomic_json(episode / "video_capture.json", dict(freeze_out, first_action_monotonic_ns=first,
                    third_view_trim_s=offset, replay_outcome=load(episode / "episode.json")["outcome"], videos=videos))


if __name__ == "__main__":
    raise SystemExit(main())
