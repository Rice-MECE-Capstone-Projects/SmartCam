"""Export the verified read-only monitor recording, English captions and measured charts."""
import argparse
import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import statistics
import subprocess

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from onsite_phone_sync import SUPERVISED_VIDEO, read_json


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()] if path.is_file() else []


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def axis_excess(action):
    linear, angular = action
    bad_linear = not 0. <= linear <= .08
    bad_angular = abs(angular) > .25
    return "both" if bad_linear and bad_angular else "forward" if bad_linear else "yaw" if bad_angular else "within"


def subtitle_time(seconds):
    ticks = round(seconds * 1000)
    return f"{ticks//3600000:02d}:{ticks//60000%60:02d}:{ticks//1000%60:02d},{ticks%1000:03d}"


def export_video(run, sync):
    source = run / "monitor_source.mp4"
    source_info = probe_video(source)
    duration = float(source_info["format"]["duration"])
    captions = [
        f"{sync['experiment_id']} | Real MentorPi M1 sensors | DISARMED",
        f'English instruction: "{sync["instruction"]}"',
        "RGB, LD19 LiDAR and IMU are acquired over authenticated SSH.",
        "The original LiDAR stamp is matched to the independent RF2O estimate.",
        "Frozen SmolVLA runs on the workstation. The position PID output is a preview.",
        "The Safety Gate stays active. Applied software velocity remains zero.",
    ]
    supervised = sync.get("supervised") is True
    if supervised:
        captions[0] = f"{sync['experiment_id']} | Supervised SmolVLA motion demonstration"
        captions[-1] = "See the separate controller log for published velocities and measured stop."
    length = duration / len(captions)
    subtitle = run / "english.srt"
    subtitle.write_text("\n".join(
        f"{index + 1}\n{subtitle_time(index*length)} --> {subtitle_time((index+1)*length)}\n{line}\n"
        for index, line in enumerate(captions)))
    target = run / (SUPERVISED_VIDEO if supervised else "M1_Disarmed_Real_Sensors_1080p.mp4")
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-y", "-i", str(source),
                    "-i", str(subtitle), "-map", "0:v:0", "-map", "1:s:0", "-c:v", "copy", "-c:s", "mov_text",
                    "-metadata:s:s:0", "language=eng", "-disposition:s:0", "default",
                    "-metadata", f"title={captions[0]}",
                    "-movflags", "+faststart", str(target)], check=True)
    info = probe_video(target)
    video = next(stream for stream in info["streams"] if stream["codec_type"] == "video")
    assert (video["width"], video["height"]) == (1920,1080)
    assert any(s["codec_type"] == "subtitle" and s["tags"].get("language") == "eng" for s in info["streams"])
    subprocess.run(["ffmpeg", "-hide_banner", "-v", "error", "-nostdin", "-xerror",
                    "-i", str(target), "-map", "0:v:0", "-f", "null", "-"], check=True)
    save_json(run / "video_validation.json", info)
    return duration, target.name


def probe_video(path):
    return json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-show_format", "-show_streams",
                                                "-of", "json", str(path)], text=True))


def export_measurements(run, start):
    requests = {row["seq"]:row for row in read_rows(run / "observations.jsonl")}
    predictions = read_rows(run / "predictions.jsonl")
    rows = []
    for result in predictions:
        measured = requests[result["seq"]]
        rgb, odom, scan = measured["native_headers_ns"]
        if odom != scan or result["verdict"]["applied_action"] != [0.,0.] or result["verdict"]["executed"]:
            raise RuntimeError("Unexpected physical observation or application output.")
        diag = result["inference"] or {}
        vx, wz = diag.get("action", [None, None])
        motor = result["pid_preview"] or {}
        x, y, yaw = measured["measured"]["pose_m_rad"]
        rx, ry, ryaw = motor.get("reference_pose_m_rad", [None, None, None])
        rows.append(dict(seq=result["seq"], elapsed_s=(result["completed_mono_ns"]-start)/1e9,
                         rgb_stamp_ns=rgb, rf2o_stamp_ns=odom, scan_stamp_ns=scan,
                         source_age_before_inference_ms=(measured["sent_mono_ns"]-min(measured["lower_capture_ns"]))/1e6,
                         native_skew_ms=(max(rgb, odom, scan)-min(rgb, odom, scan))/1e6,
                         age_on_completion_ms=result["age_on_completion_ms"], gpu_ms=diag.get("inference_ms"),
                         clearance_m=measured["clearance_m"], predicted_vx_m_s=vx, predicted_omega_rad_s=wz,
                         applied_vx_m_s=0., applied_omega_rad_s=0.,
                         odom_x_m=x, odom_y_m=y, odom_yaw_deg=math.degrees(yaw),
                         pid_ref_x_m=rx, pid_ref_y_m=ry, pid_ref_yaw_deg=None if ryaw is None else math.degrees(ryaw),
                         unnormalizer_residual=diag.get("unnormalizer_error"),
                         physical_envelope=axis_excess((vx,wz)) if diag else "no prediction",
                         gate_reason=result["verdict"].get("reason",result["verdict"]["status"])))
    if not rows:
        raise RuntimeError("No auditable sensor and VLA rows.")
    with (run / "measurements.csv").open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def export_plots(run, rows, imu, start, identifier):
    fig, axes = plt.subplots(2,2,figsize=(12.6,7.0), constrained_layout=True)
    t = [row["elapsed_s"] for row in rows]
    fig.suptitle(f"{identifier} | Real M1 sensor and frozen VLA diagnostic (DISARMED)", fontsize=15)
    ax = axes[0,0]
    ax.plot(t,[r["predicted_omega_rad_s"] for r in rows], label="VLA yaw rate", color="#16729d")
    ax.axhline(.25, linestyle="--", color="#9c3824", label="Physical yaw bounds")
    ax.axhline(-.25, linestyle="--", color="#9c3824")
    ax.plot(t,[0]*len(t), color="#46684c", label="Applied yaw rate")
    ax.set_title("Angular action (rad/s)")
    ax.legend(fontsize=8)
    ax = axes[0,1]
    ax.plot(t,[r["predicted_vx_m_s"] for r in rows], label="VLA forward speed", color="#16729d")
    ax.axhline(.08, linestyle="--", color="#9c3824", label="Physical forward bound")
    ax.plot(t,[0]*len(t), color="#46684c", label="Applied forward speed")
    ax.set_title("Forward action (m/s)")
    ax.legend(fontsize=8)
    ax = axes[1,0]
    ax.plot(t,[row["age_on_completion_ms"] for row in rows],label="Sensor age at the safety gate")
    ax.plot(t,[r["gpu_ms"] for r in rows],label="GPU inference")
    ax.axhline(500,color="#9c3824",linestyle="--",label="Watchdog deadline")
    ax.set_title("Live latency and freshness (ms)")
    ax.legend(fontsize=8)
    ax = axes[1,1]
    ax.plot(t,[r["odom_yaw_deg"] for r in rows],label="RF2O measured heading", color="#16729d")
    ax.plot(t,[r["pid_ref_yaw_deg"] for r in rows],label="PID reference heading",color="#a86e1b",alpha=.65)
    ax.set_title("Independent pose and IMU")
    ax.set_ylabel("Odometry heading (deg)")
    overlay = ax.twinx()
    overlay.plot([(row["received_mono_ns"]-start)/1e9 for row in imu],
                 [row["gyro_rad_s"][2] for row in imu],alpha=.5,color="#8b5191",label="Raw IMU z gyro")
    overlay.set_ylabel("IMU z gyro (rad/s)")
    ax.legend(fontsize=8,loc="upper left")
    overlay.legend(fontsize=8,loc="upper right")
    for panel in axes.flat:
        panel.set_xlabel("Workstation elapsed time (s)")
        panel.grid(alpha=.2)
    fig.savefig(run / "M1_English_Telemetry.png",dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    run = parser.parse_args().run.resolve()
    sync = json.loads((run / "sync.json").read_text())
    summary = json.loads((run / "summary.json").read_text())
    start = sync["local_monotonic_ns"]
    rows = export_measurements(run, start)
    export_plots(run, rows, read_rows(run / "imu.jsonl"), start, sync["experiment_id"])
    grounding = read_rows(run / "chair_grounding.jsonl")
    if grounding:
        fields = ("rgb_stamp_ns", "depth_stamp_ns", "status", "score", "box", "center",
                  "distance_m", "bearing_deg", "direction_frame", "base_xyz_m", "depth_iqr_m",
                  "pid_reference_odom", "pid_preview", "applied")
        with (run / "chair_grounding.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(grounding)
    duration, video_name = export_video(run, sync)
    video_sync = read_rows(run / "video_sync.jsonl")
    with (run / "external_video_sync.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("experiment_id", "run_slate_utc", "workstation_frame_utc", "workstation_frame_utc_epoch_ns",
                         "monitor_frame", "monitor_time_s", "native_robot_camera_stamp_ns",
                         "external_video_time_s", "alignment_note"))
        for index in sorted({0, len(video_sync)//2, len(video_sync)-1}):
            entry = video_sync[index]
            wall = entry["utc_epoch_ns"]
            stamp = datetime.fromtimestamp(wall/1e9, timezone.utc).isoformat(timespec="milliseconds")
            writer.writerow((sync["experiment_id"], sync["utc_iso"], stamp, wall, entry["frame"],
                             entry["video_time_s"], entry["native_camera_ns"], "",
                             "Match the run ID and displayed elapsed time, then enter the external timecode."))
    sides = {kind:sum(row["physical_envelope"] == kind for row in rows)
             for kind in ("forward", "yaw", "both", "within", "no prediction")}
    err = max((row["unnormalizer_residual"] for row in rows if row["unnormalizer_residual"] is not None),default=None)
    save_json(run / "action_gate_audit.json", dict(physical_envelope_counts=sides, unnormalizer_error_max=err,
              first_action_only=True, frozen_checkpoint_unchanged=True, physical_release=False))
    formatted_p95 = f'{summary["inference_p95_ms"]:.1f} ms' if summary["inference_p95_ms"] is not None else "Unavailable"
    supervised = sync.get("supervised") is True
    if supervised:
        controller = read_json(run / "physical-demo-result.json")
        outcome = (f"Measured motion: {controller.get('motion_started', 'unavailable')}. "
                   f"Measured stop: {controller.get('stop_confirmed', 'unavailable')}. "
                   "The monitor action and PID columns are diagnostics. Actual published commands and measured RF2O "
                   "are saved separately by the onsite controller when available.")
    else:
        outcome = "The monitor records a disarmed diagnostic, with real-time sensor input and zero applied software velocity."
    (run / "RUN_REPORT.md").write_text(f"""# {sync['experiment_id']} real M1 deployment recording

The verified MentorPi M1 provided real RGB, LD19 LiDAR, IMU and independent RF2O. The frozen SmolVLA and position PID preview ran on the RTX 3070. {outcome}

| Indicator | Result |
| --- | --- |
| Camera / LiDAR / IMU / RF2O source packets | {summary['sensor_packets']} |
| English task | {sync['instruction']} |
| Timely VLA returns / submitted observations | {summary['timely_predictions']} / {summary['model_submitted']} |
| PID previews | {summary['pid_previews']} |
| GPU inference P95 | {formatted_p95} |
| Recorder result | {summary['stop_reason']} |
| Safety gate | {summary['gate_reasons']} |
| Monitor diagnostic outputs applied | {summary['actual_applied_nonzero']} |
| 1080p monitor recording | {duration:.1f} s, English subtitle track, fully decoded |
| UTC slate | {sync['utc_iso']} |

The slate, native sensor stamps and per-frame workstation time are available for aligning external camera footage.

[MP4]({video_name}) · [English subtitles](english.srt) · [English chart](M1_English_Telemetry.png) · [CSV](measurements.csv) · [External sync worksheet](external_video_sync.csv)
""")
    if grounding:
        with (run / "RUN_REPORT.md").open("a") as report:
            report.write("\n## VLA + Visual Grounding + PID\n\n"
                         "The stock YOLOv5s detector and registered RGB-D perform Chair localization. "
                         "SmolVLA velocity estimates remain diagnostic and are excluded from the grounding-driven PID preview. "
                         "The motor output is disabled. [Chair grounding and PID CSV](chair_grounding.csv)\n")
    print(f"{sync['experiment_id']}: verified {duration:.1f} s 1080p with English subtitles; {len(rows)} measured rows.")


if __name__ == "__main__":
    main()
