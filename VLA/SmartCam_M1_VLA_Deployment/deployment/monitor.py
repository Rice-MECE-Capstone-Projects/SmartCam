"""Read-only rendering of verified or explicitly unavailable telemetry."""
import math

import cv2
import numpy as np

MODES = ("Gazebo", "Recorded Replay", "Physical Shadow", "Live Read-only Recording",
         "VLA + Visual Grounding + PID", "Supervised M1 telemetry")


def show_value(value, unit=""):
    if value is None:
        return "Unavailable"
    if isinstance(value, (list, tuple)):
        if len(value) == 3:
            return f"vx {value[0]:+.3f} vy {value[1]:+.3f} m/s w {value[2]:+.3f} rad/s"
        return f"{value[0]:+.3f} m/s   {value[1]:+.3f} rad/s"
    if isinstance(value, (int, float)):
        return f"{value:.1f}{unit}"
    return str(value)


def monitor(rgb, data):
    mode = data["mode"]
    if mode not in MODES:
        raise ValueError("Unknown telemetry source")
    frame = np.full((720, 1180, 3), (29, 23, 18), dtype=np.uint8)

    def write(value, x, y, scale=.55, color=(215, 222, 231)):
        cv2.putText(frame, str(value), (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)

    write("SmartCam / " + mode, 27, 48, 1.05, (222, 247, 124))
    write(data.get("instruction") or "Awaiting language instruction", 27, 82, .65)
    if data.get("model"):
        write("Model: " + data["model"], 700, 48, .60)
    if rgb is not None:
        frame[108:588, 27:667] = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), (640, 480))
    else:
        frame[108:588, 27:667] = (40, 33, 29)
        write("Robot RGB unavailable", 215, 351, .68)
    action = data.get("predicted")
    applied = [0., 0.] if mode == "Physical Shadow" else data.get("applied")

    def pose(key):
        value = data.get(key)
        if value is None:
            return None
        x, y, yaw = value
        return f"x {x:+.3f} m   y {y:+.3f} m   yaw {math.degrees(yaw):+.1f} deg"

    fields = (
        ("Predicted linear velocity", action[0] if action is not None else None, " m/s"),
        ("Predicted angular velocity", action[1] if action is not None else None, " rad/s"),
        ("Published / inhibited command", applied, ""),
        ("PID reference in odom", pose("pid_reference"), ""),
        ("RF2O measured pose in odom", pose("measured_pose"), ""),
        ("Inference latency", data.get("latency_ms"), " ms"),
        ("Observation age", data.get("age_ms"), " ms"),
        ("LiDAR clearance", data.get("clearance_m"), " m"),
        ("PID command (preview)", data.get("pid_output", data.get("rf2o")), ""),
        ("IMU status", data.get("imu"), ""),
        ("Safety Gate", data.get("safety"), ""),
        ("Connection", data.get("connection"), ""),
    )
    for index, (name, value, unit) in enumerate(fields):
        y = 107 + 46*index
        write(name, 701, y, .51, (140, 155, 174))
        if isinstance(value, (int, float)) and name.startswith("Predicted"):
            display = f"{value:+.3f}{unit}"
        else:
            display = show_value(value, unit)
        write(display[:52], 701, y+22, .60)
    if data.get("elapsed") is not None:
        write(f"{data['elapsed']:.1f} s   /   {data.get('recording', 'Not recording')}", 27, 620, .60)
    if marker := data.get("sync_marker"):
        write(marker, 27, 658, .52, (140, 155, 174))
    if mode == "Physical Shadow":
        controls = data.get("controls", "1 Chair   2 Table   3 Sofa   4 Trash bin   S Snapshot   Q Close")
        write(controls, 27, 658, .54)
    footer = ("Physical commands and measured stop are logged by the onsite controller" if mode == "Supervised M1 telemetry"
              else "DISARMED / Zero applied software velocity" if mode == "Live Read-only Recording"
              else "Viewing only. Physical actuation disabled.")
    write(footer, 27, 692, .52, (222, 247, 124))
    return frame
