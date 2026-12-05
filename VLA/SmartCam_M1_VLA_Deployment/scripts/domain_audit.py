"""Characterize archived physical signals and compare the simulator input setup."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import sys
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import cv2
import numpy as np

KIT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KIT / "deployment"))
from physical_adapter import rgb_image


def hash_bytes(value):
    return sha256(value).hexdigest()


def stats(bgr):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return dict(luminance_q05_q50_q95=[float(round(value, 2)) for value in np.percentile(gray, (5, 50, 95))],
                fraction_dark=float(np.mean(gray <= 8)), fraction_bright=float(np.mean(gray >= 247)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--elec555", required=True, type=Path)
    parser.add_argument("--simulation-episode", required=True, type=Path)
    parser.add_argument("--simulation-urdf", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    report = args.elec555 / "reports/m1_master_X8awtV"
    camera_info = args.elec555 / "inspections/pilot_white_o0hOzg/background_oJEJd0/camera_info.json"
    rgb_info = json.loads(camera_info.read_text())["rgb"]
    raw = report / "camera_sample/rgb.png"
    physical = cv2.imread(str(raw))
    simulated_path = args.simulation_episode / "rgb/000000.png"
    simulated = cv2.imread(str(simulated_path))
    if physical.shape != (480, 640, 3) or simulated.shape != (240, 320, 3):
        raise ValueError("Unexpected archived RGB shape")
    meta = json.loads((report / "camera_sample/metadata.json").read_text())
    if meta["rgb_encoding"] != "bgr8":
        raise ValueError("Archived camera encoding changed")
    message = SimpleNamespace(height=480, width=640, encoding=meta["rgb_encoding"],
                              step=1920, data=physical.tobytes())
    preprocessed = cv2.resize(rgb_image(message), (320, 240), interpolation=cv2.INTER_AREA)
    if not np.array_equal(preprocessed, cv2.cvtColor(cv2.resize(physical, (320, 240),
            interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)):
        raise ValueError("Physical RGB byte conversion does not preserve color")
    fx, _, cx = rgb_info["k"][:3]
    fov = math.atan(cx / fx) + math.atan((rgb_info["width"] - cx) / fx)
    tree = ET.parse(args.simulation_urdf)
    nominal_fov = float(tree.findtext(".//horizontal_fov"))
    static = report / "static_transforms.txt"
    transforms = {child: (list(map(float, xyz.split(","))), list(map(float, quat.split(","))))
                  for child, xyz, quat in re.findall(r"-> (\w+) xyz=\(([^)]+)\) quat=\(([^)]+)\)",
                                                     static.read_text())}
    physical_z = transforms["base_link"][0][2] + transforms["depth_cam"][0][2]
    simulated_z = sum(float(tree.find(f".//joint[@name='{name}']/origin").get("xyz").split()[2])
                      for name in ("base_footprint_to_base_link", "cam_Joint"))
    qx, qy, qz, qw = transforms["ascamera_color_0"][1]
    horizontal = math.hypot(2 * (qx * qz + qy * qw), 2 * (qy * qz - qx * qw))
    pitch_deg = math.degrees(math.atan2(1 - 2 * (qx*qx+qy*qy), horizontal))
    lidar = json.loads((report / "lidar_final_metadata.json").read_text())["/scan_raw"]
    camera = json.loads((report / "camera_metadata.json").read_text())["/ascamera/camera_publisher/rgb0/image"]
    result = {
        "input_status": "archived_real_M1_RGB_and_sensor_metadata_only",
        "camera_mount_z_m": {"physical_reported_tf": physical_z, "sim_nominal": simulated_z,
                            "physical_mount_metrology": "UNVERIFIED"},
        "camera_pitch": {"physical_reported_tf_deg_up": pitch_deg, "sim_nominal_deg_up": 0.0,
                         "source": str(static),
                         "independent_physical_calibration": "UNVERIFIED"},
        "field_of_view_rad": {"physical_from_reported_camera_info": fov, "simulation_nominal": nominal_fov,
                             "simulation_stress": fov},
        "rgb": {"physical_shape": list(physical.shape), "model_pixels": list(preprocessed.shape),
                "recorded_encoding": meta["rgb_encoding"], "model_color_order": "RGB",
                "physical_file_sha256": hash_bytes(raw.read_bytes()),
                "resized_rgb_sha256": hash_bytes(preprocessed.tobytes()),
                "source": str(raw), "source_camera_info": str(camera_info),
                "archived_physical_sample": stats(physical), "archived_gazebo_sample": stats(simulated),
                "ros_input_transport": "raw sensor_msgs/Image",
                "exposure_curve": "UNVERIFIED", "motion_blur": "UNVERIFIED", "lighting_calibration": "UNVERIFIED",
                "room_and_target_textures": "archived laboratory scene versus simulated primitive materials"},
        "sensor_rates_hz": {"archived_wifi_rgb_with_cloud_and_depth": camera["arrival_hz"],
                            "archived_wifi_scan": lidar["arrival_hz"], "simulation_rgb_config": 16,
                            "simulation_scan_config": 10, "current_physical_rates": "UNVERIFIED"},
        "clock_and_transport": {"archived_cam_host_minus_robot_seconds": camera["receipt_minus_header_sec"],
                                "physical_subscriber_qos": "Sensor Data profile",
                                "live_delay_drop_and_sync_under_load": "UNVERIFIED",
                                "gazebo_and_physical_clock_domains_are_separate": True},
        "base": {"simulation_wheel_separation_m": float(tree.findtext(".//wheel_separation")),
                 "simulation_wheel_diameter_m": float(tree.findtext(".//wheel_diameter")),
                 "simulation_wheel_mu": float(tree.findtext(".//mu1")),
                 "evaluation_footprint_radius_m": .14, "actual_wheel_and_footprint_metrology": "UNVERIFIED",
                 "physical_acceleration_deceleration_and_delay": "UNVERIFIED", "physical_floor_friction": "UNVERIFIED",
                 "physical_odometry_noise": "UNVERIFIED", "rf2o_live_input": "UNVERIFIED",
                 "command_derived_odom_raw_accepted": False},
        "stress_limits": {"directional_light_multiplier": .85, "sim_wheel_traction_multiplier": .85,
                          "source_of_dynamics_multiplier": "bounded simulator sensitivity study, physical calibration unverified"},
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
