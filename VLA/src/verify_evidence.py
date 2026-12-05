"""Calculate verification metrics from frozen assets and completed host episodes."""
import argparse
from collections import Counter
import itertools
import json
import math
from pathlib import Path
import re
import struct
import xml.etree.ElementTree as ET

import numpy as np

from common import BASELINE, CFG, ROOT, atomic_json, digest, wrap
from world import distance_to_piece


def read(path):
    return json.loads(path.read_text())


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def box_limits(piece):
    center, size = map(np.asarray, (piece["xyz"], piece["size"]))
    return center - size / 2, center + size / 2


def cross_object_overlap(a, b):
    lo_a, hi_a = box_limits(a)
    lo_b, hi_b = box_limits(b)
    if np.any(np.minimum(hi_a, hi_b) - np.maximum(lo_a, lo_b) <= 1e-5):
        return False
    if a["shape"] == b["shape"] == "cylinder":
        return math.dist(a["xyz"][:2], b["xyz"][:2]) < (a["size"][0] + b["size"][0]) / 2 - 1e-5
    if a["shape"] == "cylinder":
        a, b = b, a
    return b["shape"] == "box" or distance_to_piece(b["xyz"][:2], a) < b["size"][0] / 2 - 1e-5


def course_audit():
    course = ROOT / "worlds/course_v2"
    manifest = read(course / "manifest.json")
    split_counts = Counter(entry["split"] for entry in manifest)
    overlaps, blocked, paths, invalid = [], [], [], []
    for entry in manifest:
        scene = read(course / entry["scene"] / "scene.json")
        pieces = scene["pieces"]
        groups = [(re.match(r"(?:clutter|course)_\d+", p["name"]), p) for p in pieces]
        furniture = [(m[0], p) for m, p in groups if m]
        for (name_a, part_a), (name_b, part_b) in itertools.combinations(furniture, 2):
            if name_a != name_b and cross_object_overlap(part_a, part_b):
                overlaps.append([entry["scene"], part_a["name"], part_b["name"]])
        if not scene["reachable"]:
            blocked.append(entry["scene"])
            continue
        waypoints = scene["planner_waypoints"]
        minimum = math.inf
        for a, b in zip(waypoints, waypoints[1:]):
            samples = np.linspace(a, b, max(2, math.ceil(math.dist(a, b) / .02) + 1))
            for position in samples:
                distance = surface_clearance(scene, position)
                minimum = min(minimum, distance)
        upper = CFG["planning_margin_m"]
        # At 2 cm spacing, note any sampled margin shortfall rather than assume analytic continuous clearance.
        if minimum + 1e-6 < upper:
            invalid.append([entry["scene"], minimum])
        paths.append(minimum)
    return dict(splits=split_counts, layout_count=len(manifest), geometry_hashes_unique=len({x["geometry_sha256"] for x in manifest}),
                furniture_overlaps=overlaps, intentionally_blocked=blocked, path_sampling_spacing_m=.02,
                min_sampled_planned_clearance_m=min(paths), paths_below_nominal_margin=invalid)


def surface_clearance(scene, position):
    return min(distance_to_piece(position, part) for part in scene["pieces"]
               if part["xyz"][2] - part["size"][2] / 2 < .17
               and part["xyz"][2] + part["size"][2] / 2 > .002) - CFG["footprint_radius_m"]


def xyz(node, attribute):
    return np.asarray([float(v) for v in node.get(attribute, "0 0 0").split()])


def model_audit():
    root = ET.parse(ROOT / "models/door_nav_m1.urdf").getroot()
    links = root.findall("link")
    origin_by_child = {j.find("child").get("link"): j.find("origin") for j in root.findall("joint")}
    triangles = np.dtype([("values", "<f4", 12), ("attr", "<u2")])
    mass, meshes, tensors, bounds, wheels = 0., [], {}, [], []
    for link in links:
        name = link.get("name")
        inertia = link.find("inertial/inertia")
        if inertia is not None:
            vals = {key: float(val) for key, val in inertia.attrib.items()}
            mat = [[vals["ixx"], vals["ixy"], vals["ixz"]], [vals["ixy"], vals["iyy"], vals["iyz"]],
                   [vals["ixz"], vals["iyz"], vals["izz"]]]
            tensors[name] = np.linalg.eigvalsh(mat).tolist()
            mass += float(link.find("inertial/mass").get("value"))
        mesh = link.find(".//mesh")
        if mesh is None:
            continue
        path = Path(mesh.get("filename").removeprefix("file://"))
        data = path.read_bytes()
        n = struct.unpack_from("<I", data, 80)[0]
        vertices = np.frombuffer(data, triangles, offset=84, count=n)["values"][:, 3:].reshape(-1, 3)
        scale = xyz(mesh, "scale") if "scale" in mesh.attrib else np.ones(3)
        local = xyz(origin_by_child[name], "xyz")
        if name != "base_link":
            local += xyz(origin_by_child["base_link"], "xyz")
        vertices = vertices * scale + local
        lower, upper = vertices.min(axis=0), vertices.max(axis=0)
        bounds.append((lower, upper))
        meshes.append(dict(link=name, triangles=n, scale=scale.tolist(), size_m=(upper-lower).tolist(), sha256=digest(path)))
        if name.startswith("wheel_"):
            radius = float(link.find(".//collision/geometry/cylinder").get("radius"))
            wheels.append(dict(link=name, nominal_bottom_m=local[2] - radius, radius_m=radius))
    return dict(robot=root.get("name"), visual_envelope_m=(np.max([b for _, b in bounds], axis=0)
                - np.min([a for a, _ in bounds], axis=0)).tolist(), mass_kg=mass, meshes=meshes,
                inertia_eigenvalues=tensors, wheel_collisions=wheels,
                cam_mount_xyz_m=xyz(origin_by_child["depth_cam"], "xyz").tolist(),
                lidar_mount_xyz_m=xyz(origin_by_child["lidar_frame"], "xyz").tolist())


def ray_distance(origin, height, direction, parts):
    distances = []
    for piece in parts:
        lo, hi = box_limits(piece)
        if not lo[2] <= height <= hi[2]:
            continue
        if piece["shape"] == "cylinder":
            offset = origin - piece["xyz"][:2]
            projection = float(offset @ direction)
            delta = projection**2 - float(offset @ offset) + (piece["size"][0] / 2)**2
            if delta >= 0:
                distances.extend(t for t in (-projection - math.sqrt(delta), -projection + math.sqrt(delta)) if t >= 0)
        else:
            near, far = -math.inf, math.inf
            for axis in range(2):
                if abs(direction[axis]) < 1e-12:
                    if not lo[axis] <= origin[axis] <= hi[axis]:
                        far = -math.inf
                    continue
                hits = sorted([(lo[axis] - origin[axis]) / direction[axis], (hi[axis] - origin[axis]) / direction[axis]])
                near, far = max(near, hits[0]), min(far, hits[1])
            if far >= max(0., near):
                distances.append(near if near >= 0 else far)
    return min(distances, default=None)


def episode_audit(run):
    scene = read(ROOT / "worlds/course_v2/demo_easy_0/scene.json")
    root = ROOT / "results" / run
    probe = root / "demo_probe/demo_easy_0"
    teacher = root / "demo_teacher/demo_easy_0"
    stat = read(probe / "scene_validation.json")
    pose = stat["end"]
    yaw = pose["yaw"]
    lidar_origin = np.array([pose["x"], pose["y"]]) + np.array([
        [math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]]) @ [-.012242, -.00008533]
    scan = stat["lidar"]
    differences = []
    for i, real in enumerate(scan["ranges"]):
        if real is None:
            continue
        theta = yaw + scan["angle_min"] + scan["angle_increment"] * i
        predicted = ray_distance(lidar_origin, pose["z"] + .162501, np.array([math.cos(theta), math.sin(theta)]), scene["pieces"])
        if predicted is not None:
            differences.append(abs(predicted - real))
    ep = dict(model=read(probe / "instance.json"), probe=read(probe / "episode.json"),
              stationary_sim_s=(stat["end"]["sim_ns"]-stat["stationary"]["sim_ns"])/1e9,
              stationary_counts=stat["sensor_counts"], clock_count=stat["clock_count"],
              stationary_drift_m=stat["drift_m"], stationary_drift_rad=stat["yaw_drift_rad"],
              stationary_z=pose["z"], physics=stat["physics"], lidar_comparison=dict(
                  finite_matches=len(differences), median_abs_error_m=float(np.median(differences)),
                  p95_abs_error_m=float(np.percentile(differences, 95)),
                  max_abs_error_m=max(differences)), faults={})
    for name in ("heartbeat_missing", "heartbeat_invalid", "heartbeat_expired"):
        folder = root / name / "demo_easy_0"
        events = {event["state"]: event for event in rows(folder / "supervisor_events.jsonl")}
        watch = events["fault_pause_detected"]["watchdog"]
        ep["faults"][name] = dict(reason=watch["reason"], detection_s=(watch["monotonic_ns"] -
            events["fault_injected"]["wall_ns"]) / 1e9, clock_frozen=events["pause_ack"]["frozen_clock"],
            motion_released=read(folder / "episode.json")["motion_released"],
            stop_status=read(folder / "episode.json")["stop_status"])
    result = read(teacher / "episode.json")
    decisions, trajectory, actions = [rows(teacher / f"{name}.jsonl") for name in ("decisions", "trajectory", "actions")]
    stops = [a for a in actions if a["source"] == "expired_command_stop"]
    expiries = []
    for stop in stops:
        last = next(x for x in reversed(decisions) if x["action_submit_mono_ns"] < stop["monotonic_ns"])
        next_frame = next(x for x in decisions if x["action_submit_mono_ns"] > stop["monotonic_ns"])
        expiries.append(dict(old_frame=last["frame_id"], next_frame=next_frame["frame_id"],
            stop_sim_s=stop["sim_ns"] / 1e9, receipt_age_wall_s=(stop["monotonic_ns"]-last["receive_ns"])/1e9,
            rgb_age_sim_s=(stop["sim_ns"]-last["stamp_ns"])/1e9,
            next_rgb_received_after_stop_wall_s=(next_frame["rgb_receive_ns"]-stop["monotonic_ns"])/1e9))
    end = result["final_truth"]
    horizon = []
    for sample in reversed(trajectory):
        if (math.hypot(sample["x"]-scene["stop"][0], sample["y"]-scene["stop"][1]) > CFG["position_tolerance_m"]
                or abs(wrap(sample["yaw"]-scene["door"]["yaw"])) > math.radians(CFG["yaw_tolerance_deg"])
                or abs(sample["v"]) >= CFG["stop_v_m_s"] or abs(sample["w"]) >= CFG["stop_w_rad_s"]):
            break
        horizon.append(sample["sim_ns"])
    intervals = np.diff([row["action_submit_sim_ns"] for row in decisions]) / 1e9
    ep["teacher"] = dict(summary=result, expiring_commands=expiries, intervals_s=[float(min(intervals)),float(max(intervals))],
        max_obs_age_wall_s=max((r["action_submit_mono_ns"]-r["receive_ns"])/1e9 for r in decisions),
        max_obs_age_sim_s=max((r["action_submit_sim_ns"]-r["stamp_ns"])/1e9 for r in decisions),
        observed_stop_dwell_s=(max(horizon)-min(horizon))/1e9 if horizon else 0,
        min_estimated_footprint_clearance_m=min(surface_clearance(scene,(row["x"],row["y"])) for row in trajectory),
        goal_distance_m=math.hypot(end["x"]-scene["stop"][0], end["y"]-scene["stop"][1]),
        start_pose=scene["spawn"], door_pose=[*scene["door"]["center"],scene["door"]["yaw"]],
        stop_target=scene["stop"], planned_path=scene["planner_waypoints"],
        final_yaw_error_deg=math.degrees(abs(wrap(end["yaw"]-scene["door"]["yaw"]))))
    if (probe / "sensor_timing.json").exists():
        timing = read(probe / "sensor_timing.json")
        ep["per_topic_timing"] = {}
        for key, times in timing.items():
            deltas = np.diff(np.asarray(times), axis=0) / 1e9
            ep["per_topic_timing"][key] = dict(n=len(times), timestamp_reversals=int(np.sum(deltas[:,0] < 0)),
                timestamp_duplicates=int(np.sum(deltas[:,0] == 0)),
                max_receive_gap_s=float(max(deltas[:,1])) if len(deltas) else None)
    return ep


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = dict(course=course_audit(), robot=model_audit(), runtime=episode_audit(args.run))
    atomic_json(args.output, report)
