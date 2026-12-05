import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import xml.etree.ElementTree as ET

import numpy as np

from common import CFG, DRIVE, ROOT, digest
from episode import TTL, candidate, teacher_control
from isolation import ports
from recording import FrameWriter
from world import Grid, distance_to_piece, make_scene, robot_xml, world_xml


class GeometryTests(unittest.TestCase):
    def test_aperture_and_collision(self):
        for wall in ("east", "west", "north", "south"):
            scene = make_scene(0, "easy", wall=wall, offset=0.2)
            portal = scene["door"]["center"]
            normal = scene["door"]["normal"]
            tangent = [-normal[1], normal[0]]
            wall_parts = [p for p in scene["pieces"] if p["name"].startswith(("front_wall_", "jamb_"))]
            for direction in (-1, 1):
                edge = [p + direction * .59 * t for p, t in zip(portal, tangent)]
                outside = [p + direction * .65 * t for p, t in zip(portal, tangent)]
                self.assertGreater(min(distance_to_piece(edge, p) for p in wall_parts), 0)
                self.assertEqual(min(distance_to_piece(outside, p) for p in wall_parts), 0)
            self.assertAlmostEqual(math.dist(scene["stop"], portal), .6)
            grid = Grid(scene["pieces"])
            self.assertTrue(all(grid.segment(a, b) for a, b in
                                zip(scene["planner_waypoints"], scene["planner_waypoints"][1:])))
            self.assertTrue(grid.clear(scene["stop"]))

    def test_frozen_layout_disjoint_and_world_hash(self):
        course = ROOT / "worlds/course_v2"
        rows = json.loads((course / "manifest.json").read_text())
        self.assertEqual(len(rows), 284)
        for key in ("seed", "layout_family", "geometry_sha256"):
            self.assertEqual(len({row[key] for row in rows}), len(rows))
        for row in rows:
            p = course / row["scene"]
            scene = json.loads((p / "scene.json").read_text())
            self.assertEqual(digest(p / "room.world"), scene["source_sha256"]["world"])
            self.assertEqual((p / "room.world").read_text(), world_xml(scene))
            self.assertEqual(scene["geometry_sha256"], row["geometry_sha256"])
        self.assertEqual(sum(row["split"] == "test" for row in rows), 60)

    def test_motion_topic_only(self):
        model = ET.fromstring(robot_xml())
        self.assertEqual(sum(p.get("filename") == "libgazebo_ros_diff_drive.so" for p in model.findall(".//plugin")), 1)
        self.assertEqual(model.find(".//plugin[@name='door_nav_drive']/ros/remapping").text, f"cmd_vel:={DRIVE}")
        self.assertEqual(model.find(".//plugin[@name='door_nav_drive']/odometry_source").text, "1")
        meshes = model.findall(".//mesh")
        self.assertEqual(len(meshes), 7)
        for mesh in meshes:
            uri = mesh.get("filename")
            if os.environ.get("SMARTCAM_M1_MESH_DIR"):
                from urllib.parse import unquote, urlparse
                self.assertTrue(Path(unquote(urlparse(uri).path)).is_file(), uri)
            else:
                self.assertTrue(uri.startswith("package://mentorpi_description/meshes/mecanum/"), uri)

    def test_camera_optical_metadata_preserves_rendering_mount(self):
        model = ET.fromstring(robot_xml())
        mount = model.find("joint[@name='camera_optical_frame']")
        self.assertEqual(mount.find("parent").get("link"), "depth_cam")
        self.assertEqual(mount.find("child").get("link"), "depth_cam_optical")
        sensor = model.find(".//sensor[@name='smartcam_m1_rgb']")
        self.assertEqual(sensor.findtext("plugin/frame_name"), "depth_cam_optical")
        self.assertEqual(sensor.findtext("pose"), "0 0 0 0 0 0")

    def test_inaccessible_goal_is_excluded(self):
        scene = make_scene(0, "easy", blocked=True)
        self.assertFalse(Grid(scene["pieces"]).clear(scene["stop"]))
        self.assertFalse(scene["reachable"])
        self.assertFalse(scene["planner_waypoints"])

    def test_teacher_sign_and_alignment(self):
        scene = make_scene(0, "easy", wall="east", offset=0.)
        rgb = np.zeros((240, 320, 3), np.uint8)
        progress = dict(seen=False, waypoint=1)
        x, y, _ = scene["spawn"]
        px, py = scene["planner_waypoints"][1]
        a = math.atan2(py - y, px - x)
        self.assertGreater(teacher_control(scene, dict(x=x, y=y, yaw=a), rgb, progress)[0], 0.)
        self.assertGreater(teacher_control(scene, dict(x=x, y=y, yaw=a - .5), rgb, progress)[1], 0.)
        self.assertLess(teacher_control(scene, dict(x=x, y=y, yaw=a + .5), rgb, progress)[1], 0.)
        progress["waypoint"] = len(scene["planner_waypoints"]) - 1
        self.assertEqual(teacher_control(scene, dict(x=scene["stop"][0], y=scene["stop"][1], yaw=0.),
                                         rgb, progress), [0., 0.])


class CandidateTests(unittest.TestCase):
    def setUp(self):
        self.obs = {"receive_ns": 100, "stamp_ns": 1000}
        self.reply = dict(session="session", seq=1, started_ns=120, completed_ns=150,
                          frame="base_footprint", units=["m/s", "rad/s"], action=[.3, -.9])

    def inspect(self, reply=None, wall=175, sim=1100):
        return candidate(self.reply if reply is None else reply, "session", 1, self.obs, wall, sim)

    def test_limited(self):
        self.assertEqual(self.inspect(), [CFG["forward_limit_m_s"], -CFG["turn_limit_rad_s"]])

    def test_clock_domains_and_expiry(self):
        for args in ({"wall": 100 + TTL + 1}, {"sim": 1000 + TTL + 1}, {"sim": 999}):
            with self.assertRaisesRegex(ValueError, "stale_candidate"):
                self.inspect(**args)

    def test_metadata_and_nonfinite_rejection(self):
        for changes in ({"session": "old"}, {"seq": 0}, {"action": [0., math.nan]},
                        {"action": [0.]}, {"action": [True, 0.]},
                        {"completed_ns": 181}, {"units": ["cm/s", "rad/s"]}):
            with self.assertRaises(ValueError):
                self.inspect(self.reply | changes)

    def test_isolation_port_range(self):
        result = ports(97, 11397)
        self.assertEqual(result[0][1], 11397)
        self.assertEqual(result[1][1], 31650)
        with self.assertRaises(ValueError):
            ports(102, 11397)


class RecordingTests(unittest.TestCase):
    def test_flush_preserves_frame_order_and_sensor_alignment(self):
        with TemporaryDirectory() as directory:
            path = Path(directory)
            record = FrameWriter(path)
            for index in range(3):
                record.submit(np.full((8, 8, 3), index, dtype=np.uint8),
                              {"frame_id": index, "image": f"rgb/{index}.png"}, {"frame_id": index})
            record.close()
            for name in ("decisions.jsonl", "sensor_samples.jsonl"):
                self.assertEqual([json.loads(line)["frame_id"] for line in (path / name).read_text().splitlines()], [0, 1, 2])
            self.assertTrue(all((path / f"rgb/{i}.png").is_file() for i in range(3)))


if __name__ == "__main__":
    unittest.main()
