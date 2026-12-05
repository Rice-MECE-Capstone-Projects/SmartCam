import math
from types import SimpleNamespace
import unittest

from swept_guard import swept_reason


def scan(*returns):
    delta = 2 * math.pi / 359
    rays = [3.] * 360
    for angle, distance in returns:
        rays[round((angle + math.pi) / delta)] = distance
    return SimpleNamespace(header=SimpleNamespace(frame_id="lidar_frame"), ranges=rays,
                           angle_min=-math.pi, angle_increment=delta, range_min=.05, range_max=12.)


class SweptGuardTests(unittest.TestCase):
    def check(self, scan, action, measured=(0., 0.), held=(0., 0.), age=.1):
        return swept_reason(scan, age, action, measured, held)

    def test_clear_space(self):
        self.assertIsNone(self.check(scan(), (.15, .6)))

    def test_front_right_wheel_outside_old_cone(self):
        self.assertEqual(self.check(scan((-.742, .139)), (.10, .18)), "lidar_swept_stop")

    def test_rotation_sweeps_corner(self):
        scene = scan((1.18, .147))
        self.assertIsNone(self.check(scene, (0., 0.)))
        self.assertEqual(self.check(scene, (0., .6)), "lidar_swept_stop")

    def test_previous_command_can_still_be_braking(self):
        self.assertEqual(self.check(scan((0., .22)), (0., 0.), held=(.15, 0.)), "lidar_swept_stop")

    def test_bad_or_missing_scan_fails_closed(self):
        for sample in (float("nan"), -math.inf, .001, 20.):
            self.assertEqual(self.check(scan((0., sample)), (0., 0.)), "scan_invalid")
        invalid = scan()
        invalid.ranges = [math.inf] * 360
        self.assertEqual(self.check(invalid, (.1, 0.)), "scan_invalid")
        invalid.header.frame_id = "other"
        self.assertEqual(self.check(invalid, (.1, 0.)), "scan_invalid")

    def test_scan_freshness(self):
        self.assertEqual(self.check(scan(), (.1, 0.), age=.501), "scan_stale")


if __name__ == "__main__":
    unittest.main()
