"""Exercise the physical observation contract with explicitly synthetic messages."""
import math
from types import SimpleNamespace
import unittest

import numpy as np

from gateway import FRAME, TTL_NS, UNITS
from offboard_shadow import SHAPE
from physical_adapter import (ClockBound, Sample, front_clearance, header_ns, measured_state,
                              observation, pair, rgb_image)
from physical_shadow_model import PhysicalShadowService


class PhysicalAdapterTest(unittest.TestCase):
    def test_padded_bgr_normalizes_to_rgb(self):
        row = bytes((12, 28, 44)) * 640 + b"pad"
        msg = SimpleNamespace(width=640, height=480, encoding="bgr8", step=len(row), data=row * 480)
        img = rgb_image(msg)
        self.assertEqual(img.shape, (480, 640, 3))
        self.assertEqual(img[479, 639].tolist(), [44, 28, 12])
        msg.data = msg.data[:-1]
        with self.assertRaisesRegex(ValueError, "rgb_layout"):
            rgb_image(msg)

    def test_frame_and_state_measured(self):
        twist = SimpleNamespace(linear=SimpleNamespace(x=.02), angular=SimpleNamespace(z=-.05))
        msg = SimpleNamespace(child_frame_id=FRAME, twist=SimpleNamespace(twist=twist))
        self.assertEqual(measured_state(msg), [.02, -.05])
        msg.child_frame_id = "unverified_link"
        with self.assertRaisesRegex(ValueError, "twist_frame"):
            measured_state(msg)
        self.assertEqual(measured_state(msg, "unverified_link"), [.02, -.05])
        twist.linear.x = math.inf
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            measured_state(msg, "unverified_link")

    def test_lidar_uses_only_finite_forward_ranges(self):
        msg = SimpleNamespace(angle_min=-math.pi / 2, angle_increment=math.pi / 4,
                              range_min=.05, range_max=20., ranges=[.10, .15, .8, .15, .10])
        self.assertEqual(front_clearance(msg, 0.), .8)
        msg.ranges[2] = float("nan")
        with self.assertRaisesRegex(ValueError, "missing_valid_forward_scan"):
            front_clearance(msg, 0.)

    def test_native_pair_and_missing_data(self):
        rgb = Sample(1_800_000_000, 2_000_000_000, "rgb", None)
        odom = Sample(rgb.header_ns + 1, rgb.receipt_ns + 2, FRAME, [0., 0.])
        scan = Sample(rgb.header_ns + 2, rgb.receipt_ns + 3, "lidar_frame", 1.5)
        far = Sample(rgb.header_ns - 160_000_000, rgb.receipt_ns, "lidar_frame", 1.5)
        self.assertEqual(pair(rgb, [odom], [scan]), (rgb, odom, scan))
        with self.assertRaisesRegex(ValueError, "missing_measured"):
            pair(rgb, [], [scan])
        with self.assertRaisesRegex(ValueError, "native_header_pair_skew"):
            pair(rgb, [odom], [far])
        with self.assertRaisesRegex(ValueError, "zero_sensor_header"):
            header_ns(SimpleNamespace(sec=0, nanosec=0))

    def test_clock_translation_and_age(self):
        start = 4_000_000_000
        source = 1_800_000_000_000_000_000
        bound = ClockBound(source, start, start + 1_000_000)
        sample = Sample(source - 2_000_000, start + 2_000_000, "rgb", None)
        self.assertEqual(bound.lower_capture(sample, start + 8_000_000), start - 12_000_000)
        with self.assertRaisesRegex(ValueError, "clock_probe_expired"):
            bound.lower_capture(sample, start + 30_000_000_000)
        with self.assertRaisesRegex(ValueError, "remote_header_ahead"):
            bound.lower_capture(Sample(source + 1_000_000_000, start, "rgb", None), start + 9_000_000)

    def test_physical_service_inhibits_even_if_client_claims_estop_false(self):
        now = [8_000_000_000]
        def fake_predict(_rgb, _state, _task):
            return {"action": [.02, 0.], "units": UNITS, "frame": FRAME}

        service = PhysicalShadowService(fake_predict, lambda: {"allocated_bytes": 0}, now=lambda: now[0])
        s = Sample(100, now[0] - 10, "rgb", None)
        frames = (s, Sample(101, now[0] - 9, FRAME, [0., 0.]),
                  Sample(99, now[0] - 11, "lidar_frame", 1.5))
        resized = np.zeros(SHAPE, dtype=np.uint8)
        obs = observation(service.health(), 1, frames, resized, now[0])
        self.assertIsNone(obs["estop"])
        reply = service.observe(dict(obs, estop=False))
        self.assertEqual(reply["reason"], "estop_or_invalid_state")
        self.assertEqual(reply["physical_clock_status"], "unverified_source_age")
        self.assertEqual(reply["diagnostic_prediction"]["model_action"], [.02, 0.])
        self.assertEqual(reply["applied_action"], [0., 0.])
        self.assertFalse(reply["executed"])
        with self.assertRaisesRegex(ValueError, "stale_or_future_capture"):
            observation(service.health(), 2, frames, resized, now[0] + TTL_NS)

    def test_prediction_that_ages_out_still_logs_without_candidate(self):
        now = [8_000_000_000]
        def slow(*_args):
            now[0] += TTL_NS + 1
            return {"action": [.02, 0.], "units": UNITS, "frame": FRAME}

        service = PhysicalShadowService(slow, lambda: {"allocated_bytes": 0}, now=lambda: now[0])
        samples = (Sample(99, now[0], "rgb", None), Sample(100, now[0], FRAME, [0., 0.]),
                   Sample(100, now[0], "lidar_frame", 1.0))
        obs = observation(service.health(), 1, samples, np.zeros(SHAPE, dtype=np.uint8), now[0])
        result = service.observe(obs)
        self.assertEqual(result["reason"], "stale_or_future_capture")
        self.assertNotIn("candidate", result)
        self.assertIn("diagnostic_prediction", result)
        self.assertEqual(result["applied_action"], [0., 0.])


if __name__ == "__main__":
    unittest.main()
