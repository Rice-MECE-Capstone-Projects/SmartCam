from types import SimpleNamespace as Fields
import unittest

from physical_diagnostics import pid_preview, planar_odometry


class PhysicalDiagnosticsTest(unittest.TestCase):
    def test_position_and_lateral_feedback_keep_two_dimensional_vla_reference(self):
        odom = Fields(header=Fields(frame_id="odom"), child_frame_id="base_footprint",
                      pose=Fields(pose=Fields(position=Fields(x=1., y=2.),
                                             orientation=Fields(x=0., y=0., z=0., w=1.))),
                      twist=Fields(twist=Fields(linear=Fields(x=.001, y=.002), angular=Fields(z=0.))))
        measured = planar_odometry(odom)
        now = 1_000_000_000
        capture = now - 100_000_000
        candidate = dict(action=[.05, .1], seq=1, capture_ns=capture, expires_ns=capture + 500_000_000)
        result = pid_preview(candidate, measured, capture, now)
        self.assertGreater(result["reference_pose_m_rad"][0], 1.)
        self.assertGreater(result["reference_pose_m_rad"][2], 0.)
        self.assertEqual(result["model_reference_vy_m_s"], 0.)
        self.assertEqual(len(result["expected_port_rps"]), 4)
        self.assertEqual(result["applied_velocity_si"], (0., 0., 0.))
        self.assertLessEqual(result["expires_ns"], candidate["expires_ns"])

        zero = pid_preview(dict(candidate, action=[0., 0.]), measured, capture, now)
        self.assertEqual(zero["pid_body_velocity_si"], (0., 0., 0.))
        with self.assertRaisesRegex(ValueError, "expired_model_candidate"):
            pid_preview(candidate, measured, capture, candidate["expires_ns"])
        with self.assertRaisesRegex(ValueError, "missing_qualified_rf2o_pose"):
            pid_preview(candidate, None, capture, now)
        odom.child_frame_id = "unverified"
        with self.assertRaisesRegex(ValueError, "unverified_rf2o_pose_frame"):
            planar_odometry(odom)
