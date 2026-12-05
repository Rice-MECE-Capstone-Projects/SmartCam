import subprocess
import sys
import unittest
from unittest.mock import patch
import numpy as np

from gateway import FRAME, TTL_NS, UNITS
from mock_control import MockController, MockSupervisor, Mode
from offboard_shadow import ShadowService
from physical_adapter import Sample, observation


class OfflineFixtures(unittest.TestCase):
    def setUp(self):
        self.stamp = 1_000_000_000
        self.now = lambda: self.stamp
        self.action = [.07, .20]
        self.ctl = MockController(self.now)
        self.supervisor = MockSupervisor(self.ctl, self.now)
        self.service = ShadowService(lambda *_: dict(action=self.action, frame=FRAME, units=UNITS), now=self.now)
        self.pixels = np.zeros((240, 320, 3), dtype=np.uint8)
        self.seq = 0

    def obs(self):
        self.seq += 1
        stamp = self.stamp
        inputs = tuple(Sample(stamp, stamp, FRAME, value) for value in (None, [0., 0.], 1.))
        return dict(observation(self.service.health(), self.seq, inputs, self.pixels, self.stamp), estop=False)

    def arm(self):
        self.supervisor.begin()
        self.supervisor.qualify(self.service.observe(self.obs()), self.service.session, self.service.clock_domain, 1.)
        token = self.supervisor.grant("test operator")
        self.stamp += 100_000_000
        return token

    def active(self):
        token = self.arm()
        self.assertTrue(self.supervisor.consume(self.service.observe(self.obs()), 1., token))
        speed = self.supervisor.tick().applied
        self.assertAlmostEqual(speed[0], .04)
        self.assertAlmostEqual(speed[1], .10)
        return token

    def latched(self):
        self.assertEqual(self.supervisor.tick().applied, (0., 0.))
        self.assertEqual(self.supervisor.mode, Mode.FAULT_LATCHED)
        with self.assertRaises(ValueError):
            self.supervisor.grant("automatic restart forbidden")

    def test_mock_state_feedback_and_shutdown(self):
        self.active()
        self.stamp += 50_000_000
        pose = self.supervisor.tick().pose
        self.assertGreater(pose[0], 0)
        self.assertGreater(pose[2], 0)
        self.supervisor.shutdown()
        self.assertEqual(self.supervisor.tick().applied, (0., 0.))

    def test_sensor_and_model_faults(self):
        for fault in ("stale_rgb", "missing_rf2o", "invalid_scan", "future_stamp",
                      "out_of_order", "nan", "inf", "prediction_crash", "speed_limit", "bad_frame"):
            with self.subTest(fault=fault):
                self.setUp()
                token = self.active()
                msg = self.obs()
                if fault == "stale_rgb":
                    msg["rgb"]["capture_ns"] -= TTL_NS + 1
                elif fault == "missing_rf2o":
                    del msg["odom"]
                elif fault == "invalid_scan":
                    msg["scan"]["front_obstacle_m"] = None
                elif fault == "future_stamp":
                    msg["scan"]["capture_ns"] += 1
                elif fault == "out_of_order":
                    msg["seq"] -= 2
                elif fault in ("nan", "inf", "speed_limit"):
                    self.action[0] = {"nan": float("nan"), "inf": float("inf"), "speed_limit": .12}[fault]
                elif fault == "prediction_crash":
                    def crashed(*_):
                        raise BrokenPipeError("injected")
                    self.service.predict = crashed
                elif fault == "bad_frame":
                    msg["odom"]["frame"] = "unknown_mount"
                self.assertFalse(self.supervisor.consume(self.service.observe(msg), 1., token))
                self.latched()

    def test_communication_timeout_requires_full_reauthorization(self):
        old = self.active()
        self.stamp += TTL_NS
        self.latched()
        with self.assertRaises(ValueError):
            self.supervisor.reset_fault(False)
        self.supervisor.reset_fault(True)
        new = self.arm()
        self.assertNotEqual(old, new)
        self.assertFalse(self.supervisor.consume(self.service.observe(self.obs()), 1., old))
        self.latched()

    def test_killed_predictor_process_is_fail_closed(self):
        token = self.active()
        with subprocess.Popen([sys.executable, "-c",
                               "import time; print('ready', flush=True); time.sleep(20)"],
                              stdout=subprocess.PIPE, text=True) as child:
            self.assertEqual(child.stdout.readline().strip(), "ready")
            child.kill()
            child.wait(timeout=3)
            def dead_predictor(*_):
                if not child.stdout.readline():
                    raise BrokenPipeError("predictor process exited")
            self.service.predict = dead_predictor
            self.assertFalse(self.supervisor.consume(self.service.observe(self.obs()), 1., token))
        self.latched()

    def test_duplicate_and_expired_candidate(self):
        for duplicate in (False, True):
            with self.subTest(duplicate=duplicate):
                self.setUp()
                token = self.arm()
                reply = self.service.observe(self.obs())
                if duplicate:
                    self.assertTrue(self.supervisor.consume(reply, 1., token))
                else:
                    reply["candidate"]["expires_ns"] = self.stamp - 1
                self.assertFalse(self.supervisor.consume(reply, 1., token))
                self.latched()

    def test_manual_safety_events(self):
        for callback in ("takeover", "estop"):
            with self.subTest(callback=callback):
                self.setUp()
                self.active()
                getattr(self.supervisor, callback)()
                self.latched()

    def test_new_sequence_cannot_reuse_older_capture_clock(self):
        token = self.arm()
        first = self.obs()
        self.assertTrue(self.supervisor.consume(self.service.observe(first), 1., token))
        replayed = self.obs()
        for name in ("rgb", "odom", "scan"):
            replayed[name]["capture_ns"] -= 1
        self.assertFalse(self.supervisor.consume(self.service.observe(replayed), 1., token))
        self.assertEqual(self.supervisor.reason, "out_of_order_capture")
        self.latched()

    def test_controller_fault_and_concurrent_grant(self):
        token = self.active()
        with patch.object(MockController, "command", side_effect=RuntimeError("injected")):
            self.assertFalse(self.supervisor.consume(self.service.observe(self.obs()), 1., token))
        self.latched()
        self.setUp()
        self.active()
        self.assertIsNone(self.supervisor.grant("competing owner"))
        self.latched()


if __name__ == "__main__":
    unittest.main()
