import base64
import json
from pathlib import Path
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
import unittest

from gateway import FRAME, TTL_NS, UNITS, ShadowGateway
from offboard_shadow import RGB_BYTES, SHAPE, TASK, ShadowService, mock_policy
from release import install, select_release, sha256, verify


def observation(health, now, seq=0):
    return dict(protocol="doornav_observation.v1", clock_domain=health["clock_domain"],
                session=health["session"], seq=seq, task=TASK, allow_closed_loop=False, estop=False,
                rgb=dict(encoding="rgb8", shape=list(SHAPE), capture_ns=now,
                         raw_base64=base64.b64encode(bytes(RGB_BYTES)).decode()),
                odom=dict(measured_state=[0.0, 0.0], frame=FRAME, units=UNITS, capture_ns=now),
                scan=dict(front_obstacle_m=2.0, capture_ns=now))


class ShadowTests(unittest.TestCase):
    def setUp(self):
        self.now = 100 * TTL_NS
        self.inference = ShadowService(mock_policy, now=lambda: self.now)
        self.health = self.inference.health()

    def test_valid_shadow_and_replay_always_apply_zero(self):
        obs = observation(self.health, self.now)
        result = self.inference.observe(obs)
        self.assertEqual(result["status"], "VALID_BUT_INHIBITED")
        self.assertEqual(result["applied_action"], [0.0, 0.0])
        self.assertIs(result["executed"], False)
        self.assertEqual(result["candidate"]["action"], [.02, 0])
        self.assertEqual(self.inference.observe(obs)["reason"], "observation_replay")

    def test_clock_capture_and_skew_fail_closed(self):
        obs = observation(self.health, self.now - TTL_NS - 1)
        self.assertEqual(self.inference.observe(obs)["reason"], "stale_or_future_capture")
        obs = observation(self.health, self.now + 1)
        self.assertEqual(self.inference.observe(obs)["reason"], "stale_or_future_capture")
        obs = observation(self.health, self.now)
        obs["odom"]["capture_ns"] -= 150_000_001
        self.assertEqual(self.inference.observe(obs)["reason"], "sensor_pair_skew")
        obs["clock_domain"] = "remote_monotonic"
        self.assertEqual(self.inference.observe(obs)["reason"], "observation_session_or_clock")

    def test_ttl_expiry_during_inference(self):
        def slow(*args):
            self.now += 1
            return mock_policy(*args)
        self.inference.predict = slow
        obs = observation(self.health, self.now - TTL_NS)
        result = self.inference.observe(obs)
        self.assertEqual(result["reason"], "stale_or_future_capture")
        self.assertNotIn("candidate", result)

    def test_independent_safety_gateway(self):
        obs = observation(self.health, self.now)
        candidate = self.inference.observe(obs)["candidate"]
        gate = ShadowGateway(self.health["session"], self.health["clock_domain"])
        self.assertEqual(gate.inspect(candidate, .59, False, self.now)["reason"], "obstacle_or_invalid_scan")
        self.assertEqual(gate.inspect(candidate, 2.0, False, self.now)["reason"], "candidate_replay")
        self.assertEqual(gate.inspect(dict(candidate, seq=1), 2.0, True, self.now)["reason"], "estop_or_invalid_state")
        self.assertEqual(gate.inspect(dict(candidate, seq=2, action=[.15, 0.0]), 2., False, self.now)["reason"],
                         "candidate_limit")
        self.assertEqual(gate.inspect(dict(candidate, seq=3, frame="base_link"), 2., False, self.now)["reason"],
                         "candidate_units_or_frame")
        self.assertEqual(gate.inspect(dict(candidate, seq=4, action=[float("nan"), 0.0]), 2., False, self.now)["reason"],
                         "candidate_action")

    def test_unix_socket_mock_round_trip(self):
        script = Path(__file__).with_name("offboard_shadow.py")
        with TemporaryDirectory() as directory:
            path = Path(directory) / "shadow.sock"
            process = subprocess.Popen([sys.executable, "-B", str(script), "--socket", str(path), "--mock"])
            try:
                deadline = time.monotonic() + 5
                while not path.exists() and process.poll() is None and time.monotonic() < deadline:
                    time.sleep(.02)
                self.assertTrue(path.exists(), "mock service startup")

                def send(request):
                    with socket.socket(socket.AF_UNIX) as client:
                        client.settimeout(2)
                        client.connect(str(path))
                        client.sendall(json.dumps(request).encode() + b"\n")
                        with client.makefile("rb") as stream:
                            return json.loads(stream.readline())

                health = send({"operation": "health"})
                result = send({"operation": "observe", "observation": observation(health, time.monotonic_ns())})
                self.assertEqual(result["status"], "VALID_BUT_INHIBITED")
                self.assertIs(result["allow_closed_loop"], False)
            finally:
                process.terminate()
                process.wait(timeout=3)

    def test_install_rollback_and_detect_bad_hash(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            model = root / "checkpoint"
            model.mkdir()
            for name in ("model.safetensors", "config.json", "policy_preprocessor.json", "policy_postprocessor.json",
                         "policy_preprocessor_step_5_normalizer_processor.safetensors",
                         "policy_postprocessor_step_0_unnormalizer_processor.safetensors"):
                (model / name).write_text(f"installer test fixture for {name}")
            hashes = {path.name: sha256(path) for path in model.iterdir()}
            frozen = root / "frozen.json"
            frozen.write_text(json.dumps(dict(model=str(model), model_files=hashes,
                                              weights_sha256=hashes["model.safetensors"])))
            (root / "releases").mkdir()
            for name in ("first", "second"):
                install(root, name, frozen)
                select_release(root, name, "install")
            self.assertEqual((root / "current").readlink(), Path("releases/second"))
            select_release(root, "first", "rollback")
            self.assertEqual((root / "current").readlink(), Path("releases/first"))
            self.assertIs(verify(root / "current")["allow_closed_loop"], False)
            (root / "current/model/model.safetensors").write_text("damaged fixture")
            with self.assertRaisesRegex(ValueError, "release integrity"):
                verify(root / "current")
