import json
from pathlib import Path
import tempfile
import unittest

from scripts.analyze_experiment import shadow


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


class StationaryAcceptanceTest(unittest.TestCase):
    def fixture(self, *, pose_x=0., prediction_delay_s=0, dropped_prediction=False, abort=None):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        run = Path(scratch.name)
        observer = run / "observer"
        observer.mkdir()
        (run / "sensor_audit.json").write_text(json.dumps({"status": "PASS"}))
        stamps = [1_000_000_000 + i * 250_000_000 for i in range(245)]
        events, poses = [], []
        for index, stamp in enumerate(stamps):
            poses.append(dict(odom_stamp_ns=stamp, scan_stamp_ns=stamp, state_source="rf2o_scan_matching",
                              age_ms=45., pose_m_rad=[pose_x * index / (len(stamps) - 1), 0., 0.]))
            if dropped_prediction and 100 <= index <= 102:
                continue
            result = dict(candidate=dict(expires_ns=stamp + 500_000_000), pid_preview={"scope": "diagnostic_only"},
                          allow_closed_loop=False, executed=False, applied_action=[0., 0.])
            native = stamp + round(prediction_delay_s * 1e9)
            events.append(dict(native_headers_ns=[native] * 3, response_ns=stamp + 150_000_000, result=result))
        write_jsonl(observer / "measured_pose.jsonl", poses)
        write_jsonl(observer / "inferences.jsonl", events)
        (observer / "capture_summary.json").write_text(json.dumps(dict(
            allow_closed_loop=False, watchdog_ms=500, requests=len(events), timely_predictions=len(events),
            nonzero_applied_actions=0, abort_reason=abort)))
        return shadow(run)

    def test_valid_window_has_fresh_pose_prediction_and_a_pid_preview(self):
        result = self.fixture()
        self.assertTrue(result["LIVE_PHYSICAL_SHADOW_READY"])
        self.assertEqual(result["shared_pose_prediction_span_s"], 61.)

    def test_disjoint_pose_and_prediction_windows_do_not_qualify(self):
        result = self.fixture(prediction_delay_s=10)
        self.assertFalse(result["LIVE_PHYSICAL_SHADOW_READY"])
        self.assertEqual(result["continuous_qualified_pose_span_s"], 61.)
        self.assertLess(result["shared_pose_prediction_span_s"], 60.)

    def test_prediction_watchdog_gap_breaks_shared_window(self):
        self.assertFalse(self.fixture(dropped_prediction=True)["LIVE_PHYSICAL_SHADOW_READY"])

    def test_measured_movement_or_external_motion_graph_abort_blocks_acceptance(self):
        self.assertFalse(self.fixture(pose_x=.20)["LIVE_PHYSICAL_SHADOW_READY"])
        self.assertFalse(self.fixture(abort="unexpected_motion_publishers")["LIVE_PHYSICAL_SHADOW_READY"])
