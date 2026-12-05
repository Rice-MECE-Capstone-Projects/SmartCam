import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from common import atomic_json
from pipeline import CommandFailed, Pipeline, retryable_teacher_timing


class TimingRetryTests(unittest.TestCase):
    def setup_attempt(self, target, *, outcome="runtime_fault", verified=True):
        target.mkdir(parents=True)
        report = {"paused": True, "stop_status": "STOP_CONFIRMED", "outcome": outcome}
        if outcome == "runtime_fault":
            report["error"] = "RuntimeError: sim_clock_stalled"
        atomic_json(target / "episode.json", report)
        atomic_json(target / "instance.json", {
            "launch": "spawned", "gazebo_pid": 123, "child_returncodes": {"123": -9},
            "process_groups_gone": {"123": verified},
        })
        return report

    def test_does_not_retry_unverified_exit_or_lidar_intervention(self):
        with TemporaryDirectory() as temp:
            target = Path(temp) / "episode"
            report = self.setup_attempt(target, verified=False)
            self.assertFalse(retryable_teacher_timing(report, target))
            assist = Path(temp) / "assist"
            report = self.setup_attempt(assist, outcome="assisted_arrival")
            (assist / "actions.jsonl").write_text('{"source":"safety_stop"}\n')
            self.assertFalse(retryable_teacher_timing(report, assist))
            (assist / "actions.jsonl").write_text('{"source":"expired_command_stop"}\n')
            self.assertTrue(retryable_teacher_timing(report, assist))

    def test_repeat_fault_stops_after_one_archived_retry(self):
        with TemporaryDirectory() as temp:
            with patch("pipeline.ROOT", Path(temp)):
                pipeline = Pipeline("retry_test")
            target = pipeline.out / "teacher" / "train_easy_1050"

            def fail(*_args):
                self.setup_attempt(target)
                raise CommandFailed("test child exit")

            with patch.object(pipeline, "run", side_effect=fail) as run:
                with self.assertRaises(CommandFailed):
                    pipeline.episode({"scene": target.name}, "teacher", "teacher")
            self.assertEqual(run.call_count, 2)
            archived = list((pipeline.out / "failed_attempts" / "teacher").glob("*/episode.json"))
            self.assertEqual(len(archived), 1)
            self.assertEqual(json.loads(archived[0].read_text())["outcome"], "runtime_fault")
            self.assertEqual(json.loads((target / "episode.json").read_text())["outcome"], "runtime_fault")
            with patch.object(pipeline, "run") as rerun:
                with self.assertRaisesRegex(RuntimeError, "previous motion episode failed"):
                    pipeline.episode({"scene": target.name}, "teacher", "teacher")
                rerun.assert_not_called()
