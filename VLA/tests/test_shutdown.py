import fcntl
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from common import atomic_json
from episode import process_group_gone, stop_child
from shutdown import NO_INSTANCE_STARTED, STOP_CONFIRMED, STOP_UNVERIFIED, shutdown


class ShutdownTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.run_dir = Path(temp.name) / "results" / "test"
        self.episode = self.run_dir / "demo_probe" / "demo_easy_0"
        self.episode.mkdir(parents=True)

    def test_real_child_exit_confirms_stop_independently_of_pause(self):
        with subprocess.Popen(["/bin/sleep", "10"], start_new_session=True) as child:
            stop_child(child)
            self.assertLess(child.returncode, 0)
            self.assertTrue(process_group_gone(child.pid))
            atomic_json(self.episode / "instance.json", dict(
                launch="spawned", gazebo_pid=child.pid, child_returncodes={str(child.pid): child.returncode},
                process_groups_gone={str(child.pid): True}, clock_freeze_confirmed=False,
            ))
        result = shutdown(self.run_dir, 0)
        self.assertEqual(result["status"], STOP_CONFIRMED)
        self.assertFalse(result["episodes"]["demo_probe/demo_easy_0"]["clock_freeze_confirmed"])

    def test_shutdown_command_records_its_own_exit_codes(self):
        command = [sys.executable, "-c",
                   "import pipeline, sys; from pathlib import Path; pipeline.ROOT=Path(sys.argv.pop(1)); "
                   "raise SystemExit(pipeline.main())",
                   str(self.run_dir.parent.parent), "shutdown", "--run", self.run_dir.name, "--shutdown-timeout", "0"]
        atomic_json(self.episode / "instance.json", {"launch": "not_started"})
        result = subprocess.run(command, capture_output=True, text=True, check=False)
        self.assertEqual((result.returncode, json.loads(result.stdout)["status"]), (0, NO_INSTANCE_STARTED))

        atomic_json(self.episode / "instance.json", {"launch": "spawned", "gazebo_pid": 123})
        atomic_json(self.episode / "episode.json", {"outcome": "runtime_fault"})
        result = subprocess.run(command, capture_output=True, text=True, check=False)
        self.assertEqual((result.returncode, json.loads(result.stdout)["status"]), (2, STOP_UNVERIFIED))
        self.assertTrue((self.episode / "STOP").exists())

    def test_active_pipeline_is_unverified(self):
        with (self.run_dir / ".pipeline.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            result = shutdown(self.run_dir, 0)
        self.assertEqual(result["status"], STOP_UNVERIFIED)
        self.assertFalse(result["pipeline_lock_idle"])

    def test_unparseable_record_is_unverified(self):
        (self.episode / "instance.json").write_text("[]")
        self.assertEqual(shutdown(self.run_dir, 0)["status"], STOP_UNVERIFIED)
