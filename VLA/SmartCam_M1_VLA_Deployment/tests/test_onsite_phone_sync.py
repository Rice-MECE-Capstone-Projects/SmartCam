from contextlib import redirect_stdout
import hashlib
from io import StringIO
import os
import sys
import unittest
from types import SimpleNamespace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from onsite_phone_sync import (
    READY_CUE, STOP_CUE, accept_start, accept_stop, approved_entry, notice, run_approved_launch,
)
import onsite_phone_sync as sync


class PhoneSyncTest(unittest.TestCase):
    def setUp(self):
        self.session = {"state": "WAITING_PHONE", "experiment_id": "M1-pid-1"}

    def test_start_requires_matching_id_recording_reply_and_explicit_owner(self):
        for run_id, reply, approver in [
            ("another-run", "录像已开始", "operator"),
            ("M1-pid-1", "准备好了", "operator"),
            ("M1-pid-1", "录像已开始", ""),
        ]:
            with self.subTest(reply=reply, approver=approver):
                with self.assertRaises(ValueError):
                    accept_start(self.session, run_id, reply, approver)
                self.assertEqual(self.session["state"], "WAITING_PHONE")

    def test_authorization_is_scoped_to_one_slate(self):
        accept_start(self.session, "M1-pid-1", "录像已开始", "operator")
        self.assertEqual(self.session["state"], "AUTHORIZED")
        with self.assertRaises(ValueError):
            accept_start(self.session, "M1-pid-1", "录像已开始", "operator")

    def test_stop_requires_motion_started_and_confirmed_disarmed_stop(self):
        accept_start(self.session, "M1-pid-1", "录像已开始", "operator")
        result = {"experiment_id": "M1-pid-1", "motion_started": True, "stop_confirmed": True,
                  "allow_closed_loop": False, "physical_motion": "DISARMED"}
        with self.assertRaises(ValueError):
            accept_stop(self.session, result)
        self.session["state"] = "RUNNING"
        for change in [
            {"experiment_id": "another-run"}, {"motion_started": False},
            {"stop_confirmed": False}, {"allow_closed_loop": True}, {"physical_motion": "ARMED"},
        ]:
            with self.subTest(change=change):
                with self.assertRaises(ValueError):
                    accept_stop(self.session, {**result, **change})
                self.assertEqual(self.session["state"], "RUNNING")
        accept_stop(self.session, result)
        self.assertEqual(self.session["state"], "STOP_CONFIRMED")

    def test_only_approved_command_is_started_once_for_this_slate(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            executable = root / "controller"
            executable.write_text("""#!/usr/bin/python3
import argparse, json
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--experiment-id")
parser.add_argument("--recording-dir")
parser.add_argument("--result-file", type=Path)
args = parser.parse_args()
args.result_file.write_text(json.dumps({"experiment_id": args.experiment_id, "motion_started": True,
    "recording": args.recording_dir, "stop_confirmed": True, "allow_closed_loop": False,
    "physical_motion": "DISARMED"}))
""")
            executable.chmod(0o700)
            stage = {"physical_launch": str(executable)}
            approval = hashlib.sha256(executable.read_bytes()).hexdigest()
            self.assertIsNone(approved_entry(stage, "unapproved"))
            launch = approved_entry(stage, approval)
            self.session.update(approved_launch=launch, recording=str(root / "workstation"))
            with self.assertRaises(ValueError):
                run_approved_launch(root, self.session, launch)
            self.assertFalse((root / "controller-result.json").exists())
            accept_start(self.session, "M1-pid-1", "录像已开始", "operator")
            with self.assertRaises(ValueError):
                run_approved_launch(root, self.session, {**launch, "sha256": "changed"})
            result = run_approved_launch(root, self.session, launch)
            self.assertEqual(result["experiment_id"], "M1-pid-1")
            self.assertEqual(result["recording"], str(root / "workstation"))
            with self.assertRaises(ValueError):
                run_approved_launch(root, self.session, launch)
            accept_stop(self.session, result)

    def test_phone_cues_display_the_same_run_slate_on_desktop_and_terminal(self):
        for cue in (READY_CUE, STOP_CUE):
            with self.subTest(cue=cue), patch.dict(os.environ, {"DISPLAY": ":1"}), \
                 patch("onsite_phone_sync.subprocess.Popen") as popup, redirect_stdout(StringIO()) as terminal:
                notice(cue, "Chair Navigation", "M1-chair-1")
                text = terminal.getvalue().strip()
                self.assertTrue(text.startswith(cue))
                self.assertIn("实验名称：Chair Navigation", text)
                self.assertIn("实验编号：M1-chair-1", text)
                self.assertIn("UTC：", text)
                self.assertIn(text, popup.call_args.args[0])


class InteractiveApprovalTest(unittest.TestCase):
    def test_direct_approval_replaces_site_file_but_keeps_live_ownership_gate(self):
        with patch.object(sync, "confirm_interactively") as confirm:
            approval = sync.approve_supervised_chair()
        confirm.assert_called_once()
        graph = {"stable": True, "reasons": [], "snapshots": []}
        reply = SimpleNamespace(returncode=0, stdout=sync.json.dumps(graph), stderr="")
        with patch.object(sync, "read_json", side_effect=AssertionError("Site file must not be read")), \
                patch.object(sync.subprocess, "run", return_value=reply) as command:
            checks = sync.preflight(None, "chair", operator_approval=approval)
        self.assertEqual(checks["blockers"], [])
        self.assertEqual(checks["motion_owner"], sync.CHAIR_OWNER)
        self.assertEqual(command.call_args.args[0], [str(sync.KIT / "scripts/audit_motion_ownership.sh")])
        graph["reasons"] = [{"topic": "/controller/cmd_vel", "publishers": {"/other": 1}}]
        reply.stdout = sync.json.dumps(graph)
        with patch.object(sync.subprocess, "run", return_value=reply):
            self.assertTrue(sync.preflight(None, "chair", operator_approval=approval)["blockers"])

    def test_cancelled_dialog_missing_stop_or_changed_entry_cannot_authorize(self):
        with patch.dict(os.environ, {"DISPLAY": ":1"}), \
                patch.object(sync.subprocess, "run", return_value=SimpleNamespace(returncode=1)):
            with self.assertRaises(ValueError):
                sync.approve_supervised_chair()
        with patch.object(sync, "confirm_interactively"):
            approval = sync.approve_supervised_chair()
        for field in ("manual_stop_available", "operator_present", "swept_clearance_confirmed"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                sync.interactive_entry({**approval, field: False})
        with self.assertRaises(ValueError):
            sync.interactive_entry({**approval, "approved_launch": {**approval["approved_launch"], "sha256": "changed"}})

    def test_single_use_authorization_still_requires_phone_confirmation(self):
        with patch.object(sync, "confirm_interactively"):
            approval = sync.approve_supervised_chair()
        session = dict(state="WAITING_PHONE", experiment_id="interactive-1", operator_approval=approval)
        with self.assertRaises(ValueError):
            sync.accept_start(session, "interactive-1", "", "operator")
        sync.accept_start(session, "interactive-1", sync.PHONE_CONFIRMATION, "operator")
        with self.assertRaises(ValueError):
            sync.accept_start(session, "interactive-1", sync.PHONE_CONFIRMATION, "operator")

    def test_failure_before_dispatch_exports_without_claiming_motion_or_stop(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            session = dict(state="RUNNING", experiment_id="interactive-aborted")
            result = dict(experiment_id=session["experiment_id"], command_sent=False,
                          motion_started=False, stop_confirmed=False, reason="DDS peer unavailable")
            with patch.object(sync, "notice"), patch.object(sync, "finish_recording") as finish:
                sync.confirm_finished(root, session, result, "Motion Demonstration")
            self.assertEqual(session["state"], "ABORTED_BEFORE_MOTION")
            self.assertFalse(result["motion_started"])
            self.assertFalse(result["stop_confirmed"])
            finish.assert_called_once_with(root, session, result)
