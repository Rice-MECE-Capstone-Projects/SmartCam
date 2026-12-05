import ast
from pathlib import Path
import unittest


class PhysicalActuationBoundaryTest(unittest.TestCase):
    def test_physical_programs_have_no_ros_actuation_endpoint(self):
        package = Path(__file__).resolve().parents[1]
        paths = [package / "deployment" / name for name in
                 ("physical_shadow_ros.py", "physical_shadow_model.py", "physical_adapter.py",
                  "physical_diagnostics.py", "offboard_shadow.py", "readonly_board_capture.py",
                  "recording_model.py", "motion_ownership_audit.py")]
        paths.extend(package / "scripts" / name for name in
                     ("audit_physical_sensors.py", "record_readonly_m1.py"))
        for path in paths:
            with self.subTest(name=path.name):
                syntax = ast.parse(path.read_text())
                calls = {node.func.attr for node in ast.walk(syntax)
                         if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)}
                self.assertTrue({"create_publisher", "create_client", "publish", "call_async"}.isdisjoint(calls))
