"""Start an active synthetic controller and verify clean SIGTERM handling."""
import argparse
import json
from pathlib import Path
import signal
import subprocess
import sys
import time


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--episode", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    runner = Path(__file__).with_name("run_mock_control.py")
    child = subprocess.Popen([sys.executable, "-B", str(runner), "--authorize-mock", "--episode",
                              str(args.episode), "--output", str(args.output), "--seconds", "10"])
    try:
        log = args.output / "ticks.jsonl"
        for _ in range(120):
            if log.is_file():
                rows = [json.loads(line) for line in log.read_text().splitlines() if line.endswith("}")]
                if any(row["mode"] == "MOCK_CONTROL" and any(row["mock_applied"]) for row in rows):
                    break
            if child.poll() is not None:
                raise RuntimeError("Mock process exited before the signal")
            time.sleep(.05)
        else:
            raise RuntimeError("Mock never established nonzero synthetic feedback")
        child.send_signal(signal.SIGTERM)
        assert child.wait(timeout=7) == 0
        summary = json.loads((args.output / "summary.json").read_text())
        assert summary["interrupted"] and summary["mode_before_shutdown"] == "MOCK_CONTROL"
        assert summary["final_mock_velocity"] == [0., 0.] and summary["final_mode"] == "DISARMED"
        assert summary["physical_applied"] == [0, 0] and summary["allow_closed_loop"] is False
    finally:
        if child.poll() is None:
            child.kill()
            child.wait()


if __name__ == "__main__":
    main()
