"""Run the offline Shadow/Mock chain with audited Gazebo RGB and synthetic state."""
import argparse
import base64
import json
import math
from pathlib import Path
import signal
import sys
import time
from threading import Event, RLock, Thread

import numpy as np

KIT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KIT / "deployment"))
from gateway import FRAME, UNITS
from indoor_contract import REPLAY, TASKS
from mock_control import Mode, MockController, MockSupervisor
from offboard_shadow import ShadowService, predictor
from physical_adapter import Sample, observation
from replay_verified_gazebo import frames


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episode", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seconds", type=float, default=4)
    parser.add_argument("--authorize-mock", action="store_true", required=True)
    opts = parser.parse_args()
    if not math.isfinite(opts.seconds) or opts.seconds <= 0:
        parser.error("--seconds must be positive and finite")
    opts.output.mkdir(parents=True, exist_ok=False)
    enabled = True

    def stop(_number, _frame):
        nonlocal enabled
        enabled = False

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    inputs = frames(opts.episode)
    controller = MockController()
    ctrl = MockSupervisor(controller)
    lock, finished = RLock(), Event()

    def deadman():
        while not finished.wait(.025):
            with lock:
                ctrl.tick()

    watchdog = Thread(target=deadman, daemon=False)
    original = json.loads((opts.episode / "episode.json").read_text())
    task = original["task"] if original["task"] in TASKS.values() else TASKS[original["target_category"]]

    if opts.checkpoint is not None:
        import torch
        predict = predictor(opts.checkpoint, "cuda")
    else:
        def predict(_pixels, _state, _task):
            return dict(action=[.04, .1], units=UNITS, frame=FRAME)

    model = ShadowService(predict, tasks=TASKS.values())
    health = model.health()
    seq = 0
    applied = 0

    def acquire(index):
        nonlocal seq
        seq += 1
        rgb, _, clearance, raw_stamp = inputs[index]
        pixels = np.frombuffer(base64.b64decode(rgb), dtype=np.uint8).reshape((240, 320, 3))
        now = time.monotonic_ns()
        with lock:
            current = ctrl.tick()
        samples = (Sample(raw_stamp, now, "recorded_gazebo_rgb", None),
                   Sample(raw_stamp, now, FRAME, list(current.applied)),
                   Sample(raw_stamp, now, "recorded_gazebo_scan", clearance))
        obs = observation(health, seq, samples, pixels, now, task=task, input_scope=REPLAY)
        # This local simulation input never leaves this process.
        obs["estop"] = False
        if opts.checkpoint is not None:
            torch.manual_seed(173 + index)
        reply = model.observe(obs)
        return reply, clearance, current, time.monotonic_ns() - now

    watchdog.start()
    try:
        # Warm the policy while DISARMED. Search only for a locally eligible
        # fixture frame; this run is an interface test, not navigation scoring.
        for index in range(len(inputs)):
            if not enabled:
                break
            report, preflight_clearance, _, _ = acquire(index)
            if report["status"] == "VALID_BUT_INHIBITED" and max(map(abs, report["candidate"]["action"])) > .01:
                break
        else:
            raise RuntimeError("No eligible recorded fixture to begin mock integration")
        if enabled:
            with lock:
                ctrl.begin()
                ctrl.qualify(report, model.session, model.clock_domain, preflight_clearance)
                token = ctrl.grant("offline-fixture")
            start = time.monotonic()
            with (opts.output / "ticks.jsonl").open("w") as log:
                for offset in range(len(inputs)):
                    if not enabled or time.monotonic() - start >= opts.seconds:
                        break
                    if offset == 0:
                        time.sleep(.10)
                    probe = min(index + offset, len(inputs) - 1)
                    reply, clearance, before, latency = acquire(probe)
                    with lock:
                        accepted = ctrl.consume(reply, clearance, token) if enabled else False
                        after = ctrl.tick()
                    applied += int(accepted and any(after.applied))
                    log.write(json.dumps(dict(seq=seq, frame_index=probe, instruction=task,
                                              mode=ctrl.mode.value, reason=ctrl.reason,
                                              predicted=(reply.get("candidate") or {}).get("action"),
                                              mock_applied=after.applied, measured_feedback=before.applied,
                                              pose=after.pose, latency_ms=latency/1e6,
                                              clearance_m=clearance, allow_closed_loop=False,
                                              physical_applied=[0, 0])) + "\n")
                    log.flush()
                    if ctrl.mode is Mode.FAULT_LATCHED:
                        break
                    time.sleep(.05)
            if enabled and not applied:
                raise RuntimeError("Mock integration did not exercise an accepted nonzero synthetic command")
    finally:
        finished.set()
        watchdog.join()
        prior = ctrl.mode.value
        ctrl.shutdown()
        feedback = ctrl.tick()
        (opts.output / "summary.json").write_text(json.dumps(dict(
            scope="archived Gazebo RGB and scan with synthetic MockController state feedback",
            model="cuda" if opts.checkpoint else "fixture", applied_mock_frames=applied,
            mode_before_shutdown=prior, final_mode=ctrl.mode.value, final_mock_velocity=feedback.applied,
            physical_applied=[0, 0], allow_closed_loop=False, interrupted=not enabled), indent=2)+"\n")


if __name__ == "__main__":
    main()
