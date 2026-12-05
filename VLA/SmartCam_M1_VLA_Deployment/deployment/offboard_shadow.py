#!/usr/bin/env python3
"""Local mock and Shadow inference with no ROS, remote socket or motor endpoint."""
import argparse
import base64
import binascii
import json
import os
from pathlib import Path
import socketserver
import sys
import time
import uuid

from gateway import FRAME, SKEW_NS, TTL_NS, UNITS, ShadowGateway, finite, fresh, require

ROOT = Path(__file__).resolve().parents[1]
TASK = json.loads((ROOT / "configs/experiment.json").read_text())["task"]
SHAPE = (240, 320, 3)
RGB_BYTES = 240 * 320 * 3
MAX_MESSAGE_BYTES = 320_000


def clock_domain():
    boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    return f"linux_monotonic_ns:{boot}"


class ShadowService:
    def __init__(self, predict, *, now=time.monotonic_ns, tasks=(TASK,)):
        self.predict, self.now = predict, now
        self.tasks = frozenset(tasks)
        self.session, self.clock_domain = uuid.uuid4().hex, clock_domain()
        self.gateway = ShadowGateway(self.session, self.clock_domain)
        self.last_sequence = -1

    def health(self):
        return dict(protocol="doornav_shadow.v1", session=self.session, clock_domain=self.clock_domain,
                    freshness_ns=TTL_NS, allow_closed_loop=False, mode="shadow")

    def observe(self, obs):
        rejected = dict(status="REJECTED", allow_closed_loop=False, executed=False, applied_action=[0.0, 0.0])
        try:
            require(isinstance(obs, dict) and obs.get("protocol") == "doornav_observation.v1", "observation_protocol")
            require(obs.get("session") == self.session and obs.get("clock_domain") == self.clock_domain,
                    "observation_session_or_clock")
            require(obs.get("allow_closed_loop") is False, "observation_release_forbidden")
            seq = obs.get("seq")
            require(type(seq) is int and seq > self.last_sequence, "observation_replay")
            task = obs.get("task")
            require(isinstance(task, str) and task in self.tasks, "observation_task")
            rgb, odom, scan = (obs.get(key) for key in ("rgb", "odom", "scan"))
            require(all(isinstance(sample, dict) for sample in (rgb, odom, scan)), "missing_sensor")
            stamps = [sample.get("capture_ns") for sample in (rgb, odom, scan)]
            for stamp in stamps:
                fresh(stamp, self.now())
            earliest = min(stamps)
            require(max(stamps) - earliest <= SKEW_NS, "sensor_pair_skew")
            require(rgb.get("encoding") == "rgb8" and rgb.get("shape") == list(SHAPE), "rgb_contract")
            require(odom.get("units") == UNITS and odom.get("frame") == FRAME, "odom_units_or_frame")
            state = odom.get("measured_state")
            require(isinstance(state, list) and len(state) == 2 and all(finite(x) for x in state), "odom_state")
            raw_rgb = rgb.get("raw_base64")
            require(isinstance(raw_rgb, str) and len(raw_rgb) == 4 * ((RGB_BYTES + 2) // 3), "rgb_size")
            pixels = base64.b64decode(raw_rgb, validate=True)
            require(len(pixels) == RGB_BYTES, "rgb_size")
            self.last_sequence = seq
            fresh(earliest, self.now())
            model = self.predict(pixels, state, task)
            generated = self.now()
            fresh(earliest, generated)
            action = model["action"]
            require(isinstance(action, list) and len(action) == 2 and all(finite(x) for x in action), "candidate_action")
            require(model["units"] == UNITS and model["frame"] == FRAME, "candidate_units_or_frame")
            candidate = dict(protocol="doornav_candidate.v1", session=self.session, seq=seq,
                             clock_domain=self.clock_domain, capture_ns=earliest, generated_ns=generated,
                             expires_ns=earliest + TTL_NS, units=model["units"], frame=model["frame"],
                             action=action, allow_closed_loop=False, executed=False)
            verdict = self.gateway.inspect(candidate, scan.get("front_obstacle_m"), obs.get("estop"), self.now())
            return dict(verdict, candidate=candidate)
        except (ValueError, binascii.Error) as exc:
            return dict(rejected, reason=str(exc))
        except Exception as exc:
            return dict(rejected, reason="inference_or_sensor_error", error_type=type(exc).__name__)


class Handler(socketserver.StreamRequestHandler):
    def handle(self):
        self.request.settimeout(2)
        try:
            payload = self.rfile.readline(MAX_MESSAGE_BYTES + 1)
            require(payload.endswith(b"\n") and len(payload) <= MAX_MESSAGE_BYTES, "request_size")
            request = json.loads(payload)
            require(isinstance(request, dict), "request_envelope")
            if request == {"operation": "health"}:
                reply = self.server.inference.health()
            else:
                require(set(request) == {"operation", "observation"} and request["operation"] == "observe",
                        "request_operation")
                reply = self.server.inference.observe(request["observation"])
        except (ValueError, TimeoutError) as exc:
            reply = dict(status="REJECTED", reason=str(exc), allow_closed_loop=False, executed=False,
                         applied_action=[0.0, 0.0])
        self.wfile.write(json.dumps(reply, allow_nan=False, separators=(",", ":")).encode() + b"\n")


def predictor(checkpoint, device):
    sys.path.insert(0, str(ROOT / "src"))
    import numpy as np
    from policy import Policy
    policy = Policy(checkpoint, device)

    def predict(pixels, state, task):
        return policy.predict(np.frombuffer(pixels, dtype=np.uint8).reshape(SHAPE), state, task)

    return predict


def mock_policy(_pixels, _state, _task):
    return dict(action=[.02, 0.0], units=UNITS, frame=FRAME)


def serve(path, inference):
    path = path.absolute()
    parent = path.parent.stat()
    if parent.st_uid != os.getuid() or parent.st_mode & 0o077:
        raise ValueError("socket directory must be private and owned by the current user")
    mask = os.umask(0o177)
    try:
        server = socketserver.UnixStreamServer(str(path), Handler)
    finally:
        os.umask(mask)
    inode = path.stat().st_ino
    try:
        with server:
            server.inference = inference
            server.serve_forever()
    finally:
        if path.exists() and path.stat().st_ino == inode:
            path.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--socket", type=Path, required=True)
    model = parser.add_mutually_exclusive_group(required=True)
    model.add_argument("--checkpoint", type=Path)
    model.add_argument("--mock", action="store_true")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    engine = mock_policy if args.mock else predictor(args.checkpoint.resolve(), args.device)
    try:
        serve(args.socket, ShadowService(engine))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
