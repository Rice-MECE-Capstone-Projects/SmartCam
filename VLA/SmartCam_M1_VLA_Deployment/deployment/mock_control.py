"""In-process simulation only. No ROS, network, or physical actuator endpoints."""
from dataclasses import dataclass
from enum import Enum
import math
import time
from uuid import uuid4

from gateway import ShadowGateway, TTL_NS, require

class Mode(str, Enum):
    DISARMED = "DISARMED"
    PREFLIGHT = "PREFLIGHT"
    SHADOW = "SHADOW"
    MOCK_CONTROL = "MOCK_CONTROL"
    FAULT_LATCHED = "FAULT_LATCHED"


@dataclass(frozen=True)
class Feedback:
    pose: tuple
    applied: tuple
    time_ns: int


class MockController:
    """Body x forward and z positive left. Integration only affects synthetic state."""

    def __init__(self, now=time.monotonic_ns):
        self.now = now
        self._stamp = now()
        self._last_command = self._stamp
        self._pose = (0., 0., 0.)
        self._applied = (0., 0.)
        self._expires = self._stamp

    def _advance(self, now):
        require(now >= self._stamp, "mock_clock_reversed")
        dt = max(0, min(now, self._expires) - self._stamp) / 1e9
        x, y, yaw = self._pose
        v, w = self._applied
        end_yaw = yaw + w * dt
        if abs(w) > 1e-9:
            x += v / w * (math.sin(end_yaw) - math.sin(yaw))
            y += v / w * (math.cos(yaw) - math.cos(end_yaw))
        else:
            x += v * math.cos(yaw) * dt
            y += v * math.sin(yaw) * dt
        self._pose = x, y, math.remainder(end_yaw, math.tau)
        self._stamp = now
        if now >= self._expires:
            self._applied = (0., 0.)

    def command(self, desired, expires, now):
        require(now < expires <= now + TTL_NS, "mock_deadline")
        dt = (now - self._last_command) / 1e9
        self._advance(now)
        self._last_command = now
        # Synthetic slew bounds, deliberately independent of unknown M1 dynamics.
        self._applied = tuple(prior + max(-limit * dt, min(limit * dt, target - prior))
                              for prior, target, limit in zip(self._applied, desired, (.4, 1.0), strict=True))
        self._expires = expires

    def stop(self, now):
        try:
            self._advance(now)
        finally:
            self._expires = now
            self._last_command = now
            self._applied = (0., 0.)

    def feedback(self, now):
        self._advance(now)
        return Feedback(self._pose, self._applied, now)


class MockSupervisor:
    def __init__(self, controller, now=time.monotonic_ns):
        require(type(controller) is MockController, "mock_controller_only")
        self.controller = controller
        self.now = now
        self.mode = Mode.DISARMED
        self.owner = self.token = self.deadline = self.gateway = self.last_capture = None
        self.reason = "startup"

    def _set(self, mode, reason):
        self.mode, self.reason = mode, reason

    def begin(self):
        require(self.mode is Mode.DISARMED, "disarm_before_preflight")
        self._set(Mode.PREFLIGHT, "preflight")

    def qualify(self, verdict, session, clock_domain, clearance):
        require(self.mode is Mode.PREFLIGHT, "preflight_required")
        if not verdict.get("candidate") or verdict.get("status") != "VALID_BUT_INHIBITED":
            self.fault("preflight_observation_rejected")
            return
        self.gateway = ShadowGateway(session, clock_domain)
        candidate = verdict["candidate"]
        checked = self.gateway.inspect(candidate, clearance, False, self.now())
        if checked["status"] != "VALID_BUT_INHIBITED":
            self.fault(checked["reason"])
            return
        self.last_capture = candidate["capture_ns"]
        self._set(Mode.SHADOW, "preflight_passed")

    def grant(self, operator):
        if self.mode is Mode.MOCK_CONTROL:
            self.fault("control_authority_conflict")
            return None
        require(self.mode is Mode.SHADOW and isinstance(operator, str) and operator.strip(),
                "explicit_mock_authority_required")
        self.owner, self.token = operator, uuid4().hex
        self.deadline = self.now() + TTL_NS
        self._set(Mode.MOCK_CONTROL, "operator_mock_grant")
        return self.token

    def _stop(self, mode, reason):
        self._set(mode, reason)
        self.owner = self.token = self.deadline = self.gateway = self.last_capture = None
        try:
            self.controller.stop(self.now())
        except Exception:
            self._set(Mode.FAULT_LATCHED, "mock_stop_fault")

    def fault(self, reason):
        self._stop(Mode.FAULT_LATCHED, reason)

    def disarm(self):
        self._stop(Mode.DISARMED, "operator_disarm")

    def reset_fault(self, operator_confirmed):
        require(self.mode is Mode.FAULT_LATCHED and operator_confirmed is True, "operator_reset_required")
        self.disarm()

    def takeover(self):
        self.fault("manual_takeover")

    def estop(self):
        self.fault("estop")

    def tick(self, now=None):
        now = self.now() if now is None else now
        if self.mode is Mode.MOCK_CONTROL and now >= self.deadline:
            self.fault("communication_watchdog")
        try:
            return self.controller.feedback(now)
        except Exception:
            self.fault("mock_feedback_fault")
            return None

    def consume(self, output, clearance, token):
        now = self.now()
        self.tick(now)
        if self.mode is not Mode.MOCK_CONTROL:
            return False
        if token != self.token:
            self.fault("control_authority_conflict")
            return False
        if not isinstance(output, dict):
            self.fault("invalid_inference_envelope")
            return False
        if output.get("status") != "VALID_BUT_INHIBITED":
            self.fault(output.get("reason", "invalid_inference"))
            return False
        candidate = output.get("candidate")
        gate = self.gateway.inspect(candidate, clearance, False, now)
        if gate["status"] != "VALID_BUT_INHIBITED":
            self.fault(gate["reason"])
            return False
        if candidate["capture_ns"] <= self.last_capture:
            self.fault("out_of_order_capture")
            return False
        self.last_capture = candidate["capture_ns"]
        self.deadline = candidate["expires_ns"]
        if now >= self.deadline:
            self.fault("expired_candidate")
            return False
        try:
            self.controller.command(candidate["action"], self.deadline, now)
        except Exception:
            self.fault("mock_controller_fault")
            return False
        return True

    def shutdown(self):
        self._stop(Mode.DISARMED, "shutdown")
