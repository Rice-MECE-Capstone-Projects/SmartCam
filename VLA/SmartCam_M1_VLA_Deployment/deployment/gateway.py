"""Local Shadow candidate validation. This module exposes no actuator interface."""
import math
import time


TTL_NS = 500_000_000
SKEW_NS = 150_000_000
MAX_FORWARD_M_S = .08
MAX_YAW_RAD_S = .25
UNITS = ["m/s", "rad/s"]
FRAME = "base_footprint"


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def fresh(stamp, now):
    require(type(stamp) is int and 0 <= now - stamp <= TTL_NS, "stale_or_future_capture")


def finite(value):
    return type(value) in (int, float) and -math.inf < value < math.inf


class ShadowGateway:
    def __init__(self, session, clock_domain):
        self.session, self.clock_domain = session, clock_domain
        self.last_sequence = -1

    def inspect(self, candidate, obstacle_m, estop, now=None):
        now = time.monotonic_ns() if now is None else now
        verdict = dict(allow_closed_loop=False, executed=False, applied_action=[0.0, 0.0])
        try:
            require(isinstance(candidate, dict) and candidate.get("protocol") == "doornav_candidate.v1",
                    "candidate_protocol")
            require(candidate.get("session") == self.session and candidate.get("clock_domain") == self.clock_domain,
                    "candidate_session_or_clock")
            require(candidate.get("allow_closed_loop") is False and candidate.get("executed") is False,
                    "candidate_release_forbidden")
            seq = candidate.get("seq")
            require(type(seq) is int and seq > self.last_sequence, "candidate_replay")
            capture, generated, expires = (candidate.get(key) for key in ("capture_ns", "generated_ns", "expires_ns"))
            fresh(capture, now)
            require(type(generated) is int and capture <= generated <= now
                    and expires == capture + TTL_NS, "candidate_timestamps")
            require(candidate.get("units") == UNITS and candidate.get("frame") == FRAME, "candidate_units_or_frame")
            action = candidate.get("action")
            require(isinstance(action, list) and len(action) == 2 and all(finite(x) for x in action), "candidate_action")
            self.last_sequence = seq
            require(0 <= action[0] <= MAX_FORWARD_M_S and abs(action[1]) <= MAX_YAW_RAD_S,
                    "candidate_limit")
            require(estop is False, "estop_or_invalid_state")
            require(finite(obstacle_m) and obstacle_m >= .60, "obstacle_or_invalid_scan")
        except ValueError as exc:
            return dict(verdict, status="REJECTED", reason=str(exc))
        return dict(verdict, status="VALID_BUT_INHIBITED")
