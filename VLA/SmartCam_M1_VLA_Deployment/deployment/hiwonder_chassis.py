"""Translate a qualified Chair reference to the stock MentorPi ROS 2 interface.

The caller owns the ROS publisher, motion authorization and independent stop.
The adapter accepts the candidate and matched RF2O/LD19 observation from the
existing recorder. All observation and command times are workstation monotonic.
"""
from dataclasses import dataclass

from geometry_msgs.msg import Twist

from gateway import MAX_FORWARD_M_S, MAX_YAW_RAD_S, SKEW_NS, ShadowGateway, fresh, require
from low_level.pose_pid_controller import Limits, PosePID, ZERO
from low_level.state_estimator import State
from low_level.vla_reference_generator import VLAReference


COMMAND_TOPIC = "/controller/cmd_vel"


@dataclass(frozen=True)
class ChairCommand:
    reason: str
    generated_ns: int
    expires_ns: int = 0
    reference_pose_m_rad: tuple | None = None
    pid_body_velocity_si: tuple = ZERO

    def twist_at(self, now_ns, *, estop):
        message = Twist()
        if self.generated_ns <= now_ns < self.expires_ns and estop is False:
            message.linear.x = max(0., self.pid_body_velocity_si[0])
            message.angular.z = self.pid_body_velocity_si[2]
        return message


class ChairChassisAdapter:
    def __init__(self, session, clock_domain):
        self.gate = ShadowGateway(session, clock_domain)
        self.reference = VLAReference()
        self.pid = PosePID(bounds=Limits(speed=MAX_FORWARD_M_S, yaw_rate=MAX_YAW_RAD_S))

    def plan(self, candidate, observation, now_ns, *, estop):
        """Evaluate one VLA candidate against its paired independent feedback."""
        self.reference.cancel()
        self.pid.cancel()
        if not isinstance(observation, dict):
            return ChairCommand("missing_qualified_rf2o_observation", now_ns)
        verdict = self.gate.inspect(candidate, observation.get("clearance_m"), estop, now_ns)
        if verdict["status"] != "VALID_BUT_INHIBITED":
            return ChairCommand(verdict["reason"], now_ns)

        try:
            require(observation["seq"] == candidate["seq"], "observation_sequence")
            capture_ns = observation["lower_capture_ns"]
            _, odom_ns, _ = capture_ns
            for stamp in capture_ns:
                fresh(stamp, now_ns)
            require(min(capture_ns) == candidate["capture_ns"]
                    and max(capture_ns) - min(capture_ns) <= SKEW_NS, "observation_timestamps")
            _, native_odom, native_scan = observation["native_headers_ns"]
            require(type(native_odom) is int and native_odom > 0 and native_odom == native_scan,
                    "rf2o_native_scan_pair_unavailable")
            measured = observation["measured"]
            state = State(odom_ns, measured["pose_m_rad"], measured["body_velocity_si"], "rf2o_only")
            reference = self.reference.update(candidate["action"], state.pose, candidate["capture_ns"],
                                              now_ns, candidate["seq"])
            if reference is None:
                return ChairCommand("model_stop", now_ns)
            goal, feedforward = reference
            self.pid.set_goal(goal, now_ns - 250_000_000, timeout=.5, tolerance=(0., 0.))
            output = self.pid.step(state, now_ns, feedforward=feedforward)
            return ChairCommand("bounded_reference", now_ns, self.reference.expiry, goal, output)
        except (KeyError, TypeError):
            return ChairCommand("missing_qualified_rf2o_observation", now_ns)
        except ValueError as error:
            return ChairCommand(str(error), now_ns)
