"""Continuous feedback controller. No ROS publisher or hardware endpoint.

One pending inference and one expiring reference; no historical action FIFO.
Physical dispatch remains disabled until an onsite watchdog/stop acceptance.
"""
from gateway import MAX_FORWARD_M_S, MAX_YAW_RAD_S, ShadowGateway, TTL_NS, finite, fresh, require
from low_level.pose_pid_controller import Limits, PosePID, ZERO
from low_level.vla_reference_generator import VLAReference


class ContinuousControl:
    def __init__(self):
        self.reset()

    def reset(self):
        self.reference = VLAReference()
        self.pid = PosePID(bounds=Limits(speed=MAX_FORWARD_M_S, yaw_rate=MAX_YAW_RAD_S))
        self.gate = None
        self.reason = "prepared_disarmed"
        self.fault = False

    def stop(self, reason, latch=True):
        self.reference.cancel()
        self.pid.cancel()
        self.reason, self.fault = reason, self.fault or latch
        return ZERO

    def accept(self, candidate, state, clearance, now):
        self.reference.cancel()
        self.pid.cancel()
        if self.fault:
            return False
        if self.gate is None:
            self.gate = ShadowGateway(candidate["session"], candidate["clock_domain"])
        verdict = self.gate.inspect(candidate, clearance, False, now)
        if verdict["status"] != "VALID_BUT_INHIBITED":
            self.stop(verdict["reason"], latch=False)
            return False
        try:
            fresh(state.stamp, now)
            require(state.mode in ("rf2o_only", "rf2o_imu"), "independent_feedback_required")
            ref = self.reference.update(candidate["action"], state.pose, candidate["capture_ns"], now, candidate["seq"])
            if ref is None:
                self.reason = "model_stop"
                return True
            goal, _ = ref
            self.pid.set_goal(goal, now - 1_000_000, timeout=.5, tolerance=(0., 0.))
            self.reason = "tracking_disarmed"
            return True
        except ValueError as error:
            self.stop(str(error), latch=False)
            return False

    def tick(self, state, now, *, connected=True, subscriber=True, model_alive=True,
             recording=True, clearance=None, rgb_stamp=None, scan_stamp=None):
        for okay, reason in ((connected, "robot_disconnected"), (subscriber, "dds_subscriber_lost"),
                             (model_alive, "model_process_exited"), (recording, "recording_unavailable")):
            if not okay:
                return self.stop(reason)
        if self.fault:
            return ZERO
        try:
            require(state is not None, "rf2o_missing")
            require(state.mode in ("rf2o_only", "rf2o_imu"), "independent_feedback_required")
            fresh(state.stamp, now)
            fresh(rgb_stamp, now)
            fresh(scan_stamp, now)
            require(finite(clearance) and clearance >= .60, "obstacle_or_invalid_scan")
            ref = self.reference.active(now)
            if ref is None:
                return self.stop("reference_expired", latch=False)
            return self.pid.step(state, now, feedforward=ref[1])
        except ValueError as error:
            return self.stop(str(error))


class StopLease:
    """Onboard monotonic lease logic, tested offline; transport installation pending.

    A lost lease latches zero. A new session requires an explicit prepare call.
    It must run on M1, independently of workstation connectivity, before motion.
    """
    def __init__(self):
        self.prepare()

    def prepare(self):
        self.last = -1
        self.expires = 0
        self.command = ZERO
        self.stopped = False

    def renew(self, sequence, command, now, *, ttl_ns=250_000_000):
        require(not self.stopped and type(sequence) is int and sequence > self.last, "lease_replay_or_latched")
        from low_level.mecanum_kinematics import vector
        vx, vy, omega = vector(command, 3)
        require(0 <= vx <= MAX_FORWARD_M_S and vy == 0. and abs(omega) <= MAX_YAW_RAD_S,
                "lease_command_limits")
        require(0 < ttl_ns <= TTL_NS, "lease_duration")
        self.command, self.last, self.expires = (vx, vy, omega), sequence, now + ttl_ns

    def output(self, now, *, healthy=True):
        if not healthy or now >= self.expires:
            self.command, self.stopped = ZERO, True
        return self.command
