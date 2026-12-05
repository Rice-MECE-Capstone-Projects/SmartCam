"""Log-only VLA references and position PID output for stationary Shadow."""
import math

from gateway import FRAME, require
from low_level.mecanum_kinematics import Mecanum, vector
from low_level.pose_pid_controller import Limits, PosePID, ZERO
from low_level.state_estimator import State
from low_level.vla_reference_generator import VLAReference


def planar_odometry(message):
    require(message.header.frame_id == "odom" and message.child_frame_id == FRAME,
            "unverified_rf2o_pose_frame")
    pose, twist = message.pose.pose, message.twist.twist
    x, y, z, w = vector((pose.orientation.x, pose.orientation.y,
                         pose.orientation.z, pose.orientation.w), 4)
    require(abs(x*x + y*y + z*z + w*w - 1.) < .01 and math.hypot(x, y) < .03,
            "invalid_rf2o_planar_orientation")
    yaw = math.atan2(2 * (w*z + x*y), 1 - 2 * (y*y + z*z))
    return {"pose_m_rad": vector((pose.position.x, pose.position.y, yaw), 3),
            "body_velocity_si": vector((twist.linear.x, twist.linear.y, twist.angular.z), 3)}


def pid_preview(candidate, measured, capture, now):
    """Compute one counterfactual slot. The result has no transport to the chassis."""
    require(candidate is not None and now < candidate["expires_ns"], "expired_model_candidate")
    require(measured is not None, "missing_qualified_rf2o_pose")
    state = State(capture, measured["pose_m_rad"], measured["body_velocity_si"], "rf2o_only")
    generator = VLAReference()
    reference = generator.update(candidate["action"], state.pose, candidate["capture_ns"],
                                 now, candidate["seq"])
    output = ZERO
    goal = state.pose
    if reference is not None:
        goal, feedforward = reference
        pid = PosePID(bounds=Limits(speed=.15, yaw_rate=.60))
        pid.set_goal(goal, now - 250_000_000, timeout=.5, tolerance=(0., 0.))
        output = pid.step(state, now, feedforward=feedforward)
    wheels = Mecanum(wheelbase=.1368, track=.1446, diameter=.065).inverse(output)
    return dict(scope="diagnostic_only", reference_pose_m_rad=goal, model_reference_vy_m_s=0.,
                pid_body_velocity_si=output, expected_port_rps=wheels, applied_velocity_si=ZERO,
                expires_ns=generator.expiry or candidate["expires_ns"])
