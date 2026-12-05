"""Convert physical sensor messages to the existing local Shadow input contract."""
import base64
from dataclasses import dataclass
import math

import numpy as np

from gateway import FRAME, SKEW_NS, TTL_NS, UNITS, finite, fresh, require
from offboard_shadow import SHAPE, TASK


@dataclass(frozen=True)
class Sample:
    header_ns: int
    receipt_ns: int
    frame: str
    value: object
    planar_motion: dict | None = None


@dataclass(frozen=True)
class ClockBound:
    """A remote system-time read bracketed by workstation monotonic times."""
    remote_ns: int
    before_ns: int
    after_ns: int

    def lower_capture(self, sample, now):
        require(0 <= self.after_ns - self.before_ns <= 100_000_000, "clock_probe_round_trip")
        require(0 <= now - self.after_ns <= 20_000_000_000, "clock_probe_expired")
        # Allow modest drift/scheduling error over this short calibration window.
        guard = 10_000_000
        translated = sample.header_ns - self.remote_ns + self.before_ns - guard
        require(translated <= sample.receipt_ns + guard, "remote_header_ahead_of_receipt")
        return min(translated, sample.receipt_ns)


def header_ns(stamp):
    require(stamp.sec >= 0 and 0 <= stamp.nanosec < 1_000_000_000, "invalid_sensor_header")
    value = stamp.sec * 1_000_000_000 + stamp.nanosec
    require(value > 0, "zero_sensor_header")
    return value


def rgb_image(msg):
    require((msg.width, msg.height) == (640, 480), "unexpected_rgb_dimensions")
    require(msg.encoding in ("rgb8", "bgr8"), "unexpected_rgb_encoding")
    require(msg.step >= msg.width * 3 and len(msg.data) == msg.step * msg.height, "invalid_rgb_layout")
    image = np.ndarray((msg.height, msg.width, 3), dtype=np.uint8, buffer=msg.data,
                       strides=(msg.step, 3, 1))
    return image.copy() if msg.encoding == "rgb8" else image[:, :, ::-1].copy()


def measured_state(msg, aligned_child=None):
    require(msg.child_frame_id == FRAME or
            (aligned_child is not None and msg.child_frame_id == aligned_child), "unverified_odom_twist_frame")
    state = [float(msg.twist.twist.linear.x), float(msg.twist.twist.angular.z)]
    require(all(finite(value) for value in state), "nonfinite_measured_twist")
    return state


def front_clearance(msg, forward_deg):
    require(math.isfinite(forward_deg) and math.isfinite(msg.angle_min)
            and 0 < abs(msg.angle_increment) <= math.pi, "invalid_lidar_geometry")
    require(0 <= msg.range_min < msg.range_max and math.isfinite(msg.range_max), "invalid_lidar_limits")
    forward = math.radians(forward_deg)
    observed = []
    for index, radius in enumerate(msg.ranges):
        relative = math.remainder(msg.angle_min + index * msg.angle_increment - forward, math.tau)
        if abs(relative) <= math.radians(30) and math.isfinite(radius) and msg.range_min <= radius <= msg.range_max and radius > 0:
            observed.append(float(radius))
    require(bool(observed), "missing_valid_forward_scan")
    return min(observed)


def pair(rgb, odom, scans):
    require(bool(odom) and bool(scans), "missing_measured_odom_or_scan")
    matched = (rgb, min(odom, key=lambda sample: abs(sample.header_ns - rgb.header_ns)),
               min(scans, key=lambda sample: abs(sample.header_ns - rgb.header_ns)))
    headers = [sample.header_ns for sample in matched]
    require(max(headers) - min(headers) <= SKEW_NS, "native_header_pair_skew")
    return matched


def pair_rf2o(rgb, odom, scans):
    """RF2O publishes the stamp of the raw scan that produced its estimate."""
    scans_by_stamp = {sample.header_ns: sample for sample in scans}
    complete = [sample for sample in odom if sample.header_ns in scans_by_stamp]
    require(bool(complete), "rf2o_native_scan_pair_unavailable")
    closest = min(complete, key=lambda sample: abs(sample.header_ns - rgb.header_ns))
    return pair(rgb, [closest], [scans_by_stamp[closest.header_ns]])


def observation(health, seq, samples, resized, now, bound=None, *, task=TASK, input_scope=None):
    rgb, odom, scan = samples
    require(resized.shape == SHAPE and resized.dtype == np.uint8, "resized_rgb_contract")
    mapped = [bound.lower_capture(sample, now) if bound else sample.receipt_ns for sample in samples]
    for stamp in mapped:
        fresh(stamp, now)
    require(max(mapped) - min(mapped) <= SKEW_NS, "workstation_pair_skew")
    return dict(protocol="doornav_observation.v1", session=health["session"],
                clock_domain=health["clock_domain"], seq=seq, task=task, estop=None, input_scope=input_scope,
                allow_closed_loop=False, physical_clock="ssh_bracket" if bound else "receipt_only_unverified",
                rgb=dict(capture_ns=mapped[0], encoding="rgb8", shape=list(SHAPE),
                         raw_base64=base64.b64encode(resized.tobytes()).decode("ascii")),
                odom=dict(capture_ns=mapped[1], measured_state=odom.value, units=UNITS, frame=FRAME),
                scan=dict(capture_ns=mapped[2], front_obstacle_m=scan.value))
