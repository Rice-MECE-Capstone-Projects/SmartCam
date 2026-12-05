"""Planar LaserScan guard for the isolated Gazebo MentorPi footprint."""
from functools import lru_cache
import math

import numpy as np


# base_footprint axes match lidar_frame yaw. Wheel cylinders and chassis
# project to +/-0.105 m longitudinally and +/-0.08591 m laterally.
LIDAR_XY = np.asarray([-0.012242, -0.00008533])
HALF_XY = np.asarray([0.105, 0.086])
# Includes the ray range resolution, geometry tolerances and pose discretization.
MARGIN_M = 0.022
WATCHDOG_S = 0.5
DISPATCH_S = 0.04
LINEAR_BRAKE = 0.15
YAW_BRAKE = 1.5
DT = .025


@lru_cache(maxsize=4)
def ray_directions(angle_min, increment, count):
    angles = angle_min + increment * np.arange(count)
    return np.stack((np.cos(angles), np.sin(angles)), axis=1)


def scan_points(scan):
    if scan.header.frame_id != "lidar_frame" or not all(map(math.isfinite, (
            scan.angle_min, scan.angle_increment, scan.range_min, scan.range_max))):
        return None
    values = np.asarray(scan.ranges)
    if (values.shape != (360,) or not math.isclose(scan.angle_min, -math.pi, abs_tol=.015)
            or scan.angle_increment <= 0 or not math.isclose(359 * scan.angle_increment, 2 * math.pi, abs_tol=.02)
            or not 0 < scan.range_min < .09 or scan.range_max < 1
            or np.isnan(values).any() or np.isneginf(values).any()
            or (values < scan.range_min - 1e-6).any()
            or (values[np.isfinite(values)] > scan.range_max + 1e-6).any()
            or not np.isfinite(values).any()):
        return None
    # A nearby planar obstacle is the only one able to reach this envelope.
    near = np.isfinite(values) & (values < 1.0)
    return LIDAR_XY + ray_directions(scan.angle_min, scan.angle_increment, len(values))[near] * values[near, None]


def footprint_sweep(linear, yaw_rate, reaction_s):
    # Hold the persisted command during reaction, then decrease measured speed
    # independently to zero. Midpoint integration covers straight and arc motion.
    duration = reaction_s + max(abs(linear) / LINEAR_BRAKE, abs(yaw_rate) / YAW_BRAKE)
    count = max(1, math.ceil(duration / DT))
    dt = duration / count
    brake_time = np.maximum(0., (np.arange(count) + .5) * dt - reaction_s)
    v = np.copysign(np.maximum(0., abs(linear) - LINEAR_BRAKE * brake_time), linear)
    w = np.copysign(np.maximum(0., abs(yaw_rate) - YAW_BRAKE * brake_time), yaw_rate)
    yaw = np.cumsum(w) * dt
    heading = yaw - .5 * w * dt
    x = np.cumsum(v * np.cos(heading)) * dt
    y = np.cumsum(v * np.sin(heading)) * dt
    return np.r_[0., x], np.r_[0., y], np.r_[0., yaw]


def swept_reason(scan, age, action, measured, held):
    if not math.isfinite(age) or not 0 <= age <= WATCHDOG_S:
        return "scan_stale"
    if not all(math.isfinite(value) for pair in (action, measured, held) for value in pair):
        return "swept_invalid_velocity"
    points = scan_points(scan)
    if points is None:
        return "scan_invalid"
    if not len(points) or max(abs(value) for pair in (action, measured, held) for value in pair) < .001:
        return None
    velocities = {tuple(action), tuple(measured), tuple(held)}
    # Include transitions where the old angular rate persists after forward
    # speed changes, or where the old translation persists as steering changes.
    velocities.update((v, w) for v in (action[0], measured[0], held[0])
                      for w in (action[1], measured[1], held[1]))
    for v, w in velocities:
        x, y, yaw = footprint_sweep(v, w, WATCHDOG_S + DISPATCH_S + age)
        dx, dy = points[:, 0] - x[:, None], points[:, 1] - y[:, None]
        c, s = np.cos(yaw[:, None]), np.sin(yaw[:, None])
        local_x, local_y = c * dx + s * dy, -s * dx + c * dy
        if ((np.abs(local_x) <= HALF_XY[0] + MARGIN_M)
                & (np.abs(local_y) <= HALF_XY[1] + MARGIN_M)).any():
            return "lidar_swept_stop"
    return None
