"""Non-command planar state estimation and input qualification."""
import math
from dataclasses import dataclass

import numpy as np

from .mecanum_kinematics import vector

TTL = 500_000_000


def wrap(angle):
    return math.remainder(angle, math.tau)


@dataclass(frozen=True)
class State:
    stamp: int
    pose: tuple
    velocity: tuple
    mode: str


def stationary_gyro_bias(samples):
    """Estimate a yaw-rate offset from independently confirmed stationary samples."""
    samples = tuple(samples)
    if (len(samples)<20 or not all(still and math.isfinite(value) for _, value, still in samples)
            or any(a[0]>=b[0] for a,b in zip(samples,samples[1:]))
            or samples[-1][0]-samples[0][0]<400_000_000):
        raise ValueError("insufficient qualified stationary IMU data")
    rates=np.array([value for _,value,_ in samples])
    bias,var=float(rates.mean()),float(rates.var(ddof=1))
    if abs(bias)>.15 or var>.0025:
        raise ValueError("stationary IMU calibration outside qualification range")
    return bias, max(var,1e-6)


class PlanarEKF:
    """Fuses measured pose, optional independent wheel velocities, and one gyro stream."""
    def __init__(self, imu_source="imu_corrected"):
        if imu_source not in ("imu_corrected", "sim_imu"):
            raise ValueError("select one verified gyro stream")
        self.imu_source = imu_source
        self.x = np.zeros(6)
        self.P = np.eye(6)*.2
        self.stamp = 0
        self.used = {}
        self.pose_source = None

    def _qualify(self, source, stamp, now, values, variance, size):
        values, variance = vector(values, size), vector(variance, size)
        if (type(stamp) is not int or stamp <= self.used.get(source, 0)
                or stamp < self.stamp or not 0 <= now-stamp <= TTL or min(variance) <= 0):
            raise ValueError("invalid measurement time or covariance")
        return values, variance

    def _update(self, source, stamp, values, variance, indices):
        dt = (stamp-self.stamp)/1e9 if self.stamp else 0.
        if dt > .5:
            raise ValueError("estimator stalled; explicit reset required")
        yaw, vx, vy, w = self.x[2:]
        c, s = math.cos(yaw), math.sin(yaw)
        dx, dy = c*vx-s*vy, s*vx+c*vy
        jac = np.eye(6)
        jac[0, 2:5] = [-dt*dy, dt*c, -dt*s]
        jac[1, 2:5] = [dt*dx, dt*s, dt*c]
        jac[2, 5] = dt
        self.x[:3] += dt*np.array([dx, dy, w])
        self.P = jac @ self.P @ jac.T + dt*np.diag([.006,.006,.012,.05,.05,.08])
        h = np.eye(6)[list(indices)]
        r = np.diag(variance)
        innovation = np.asarray(values)-h@self.x
        if 2 in indices:
            innovation[indices.index(2)] = wrap(innovation[indices.index(2)])
        gain = np.linalg.solve(h@self.P@h.T+r, h@self.P).T
        self.x += gain@innovation
        self.x[2] = wrap(self.x[2])
        keep = np.eye(6)-gain@h
        self.P = keep@self.P@keep.T + gain@r@gain.T
        self.used[source] = self.stamp = stamp

    def pose(self, source, stamp, now, pose, variance, frame, scan_stamp=None):
        if (source not in ("rf2o", "sim_world_pose") or frame != "odom"
                or (source == "rf2o" and scan_stamp != stamp)
                or self.pose_source not in (None, source)):
            raise ValueError("uncertified or duplicate pose source")
        values, var = self._qualify(source, stamp, now, pose, variance, 3)
        if not self.used:
            self.x[:3] = values
        self._update(source, stamp, values, var, (0,1,2))
        self.pose_source = source

    def wheels(self, stamp, now, kinematics, measured_port_rps, variance, frame, provenance):
        if frame != "base_footprint" or provenance not in ("verified_encoder", "sim_independent_wheels"):
            raise ValueError("independent wheel feedback required")
        source = "wheel_feedback"
        values, cov = self._qualify(source, stamp, now, kinematics.forward(measured_port_rps), variance, 3)
        self._update(source, stamp, values, cov, (3,4,5))

    def gyro(self, stamp, now, z, variance, verified_bias, source, frame):
        if source != self.imu_source or frame != "base_footprint":
            raise ValueError("one body-aligned gyro source required")
        values, cov = self._qualify(source, stamp, now, (z-verified_bias,), (variance,), 1)
        self._update(source, stamp, values, cov, (5,))

    def state(self, now):
        pose_stamp = self.used.get(self.pose_source, 0)
        if not pose_stamp or not 0 <= now-pose_stamp <= TTL:
            raise ValueError("independent pose stale or missing")
        imu_stamp = self.used.get(self.imu_source, 0)
        mode = "FUSED_IMU" if imu_stamp and 0 <= now-imu_stamp <= TTL else "DEGRADED_NO_IMU"
        return State(pose_stamp, tuple(self.x[:3]), tuple(self.x[3:]), mode)
