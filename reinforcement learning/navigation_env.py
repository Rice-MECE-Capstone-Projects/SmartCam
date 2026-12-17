"""Planar navigation environment with a simulated 2D LiDAR."""
import gymnasium as gym
import numpy as np
from gymnasium import spaces

DT = 0.15
MAX_V = 0.30
MAX_W = 1.30
MAX_RANGE = 3.5
ROOM = 2.5
ROBOT_RADIUS = 0.18
GOAL_RADIUS = 0.22
RAY_ANGLES = np.arange(24) * (2 * np.pi / 24)


def wrap(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


class NavigationEnv(gym.Env):
    """Actions are normalized forward speed and yaw rate."""

    def __init__(self):
        super().__init__()
        self.action_space = spaces.Box(-1.0, 1.0, (2,), dtype=np.float32)
        self.observation_space = spaces.Box(-1.0, 1.0, (30,), dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.position = self.np_random.uniform(-1.9, 1.9, size=2)
        self.yaw = self.np_random.uniform(-np.pi, np.pi)
        while True:
            self.goal = self.np_random.uniform(-1.9, 1.9, size=2)
            if np.linalg.norm(self.goal - self.position) >= 1.0:
                break
        centers = []
        for _ in range(80):
            point = self.np_random.uniform(-1.85, 1.85, size=2)
            reserved = np.vstack([self.position, self.goal, *centers])
            if np.linalg.norm(reserved - point, axis=1).min() >= 0.70:
                centers.append(point)
            if len(centers) == 4:
                break
        self.centers = np.asarray(centers).reshape(-1, 2)
        self.radii = self.np_random.uniform(0.17, 0.30, size=len(centers))
        self.action = np.zeros(2, dtype=np.float32)
        self.steps = 0
        return self._observe(), {}

    def _scan(self):
        angles = self.yaw + RAY_ANGLES
        rays = np.column_stack((np.cos(angles), np.sin(angles)))
        walls = np.where(rays >= 0, ROOM, -ROOM)
        intersections = np.full_like(rays, np.inf)
        np.divide(walls - self.position, rays, out=intersections,
                  where=np.abs(rays) > 1e-10)
        ranges = intersections.min(axis=1)
        for center, radius in zip(self.centers, self.radii):
            offset = center - self.position
            if offset @ offset <= radius ** 2:
                return np.zeros(24)
            projection = rays @ offset
            discriminant = radius ** 2 - (offset @ offset - projection ** 2)
            entry = projection - np.sqrt(np.maximum(discriminant, 0))
            hit = (discriminant >= 0) & (entry >= 0)
            ranges = np.where(hit, np.minimum(ranges, entry), ranges)
        return np.clip(ranges / MAX_RANGE, 0.0, 1.0)

    def _observe(self):
        delta = self.goal - self.position
        distance = np.linalg.norm(delta)
        bearing = wrap(np.arctan2(delta[1], delta[0]) - self.yaw)
        features = [min(distance / (2 * ROOM * np.sqrt(2)), 1.0),
                    np.sin(bearing), np.cos(bearing),
                    self.action[0],
                    self.action[1],
                    min(self.steps / 400, 1.0)]
        return np.concatenate((self._scan(), features)).astype(np.float32)

    def _collides(self):
        wall = np.any(np.abs(self.position) >= ROOM - ROBOT_RADIUS)
        obstacle = np.any(
            np.linalg.norm(self.centers - self.position, axis=1)
            <= self.radii + ROBOT_RADIUS
        )
        return bool(wall or obstacle)

    def step(self, action):
        action = np.asarray(action, dtype=np.float32)
        if action.shape != (2,) or not np.isfinite(action).all():
            raise ValueError("Expected two finite action values.")
        self.action = np.clip(action, -1.0, 1.0)
        v = MAX_V * max(0.0, float(self.action[0]))
        w = MAX_W * float(self.action[1])
        self.action[0] = v / MAX_V
        old_distance = np.linalg.norm(self.goal - self.position)
        collision = False
        for _ in range(3):
            dt = DT / 3
            midpoint_yaw = self.yaw + 0.5 * w * dt
            self.position += v * dt * np.array(
                [np.cos(midpoint_yaw), np.sin(midpoint_yaw)]
            )
            self.yaw = wrap(self.yaw + w * dt)
            if self._collides():
                collision = True
                break
        self.steps += 1
        distance = np.linalg.norm(self.goal - self.position)
        success = bool(distance <= GOAL_RADIUS and not collision)
        terminated = collision or success
        truncated = self.steps >= 400 and not terminated
        reward = 8 * (old_distance - distance) - 0.025 - 0.01 * abs(w)
        reward += 12 if success else -12 if collision else 0
        info = {"success": success, "collision": collision,
                "distance": float(distance)}
        return self._observe(), float(reward), terminated, truncated, info
