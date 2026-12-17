import unittest

import numpy as np

from navigation_env import DT, MAX_RANGE, MAX_V, NavigationEnv


class NavigationTests(unittest.TestCase):
    def setUp(self):
        self.env = NavigationEnv()
        self.env.reset(seed=42)

    def configure(self, position=(0.0, 0.0), goal=(1.0, 0.0)):
        self.env.position = np.array(position)
        self.env.goal = np.array(goal)
        self.env.yaw = 0.0
        self.env.centers = np.empty((0, 2))
        self.env.radii = np.empty(0)

    def test_scan_and_feature_order(self):
        self.configure()
        self.env.centers = np.array([[0.8, 0.0]])
        self.env.radii = np.array([0.2])
        obs = self.env._observe()
        self.assertTrue(self.env.observation_space.contains(obs))
        self.assertAlmostEqual(obs[0], 0.6 / MAX_RANGE)
        self.assertAlmostEqual(obs[6], 2.5 / MAX_RANGE)
        np.testing.assert_allclose(obs[25:30], [0, 1, 0, 0, 0])

    def test_forward_and_success(self):
        self.configure(goal=(0.25, 0.0))
        obs, _, done, truncated, info = self.env.step([1, 0])
        self.assertAlmostEqual(self.env.position[0], MAX_V * DT)
        self.assertAlmostEqual(obs[27], 1.0)
        self.assertTrue(done and info["success"])
        self.assertFalse(truncated)

    def test_wall_collision(self):
        self.configure(position=(2.3, 0.0))
        _, _, done, truncated, info = self.env.step([1, 0])
        self.assertTrue(done and info["collision"])
        self.assertFalse(truncated)

    def test_timeout_and_reverse_clamp(self):
        self.configure()
        self.env.steps = 399
        obs, _, done, truncated, _ = self.env.step([-1, 0])
        self.assertFalse(done)
        self.assertTrue(truncated)
        self.assertEqual(obs[27], 0)
        self.assertEqual(obs[29], 1)

    def test_seed_reproduces_observations(self):
        first, _ = self.env.reset(seed=5)
        second, _ = self.env.reset(seed=5)
        np.testing.assert_array_equal(first, second)


if __name__ == "__main__":
    unittest.main()
