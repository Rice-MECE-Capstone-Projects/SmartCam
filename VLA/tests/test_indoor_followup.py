"""Regression checks for stopping-phase and frozen evaluation attribution."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from indoor_action_phases import OBJECT_ACTION_WEIGHTS, differing_action_horizons, object_training_pools, phase_masks
from indoor_round2 import freeze_group, selected_episodes


class FollowupTests(unittest.TestCase):
    def test_brake_pools_exclude_cross_episode_and_exclude_stop_plateau(self):
        actions = [(0., 0.), (.14, 0.), (0., 0.), (0., 0.), (0., 0.),
                   (.14, .1), (0., 0.), (0., 0.), (0., -.2)]
        episodes = [0, 0, 0, 0, 0, 0, 1, 1, 1]
        masks = phase_masks(actions, episodes)
        self.assertEqual(np.flatnonzero(masks["brake_onset"]).tolist(), [2, 3])
        self.assertEqual(np.flatnonzero(masks["hold_stop"]).tolist(), [0, 4, 6, 7])
        self.assertTrue((np.sum(list(masks.values()), axis=0) == 1).all())

    def test_late_divergence_counts_only_real_overlapping_actions(self):
        actions = np.asarray([(0., .2), (.1, .18), (0., .2), (.1, -.18), (0., .2)])
        episodes = np.asarray([0, 0, 1, 1, 2])
        self.assertFalse(differing_action_horizons(actions, episodes, 0, 2, 1))
        self.assertTrue(differing_action_horizons(actions, episodes, 0, 2, 2))
        self.assertFalse(differing_action_horizons(actions, episodes, 2, 4, 16))

    def test_default_sampling_credits_stop_frames_with_original_weight(self):
        pools = {("table", "brake_onset"): [2], ("table", "hold_stop"): [0, 4],
                 ("table", "advance"): [1], ("table", "left"): [3]}
        baseline = object_training_pools(pools)
        self.assertEqual(list(baseline), [("table", "stop"), ("table", "advance"), ("table", "left")])
        self.assertEqual(baseline[("table", "stop")], [0, 2, 4])
        self.assertEqual(OBJECT_ACTION_WEIGHTS["stop"], .12)

    def test_freeze_rejects_checkpoint_and_film_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            weights = root / "model.safetensors"
            weights.write_bytes(b"original")
            protocol = root / "protocol.json"
            scenes = [{"scene": "chair", "task": "Chair.", "geometry_sha256": "world"}]
            frozen = freeze_group(protocol, scenes, root, "test", {"chair"})
            self.assertEqual(frozen, json.loads(protocol.read_text()))
            with self.assertRaisesRegex(RuntimeError, "changed frozen"):
                freeze_group(protocol, scenes, root, "test", set())
            weights.write_bytes(b"replacement")
            with self.assertRaisesRegex(RuntimeError, "changed frozen"):
                freeze_group(protocol, scenes, root, "test", {"chair"})

    def test_validation_prioritizes_new_scenes_and_requires_exact_count(self):
        entries = [{"split": "validation", "seed": 1, "scene": "prior", "reused_certified_episode": True},
                   {"split": "test", "seed": 2, "scene": "frozen"},
                   {"split": "validation", "seed": 3, "scene": "new"}]
        self.assertEqual(selected_episodes(entries, "validation", 1)[0]["scene"], "new")
        with self.assertRaises(ValueError):
            selected_episodes(entries, "test", 2)


if __name__ == "__main__":
    unittest.main()
