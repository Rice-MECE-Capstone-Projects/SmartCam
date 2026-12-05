"""Identify distinct control phases from ordered, credited teacher actions."""
import numpy as np

from common import CFG


OBJECT_ACTION_WEIGHTS = {"stop": .12, "advance": .40, "left": .24, "right": .24}


def phase_masks(actions, episodes):
    v, w = np.asarray(actions).T
    episodes = np.asarray(episodes)
    stop = (np.abs(v) < CFG["stop_v_m_s"]) & (np.abs(w) < CFG["stop_w_rad_s"])
    onset = np.r_[False, stop[1:] & ~stop[:-1] & (episodes[1:] == episodes[:-1])]
    # Keep both the first braking command and the immediately following observation.
    brake = onset | np.r_[False, onset[:-1] & stop[1:] & (episodes[1:] == episodes[:-1])]
    return {
        "brake_onset": brake,
        "hold_stop": stop & ~brake,
        "advance": ~stop & (np.abs(w) < .08),
        "left": ~stop & (w >= .08),
        "right": ~stop & (w <= -.08),
    }


def phase_pools(actions, episodes, categories):
    masks = phase_masks(actions, episodes)
    categories = np.asarray(categories)
    pools = {}
    for category in np.unique(categories):
        for phase, mask in masks.items():
            rows = np.flatnonzero((categories == category) & mask).tolist()
            if rows:
                pools[(str(category), phase)] = rows
    return pools



def object_training_pools(phase_groups):
    """Retain the measured baseline sampling distribution after braking ablation."""
    result = {}
    for category in sorted({category for category, _ in phase_groups}):
        stop = sorted(phase_groups.get((category, "brake_onset"), [])
                      + phase_groups.get((category, "hold_stop"), []))
        if stop:
            result[(category, "stop")] = stop
        for phase in ("advance", "left", "right"):
            if (category, phase) in phase_groups:
                result[(category, phase)] = phase_groups[(category, phase)]
    return result


def differing_action_horizons(actions, episodes, a, b, horizon):
    """Compare real commands from the shared initial observation without crossing episodes."""
    count = min(horizon, len(episodes)-max(a, b))
    phase_a = episodes[a:a+count] == episodes[a]
    phase_b = episodes[b:b+count] == episodes[b]
    delta = np.abs(actions[a:a+count] - actions[b:b+count])
    distinct = (delta[:, 0] >= .045) | (delta[:, 1] >= .12)
    return bool(np.any(distinct & phase_a & phase_b))
