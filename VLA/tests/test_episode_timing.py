from collections import deque
from types import SimpleNamespace
import unittest

from episode import CLOCK_TICK, PAUSE_DWELL, PERIOD, TTL, Runtime, cadence_slot, freeze_sample, scan_at


def scan(stamp):
    return SimpleNamespace(header=SimpleNamespace(
        stamp=SimpleNamespace(sec=stamp // 10**9, nanosec=stamp % 10**9)))


class EpisodeTimingTests(unittest.TestCase):
    def test_scan_does_not_take_future_or_stale_samples(self):
        stamp, wall = 10**9, 2 * 10**9
        on_time, ahead = scan(stamp - 1), scan(stamp + 1)
        history = deque([(on_time, wall - 1), (ahead, wall)])
        self.assertEqual(scan_at(history, stamp, wall), history[0])
        self.assertEqual(scan_at(history, stamp + 1, wall), history[1])
        self.assertIsNone(scan_at(history, stamp, wall + TTL))
        self.assertIsNone(scan_at(history, stamp + TTL + 2, wall))

    def test_cadence_retries_within_the_same_slot(self):
        due = PERIOD
        self.assertEqual(cadence_slot(due, due, False), (due, False))
        self.assertEqual(cadence_slot(due, due + 1, True), (due + PERIOD, True))
        self.assertEqual(cadence_slot(due, due + CLOCK_TICK, False), (due + PERIOD, True))
        self.assertEqual(cadence_slot(due, due + 2 * PERIOD, True), (due + 3 * PERIOD, True))

    def test_pause_confirmation_restarts_on_delayed_clock_advance(self):
        ros, wall = 10**9, 2 * 10**9
        status = dict(reason="stop_requested", paused=True, sim_ns=ros + CLOCK_TICK + 1,
                      monotonic_ns=wall)
        first, done = freeze_sample(None, status, wall, ros)
        self.assertIsNone(first)
        self.assertFalse(done)
        ros += CLOCK_TICK
        first, done = freeze_sample(None, status, wall, ros)
        self.assertFalse(done)
        self.assertFalse(freeze_sample(first, status, wall + PAUSE_DWELL, ros)[1])
        status["monotonic_ns"] += PAUSE_DWELL
        self.assertTrue(freeze_sample(first, status, wall + PAUSE_DWELL, ros)[1])
        self.assertFalse(freeze_sample(first, status, wall + PAUSE_DWELL, ros + 1)[1])

    def test_late_scan_cannot_replace_last_live_sample(self):
        runtime = Runtime.__new__(Runtime)
        runtime.counts, runtime.received, runtime.late_sensors, runtime.sensor_times = {}, {}, {}, {}
        runtime.scan_history = deque()
        runtime.closing = False
        fresh = scan(10**9)
        runtime.sensor("scan", fresh)
        runtime.sensor("scan", scan(10**9 - 1))
        runtime.closing = True
        runtime.sensor("scan", scan(10**9 + 1))
        self.assertIs(runtime.received["scan"][0], fresh)
        self.assertEqual(runtime.counts["scan"], 1)
        self.assertEqual(runtime.late_sensors["scan"], 1)

    def test_zero_clock_can_only_confirm_a_never_advanced_pause(self):
        wall = 2 * 10**9
        status = dict(reason="stop_requested", paused=True, sim_ns=0, monotonic_ns=wall)
        self.assertIsNone(freeze_sample(None, status, wall, 0)[0])
        first, done = freeze_sample(None, status, wall, 0, initial_pause=True)
        self.assertFalse(done)
        status["monotonic_ns"] += PAUSE_DWELL
        self.assertTrue(freeze_sample(first, status, wall + PAUSE_DWELL, 0, initial_pause=True)[1])
        status["sim_ns"] = 1
        self.assertFalse(freeze_sample(first, status, wall + PAUSE_DWELL, 0, initial_pause=True)[1])
